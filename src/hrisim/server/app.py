"""The website server: the HTTP API, the page, and the way through to each run. See docs/interfaces/http-api.md.

It never simulates. Runs, replays and MLflow are programs of their own that listen on this computer only, and the server
passes their pages and connections on to browsers that are allowed in.
"""

import asyncio
import contextlib
import fcntl
import html
import http.client
import os
import re
import secrets
import signal
import subprocess
import sys
import threading
from pathlib import Path
from typing import Annotated
from urllib.parse import quote, urlencode, urlsplit

import uvicorn
import yaml
from fastapi import FastAPI, Request, WebSocket
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException
from starlette.requests import HTTPConnection
from starlette.websockets import WebSocketDisconnect
from websockets.asyncio.client import connect
from websockets.exceptions import WebSocketException

from hrisim.config import ConfigError
from hrisim.runs.folders import free_port
from hrisim.server.runs import NotPossible, Runs
from hrisim.runs.tracking import store

LOCAL = ("127.0.0.1", "localhost", "::1")
PAGE = Path(__file__).parent.parent / "web"
# Where the examples are when hrisim is installed, or runs from its project folder. Your own in ./examples come on top.
EXAMPLES = (PAGE.parent / "examples", PAGE.parents[2] / "examples", Path("examples"))
FILES = ("episodes.csv", "summary.json", "config.yaml", "config.resolved.yaml", "changes.jsonl", "log.txt")
COOKIE = "hrisim_token"
# The page may load nothing from elsewhere, and other pages may not show it inside themselves.
PAGE_RULES = {"Content-Security-Policy": "default-src 'self'; img-src 'self' data:; frame-ancestors 'none'", "Cache-Control": "no-cache"}

# MLflow's server can also write, start jobs and run an assistant with a shell, some of it only for callers on this
# computer, which is what this server is. So only what its pages need for looking at runs is passed on.
MLFLOW_PARTS = "experiments|runs|metrics|artifacts|logged-models|traces|datasets|server-info"
MLFLOW = {
    "GET": re.compile(rf"|version|get-artifact|static-files/.+|graphql|ajax-api/[23]\.0/mlflow/({MLFLOW_PARTS})(/.*)?"),
    "POST": re.compile(rf"graphql|ajax-api/[23]\.0/mlflow/(({MLFLOW_PARTS})/search|experiments/search-datasets)"),
}


class Guard:
    """Lets in only those who may use the server. It sees every request first, live connections included."""

    def __init__(self, app, token=None):
        self.app, self.token = app, token

    async def __call__(self, scope, receive, send):
        if scope["type"] == "lifespan":
            return await self.app(scope, receive, send)
        request = HTTPConnection(scope)
        host, origin = request.headers.get("host", ""), request.headers.get("origin")
        changes = scope["type"] == "websocket" or scope["method"] not in ("GET", "HEAD")
        answer = None
        if self.token is None and urlsplit(f"//{host}").hostname not in LOCAL:
            answer = JSONResponse({"error": f"This server is for this computer only, and '{host}' is not one of its names"}, 403)
        elif changes and origin is not None and urlsplit(origin).netloc != host:
            answer = JSONResponse({"error": "Requests from other websites are refused"}, 403)
        elif self.token is not None:
            given = request.query_params.get("token")
            if given and self.right(given) and not changes:  # a link: keep the token as a cookie and out of the address
                rest = urlencode([(k, v) for k, v in request.query_params.multi_items() if k != "token"])
                answer = RedirectResponse("/" + quote(scope["path"]).lstrip("/") + (f"?{rest}" if rest else ""), 303)
                answer.set_cookie(COOKIE, given, httponly=True, samesite="lax", max_age=30 * 24 * 3600)
            elif not any(map(self.right, (given, request.cookies.get(COOKIE), request.headers.get("authorization", "").removeprefix("Bearer ")))):
                answer = JSONResponse({"error": "This server needs a token. Open the link that hrisim serve printed"}, 401)
        if answer is None:
            return await self.app(scope, receive, send)
        if scope["type"] == "websocket":
            return await send({"type": "websocket.close", "code": 1008})  # before accepting it, which the browser sees as 403
        await answer(scope, receive, send)

    def right(self, given):
        return bool(given) and secrets.compare_digest(given.encode(), self.token.encode())


class Replays:
    """Plays the recording of one run at a time, each in a program of its own."""

    # shortcut: one replay for all browsers, opening another ends it; keep several if people use one server together

    def __init__(self, command, allow=()):
        self.command, self.own = command, [part for name in allow for part in ("--allow", name)]
        self.folder, self.made, self.program, self.ports = None, None, None, {}
        self.lock = threading.Lock()

    def open(self, folder):
        """The port of its 3D view, after starting it if needed. It takes some seconds until something answers there. Raises NotPossible."""
        with self.lock:
            made = (folder / "replay.npz").stat().st_mtime_ns  # a run that went on after a stop has a new recording
            known = self.folder == folder and self.made == made
            if known and self.program.poll() is None:
                return self.ports["viewer_port"]
            self._end()
            if known:
                raise NotPossible(f"The replay ended with an error. To see it: hrisim replay {folder}")
            if ":" in str(((yaml.safe_load((folder / "config.yaml").read_text()) or {}).get("robot") or {}).get("type")):
                raise NotPossible(f"This robot was named by its import path, which never runs from here. In a terminal: hrisim replay {folder}")
            self.folder, self.made, self.ports = folder, made, {"viewer_port": free_port(), "live_port": free_port()}
            self.program = subprocess.Popen(
                [*self.command, "replay", folder, "--port", str(self.ports["viewer_port"]), "--live-port", str(self.ports["live_port"]), *self.own], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                start_new_session=True, env=os.environ | {"CUDA_VISIBLE_DEVICES": ""},  # it draws on the CPU, so the GPU stays free for runs
            )  # fmt: skip
            return self.ports["viewer_port"]

    def current(self, folder, which):
        """One of its ports, if this run is being played."""
        return self.ports.get(which) if self.folder == folder else None

    def close(self):
        with self.lock:
            self._end()

    def _end(self):
        if self.program:
            self.program.terminate()
            self.program.wait()
        self.folder, self.made, self.program, self.ports = None, None, None, {}


class Start(BaseModel):
    config: Annotated[str, Field(max_length=200_000)]
    processes: Annotated[int, Field(ge=1, le=os.cpu_count() or 1)] = 1


def fetch(method, port, path, body, headers):
    """One request to a program on this computer."""
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    try:
        connection.request(method, path, body, headers)
        answer = connection.getresponse()
        keep = ("content-type", "content-encoding", "content-disposition", "cache-control", "etag", "last-modified", "location")
        return Response(answer.read(), answer.status, {k: v for k, v in answer.getheaders() if k.lower() in keep})
    finally:
        connection.close()


async def pass_on(request, port, path):
    """Pass a page request on. The token stays here."""
    keep = ("accept", "accept-encoding", "content-type", "if-none-match", "if-modified-since")
    headers = {k: v for k, v in request.headers.items() if k in keep}
    headers["X-Forwarded-For"] = request.client.host  # so that nobody is taken for someone on this computer
    query = f"?{request.url.query}" if request.url.query else ""
    return await asyncio.to_thread(fetch, request.method, port, quote(path) + query, await request.body(), headers)


async def bridge(browser, port):
    """Pass a live connection on, in both directions, until one side ends it. port: None if nobody listens."""
    if port is None:
        return await browser.close()
    try:
        async with connect(f"ws://127.0.0.1:{port}", subprotocols=browser.scope["subprotocols"] or None, max_size=None, compression=None) as run:
            await browser.accept(run.subprotocol)

            async def up():
                while (message := await browser.receive())["type"] != "websocket.disconnect":
                    text = message.get("text")
                    await run.send(message["bytes"] if text is None else text)

            async def down():
                async for message in run:
                    await (browser.send_text if isinstance(message, str) else browser.send_bytes)(message)

            both = [asyncio.ensure_future(up()), asyncio.ensure_future(down())]
            await asyncio.wait(both, return_when=asyncio.FIRST_COMPLETED)
            for task in both:
                task.cancel()
            await asyncio.gather(*both, return_exceptions=True)
    except (OSError, WebSocketException, WebSocketDisconnect):
        pass  # the run has just ended, or never listened there
    with contextlib.suppress(RuntimeError, WebSocketDisconnect):  # the browser may have closed it already
        await browser.close()


def preparing(text, again=True):
    """A small page inside the 3D view's frame, which looks again by itself."""
    return HTMLResponse(f'<meta charset="utf-8"><p style="font:15px system-ui;color:#777">{html.escape(text)}</p>', 503, {"Refresh": "2; url=."} if again else {})  # the address, because with a # in it a plain reload does nothing


def create_app(runs, token=None, mlflow_port=None):
    replays = Replays(runs.command, runs.allow)

    @contextlib.asynccontextmanager
    async def lifespan(app):
        over = threading.Event()

        def queue():
            while not over.wait(1):
                try:
                    runs.start_next()
                except Exception as error:  # for example a full disk. The website must stay up
                    print(f"The queue could not go on: {error}", file=sys.stderr, flush=True)

        threading.Thread(target=queue, daemon=True, name="queue").start()
        yield
        over.set()
        replays.close()

    app = FastAPI(title="hrisim", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(Guard, token=token)

    @app.exception_handler(HTTPException)
    async def refused(request, error):
        return JSONResponse({"error": error.detail}, error.status_code)

    @app.exception_handler(RequestValidationError)
    async def misread(request, error):
        if any("processes" in problem["loc"] for problem in error.errors()):
            return JSONResponse({"error": f"processes must be a whole number from 1 to {os.cpu_count() or 1}, one per CPU core"}, 400)
        return JSONResponse({"error": 'Send {"config": "<the config file as text>"} as JSON'}, 400)

    @app.exception_handler(NotPossible)
    async def not_possible(request, error):
        return JSONResponse({"error": str(error)}, 409)

    @app.exception_handler(ConfigError)
    async def bad_config(request, error):
        return JSONResponse({"error": "The config has problems", "problems": error.problems}, 400)

    def find(id):
        try:
            return runs.find(id)
        except KeyError:
            raise HTTPException(404, "There is no such run") from None

    def port_of(id, which):
        """Where a running run listens, or the replay of one that is over. None if there is neither: this must never start one."""
        try:
            folder = runs.find(id)
            status = runs.status(folder)
        except KeyError:
            return None
        return status.get(which) if status.get("state") == "running" else replays.current(folder, which)

    @app.get("/")
    @app.get("/app.js")
    @app.get("/style.css")
    def page(request: Request):
        return FileResponse(PAGE / (request.url.path.strip("/") or "index.html"), headers=PAGE_RULES)

    @app.get("/api/runs")
    def list_runs():
        return runs.list()

    @app.post("/api/runs", status_code=201)
    def add_run(start: Start):
        return {"id": runs.add(start.config, start.processes)}

    @app.get("/api/runs/{id}")
    def one_run(id: str):
        return runs.detail(find(id))

    @app.post("/api/runs/{id}/stop")
    def stop_run(id: str):
        return {"message": runs.stop(find(id))}

    @app.post("/api/runs/{id}/resume")
    def resume_run(id: str):
        runs.resume(find(id))
        return {"message": "put into the queue"}

    @app.get("/api/runs/{id}/grid")
    def grid(id: str):
        return runs.grid(find(id))

    @app.get("/api/runs/{id}/files/{name}")
    def file(id: str, name: str):
        path = find(id) / name
        if name not in FILES or not path.is_file():
            raise HTTPException(404, "This run has no such file")
        return FileResponse(path, media_type="text/csv" if name.endswith(".csv") else "text/plain", headers={"Cache-Control": "no-cache"})

    @app.get("/api/examples")
    def examples():
        found = {path.stem: path for folder in EXAMPLES for path in folder.glob("*.yaml")}
        return [{"name": name, "config": path.read_text()} for name, path in sorted(found.items())]

    @app.websocket("/api/runs/{id}/live")
    async def live(browser: WebSocket, id: str):
        await bridge(browser, await asyncio.to_thread(port_of, id, "live_port"))

    @app.get("/api/runs/{id}/viewer/{path:path}")
    async def viewer(request: Request, id: str, path: str):
        folder = await asyncio.to_thread(find, id)
        status = await asyncio.to_thread(runs.status, folder)
        if status.get("state") == "running":
            port = status["viewer_port"]
        elif not (folder / "replay.npz").exists():
            return preparing("This run has no recording.", again=False)
        elif path:
            port = replays.current(folder, "viewer_port")
        else:  # only opening the page starts a replay. A view left open elsewhere, which keeps trying, must not
            try:
                port = await asyncio.to_thread(replays.open, folder)
            except NotPossible as error:
                return preparing(str(error), again=False)
        try:
            return await pass_on(request, port, f"/{path}")
        except (OSError, http.client.HTTPException):
            return preparing("Preparing the 3D view. This takes some seconds.")

    @app.websocket("/api/runs/{id}/viewer")  # the view leaves out the last slash
    async def viewer_connection(browser: WebSocket, id: str):
        await bridge(browser, await asyncio.to_thread(port_of, id, "viewer_port"))

    @app.get("/mlflow")
    def to_mlflow():
        return RedirectResponse("/mlflow/")

    @app.api_route("/mlflow/{path:path}", methods=["GET", "POST"])
    async def mlflow(request: Request, path: str):
        if ".." in path or not MLFLOW[request.method].fullmatch(path):
            raise HTTPException(403, "Here you can only look at runs. To change something in MLflow, start it yourself with: mlflow ui")
        try:
            return await pass_on(request, mlflow_port, f"/mlflow/{path}")
        except (OSError, http.client.HTTPException):
            return preparing("MLflow is still starting.")

    return app


@contextlib.contextmanager
def mlflow_server(folder):
    """MLflow's own interface as a program on this computer, for as long as the website runs. Gives its port."""
    port = free_port()
    command = [sys.executable, "-m", "mlflow", "server", "--host", "127.0.0.1", "--port", str(port), "--workers", "1", "--static-prefix", "/mlflow",
               "--backend-store-uri", store(folder), "--no-serve-artifacts"]  # fmt: skip
    # shortcut: if this server is killed by force, MLflow's goes on until someone ends it; let a service manager run both if that matters
    with open(Path(folder) / "mlflow-server.log", "w") as log:
        program = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True, env=os.environ | {"MLFLOW_SERVER_ENABLE_JOB_EXECUTION": "false"})
    try:
        yield port
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(program.pid, signal.SIGTERM)  # it starts programs of its own


def serve(host, port, token, allow):
    """Run the website until Ctrl+C. Returns the exit code."""
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))  # so that everything below is closed then, too
    runs = Runs("runs", allow)
    token = token or (None if host in LOCAL else secrets.token_urlsafe(24))  # an empty HRISIM_TOKEN counts as none
    with open(runs.folder / "server.lock", "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"Another hrisim serve already looks after the folder '{runs.folder}'.", file=sys.stderr)
            return 1
        settings = dict(log_level="warning", access_log=False, timeout_graceful_shutdown=2, ws_per_message_deflate=False)  # no access log: it would hold the token
        with mlflow_server(runs.folder) as mlflow_port:
            server = uvicorn.Server(uvicorn.Config(create_app(runs, token, mlflow_port), host=host, port=port, **settings))
            sockets = [server.config.bind_socket()]
            shown = "localhost" if host in (*LOCAL, "0.0.0.0", "::") else host
            print(f"Open http://{shown}:{port}/" + (f"?token={token}" if token else ""), flush=True)
            if token and shown == "localhost":
                print("From another computer, put this computer's name or address in place of localhost.", flush=True)
            print("Runs go on when you stop this server with Ctrl+C.", flush=True)
            with contextlib.suppress(KeyboardInterrupt):
                server.run(sockets=sockets)
    return 0
