"""The `hrisim` command."""

import argparse
import os
import sys
import threading
from pathlib import Path

from hrisim.config import ConfigError, allow, load
from hrisim.runs.folders import read_json

RESULTS = ("success", "failure", "violation", "timeout", "invalid")


def show(summary):
    episodes, metrics = summary["episodes"], summary["metrics"]
    percent = lambda m: "-" if m["value"] is None else f"{m['value']:.1%} (95% interval {m['low']:.1%} to {m['high']:.1%})"
    print(f"Success rate    {percent(metrics['success_rate'])}")
    if summary["zones"]:
        print(f"Violation rate  {percent(metrics['violation_rate'])}")
    if metrics["collision_rate"]["value"] is not None:
        print(f"Collision rate  {percent(metrics['collision_rate'])}")
    if metrics["over_limit_rate"]["value"] is not None:
        print(f"Over the limit  {percent(metrics['over_limit_rate'])}")
    if metrics["time_to_goal_s"]["value"] is not None:
        print(f"Time to goal    {metrics['time_to_goal_s']['value']:.2f} s")
    units = {"protective_stops": "times", "stopped_s": "s"}
    for text, name in (("Filter active ", "filtered_steps"), ("No safe speed ", "no_safe_command_steps"), ("Robot stopped ", "protective_stops"), ("Time stopped  ", "stopped_s")):
        if metrics[name]["value"]:
            print(f"{text}  {metrics[name]['value']:.2f} {units.get(name, 'control steps')} per episode")
    if metrics["min_separation_m"]["value"] is not None:
        print(f"Closest human   {metrics['min_separation_m']['value'] * 1000:.0f} mm on average")
    print(f"Episodes        {episodes['total']:,}: " + ", ".join(f"{episodes[k]:,} {k}" for k in RESULTS))
    print(f"Speed           {summary['speed']['times_real_time']:.1f} times real time")
    for warning in summary["warnings"]:
        print(f"Warning: {warning}")


def replay(folder, port, live_port, env):
    from hrisim.runs.viewer import replay

    if not (folder / "replay.npz").exists():
        print(f"{folder} has no recording. Runs keep one unless output.record_envs is 0.", file=sys.stderr)
        return 1
    try:
        shown = replay(folder, port, live_port, env)
    except ValueError as error:
        print(f"Cannot replay: {error}", file=sys.stderr)
        return 1
    except KeyError:
        print(f"{folder} was recorded by an older version, which cannot be played any more.", file=sys.stderr)
        return 1
    print(f"Open http://localhost:{shown.viewer.port} to watch. It plays again and again until you press Ctrl+C.", flush=True)
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        return 0


def main(arguments=None):
    parser = argparse.ArgumentParser(prog="hrisim", description="Test robots around zones they must not enter.")
    commands = parser.add_subparsers(dest="command", required=True)
    resume = "go on with a run that was stopped, failed or was ended by force"
    for name, text in (("check", "check a config file without running it"), ("resume", resume), ("run", "run a config file")):
        command = commands.add_parser(name, help=text)
        command.add_argument("folder" if name == "resume" else "file")
        own = "make your own controller, task, filter, zone behavior or robot known under its class name. Can be repeated"
        command.add_argument("--allow", action="append", default=[], metavar="MODULE:CLASS", help=own)
        if name != "check":
            command.add_argument("--device", help="cuda:0 or cpu, which is much slower. Otherwise the GPU if there is one")
            command.add_argument("--processes", type=int, help="how many share the work. Otherwise 1, or as many as before when a run goes on")
    command.add_argument("--folder", help=argparse.SUPPRESS)  # used by the website server, which makes the folder itself
    command = commands.add_parser("replay", help="watch a recorded environment of a run in the browser")
    command.add_argument("folder")
    command.add_argument("--env", type=int, help="which environment, otherwise the first that was recorded")
    command.add_argument("--port", type=int, help="where to show it, otherwise any free port")
    command.add_argument("--live-port", type=int, help=argparse.SUPPRESS)  # where the website server controls it
    command.add_argument("--allow", action="append", default=[], metavar="MODULE:CLASS", help=own)
    command = commands.add_parser("serve", help="start the website")
    command.add_argument("--host", default="127.0.0.1", help="127.0.0.1 (default) for this computer only, 0.0.0.0 for the whole network, with a token")
    command.add_argument("--port", type=int, default=8000)
    command.add_argument("--token", default=os.environ.get("HRISIM_TOKEN"), help="what others need to know to get in, otherwise HRISIM_TOKEN or a random one")
    command.add_argument("--allow", action="append", default=[], metavar="MODULE:CLASS", help=own)
    options = parser.parse_args(arguments)
    import warp as wp

    wp.config.log_level = wp.LOG_WARNING
    if options.command in ("resume", "replay"):
        if source := read_json(Path(options.folder) / "status.json").get("source"):
            sys.path.insert(0, source)  # where your own classes and robots were when the run began
    try:
        for name in options.allow:
            allow(name)
    except ValueError as error:
        print(f"--allow: {error}", file=sys.stderr)
        return 1
    if options.command == "replay":
        return replay(Path(options.folder), options.port, options.live_port, options.env)
    if options.command == "serve":
        from hrisim.server.app import serve

        return serve(options.host, options.port, options.token, options.allow)
    if options.command == "resume":
        options.file = Path(options.folder) / "config.yaml"
    try:
        config = load(options.file)
    except (ConfigError, OSError) as error:
        problems = getattr(error, "problems", [str(error)])
        print(f"{options.file}: {len(problems)} problem{'s' * (len(problems) > 1)}", *(f"  {p}" for p in problems), sep="\n", file=sys.stderr)
        return 1
    if options.command == "check":
        print(f"{options.file} is fine")
        return 0

    from hrisim.runs.checkpoint import FILE, CannotResume
    from hrisim.simulator.loop import SimulationError
    from hrisim.runs.runner import run

    if not options.device:
        options.device = "cuda:0" if wp.is_cuda_available() else "cpu"
        if options.device == "cpu":
            print("No NVIDIA GPU found, so this runs on the CPU, which is much slower.", flush=True)
    if "cuda" in options.device and not wp.is_cuda_available():
        print("No NVIDIA GPU found. Use --device cpu for a small, slow test.", file=sys.stderr)
        return 1
    if (processes := options.processes) is None:
        processes = read_json(Path(options.folder) / "status.json").get("processes", 1) if options.command == "resume" else 1
    if processes < 1:
        print("--processes must be at least 1.", file=sys.stderr)
        return 1
    try:
        folder, summary = run(config, options.file, options.device, lambda text: print(text, flush=True), options.folder, options.command == "resume", processes)
    except CannotResume as error:
        print(f"Cannot resume: {error}", file=sys.stderr)
        return 1
    except SimulationError as error:
        print(f"The run stopped: {error}", file=sys.stderr)
        return 1
    print()
    show(summary)
    print(f"Results         {folder}")
    if (folder / FILE).exists():
        print(f"To go on        hrisim resume {folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
