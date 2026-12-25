# hrisim with everything it needs. Start it through compose.yaml, which gives it the GPU and keeps its files.
FROM ghcr.io/astral-sh/uv:python3.13-trixie-slim

# Newton downloads the robot with git.
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*

WORKDIR /app
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 NEWTON_CACHE_PATH=/cache/newton WARP_CACHE_PATH=/cache/warp PATH=/app/.venv/bin:$PATH

# The libraries first, so that a change in hrisim does not install them again.
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN uv sync --locked --no-dev --no-install-project
COPY src ./src
COPY examples ./examples
RUN uv sync --locked --no-dev --no-editable
RUN python -c "from hrisim.robots import get; print(get('franka_fr3').file())"

EXPOSE 8000
# From inside a container, the website is open to the network, so it asks for a token. It prints a link that contains it.
CMD ["hrisim", "serve", "--host", "0.0.0.0"]
