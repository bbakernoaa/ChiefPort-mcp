# syntax=docker/dockerfile:1
# ChiefPort-mcp runs a stdio MCP server: the container must be started with
# stdin attached (`docker run -i`). It never listens on a network port.
FROM python:3.12-slim

LABEL org.opencontainers.image.title="chiefport-mcp" \
      org.opencontainers.image.description="Stateful Fortran-to-Modern HPC porting gatekeeper MCP server (stdio)" \
      org.opencontainers.image.base.name="docker.io/library/python:3.12-slim"

ARG APP_UID=10001
ARG APP_GID=10001

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    CHIEFPORT_HOME=/state \
    HOME=/home/chiefport

RUN groupadd --gid "${APP_GID}" chiefport \
 && useradd --uid "${APP_UID}" --gid "${APP_GID}" --create-home \
            --shell /usr/sbin/nologin chiefport

WORKDIR /opt/chiefport

# Only the build inputs are copied; tests and repository metadata stay out of the image.
COPY pyproject.toml README.md LICENSE ./
COPY src ./src

RUN python -m pip install --no-cache-dir . \
 && rm -rf /opt/chiefport/src

# Session/campaign state (CHIEFPORT_HOME) and the default project mount point.
RUN install -d -o chiefport -g chiefport /state /workspace

USER chiefport
WORKDIR /workspace

VOLUME ["/state"]

ENTRYPOINT ["chiefport-mcp"]