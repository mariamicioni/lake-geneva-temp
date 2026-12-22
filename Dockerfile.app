# Based on the MLOps HS26 Block 1 exercise, Part C (ship it: multi-stage Dockerfile), F. Bär [5] in README.md.
#
# The public web page (src/lakegeneva/app/) as a container image, for Google Cloud Run.
# An image of its own, not the one of the feature pipeline (Dockerfile): the page needs
# Streamlit but no scikit-learn, and the pipeline needs no web server. Same base images,
# same uv, same uv.lock.
#
# Build:   docker build -f Dockerfile.app -t lake-geneva-page .
# Run on the saved example files (no key needed), then open http://localhost:8080 :
#          docker run --rm -p 8080:8080 -e LAKEGENEVA_APP_DATA=/files -v "${PWD}/tests/fixtures/app:/files:ro" lake-geneva-page

# ---- builder: install the exact package versions ---------------------------
FROM python:3.12-slim@sha256:aa943ce411423c7582288f18707ff66eddcbaeb510502d747a72aeb34f30d159 AS builder
COPY --from=ghcr.io/astral-sh/uv:0.13.0@sha256:cdc6093146eb3ff6a40107b38f008b789e050e77ad87865e381d9917da55a168 /uv /bin/
WORKDIR /app
COPY pyproject.toml uv.lock ./
# --only-group app: only the packages of the page (pyproject.toml, group "app"), not the
# ones of the pipelines. A plain folder instead of a .venv, as in the other Dockerfile.
RUN uv export --locked --only-group app --no-emit-project -o /tmp/requirements.txt && \
    uv pip install --system --target /app/deps -r /tmp/requirements.txt

# ---- final: small runtime image, non-root -----------------------------------
FROM python:3.12-slim@sha256:aa943ce411423c7582288f18707ff66eddcbaeb510502d747a72aeb34f30d159
# Which version of the code is inside: the Git commit.
ARG APP_VERSION=dev
# Port 8080 is the port Cloud Run sends the visitors to; 0.0.0.0 = reachable from outside
# the container. As variables and not as options of the command, so no shell is needed.
# DEVELOPMENT_MODE=false: Streamlit thinks it runs from its own source code when its
# packages are not in a folder called "site-packages" (here: /app/deps), and then it
# refuses to start with a port (found on 22.12.2026, when the first image stopped at once).
# FILE_WATCHER_TYPE=none: the code inside an image never changes, so nothing to watch.
ENV APP_VERSION=$APP_VERSION \
    PYTHONPATH=/app/deps:/app/src \
    PYTHONUNBUFFERED=1 \
    STREAMLIT_GLOBAL_DEVELOPMENT_MODE=false \
    STREAMLIT_SERVER_FILE_WATCHER_TYPE=none \
    STREAMLIT_SERVER_PORT=8080 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0

RUN groupadd --gid 1001 app && useradd --uid 1001 --gid app --create-home app

WORKDIR /app
COPY --from=builder --chown=app:app /app/deps /app/deps
# Only the page: the code of the pipelines is not needed to show their files.
COPY --chown=app:app src/lakegeneva/__init__.py /app/src/lakegeneva/__init__.py
COPY --chown=app:app src/lakegeneva/app/ /app/src/lakegeneva/app/
# Streamlit reads its settings from the folder it is started in.
COPY --chown=app:app .streamlit/config.toml /app/.streamlit/config.toml

USER 1001
EXPOSE 8080
# Streamlit's own health address. python instead of curl: the slim image has no curl.
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://localhost:8080/_stcore/health')"]
CMD ["python", "-m", "streamlit", "run", "src/lakegeneva/app/page.py"]
