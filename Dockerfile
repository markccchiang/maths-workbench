# The solver on Linux (Ubuntu 26.04, as GitHub's ubuntu-latest, with Maxima), for running the solver itself or the tests.
#
#   docker build -t maths-workbench .
#   docker run --rm -p 127.0.0.1:8765:8765 maths-workbench          # the solver, at http://127.0.0.1:8765
#   docker run --rm maths-workbench .venv/bin/python tests/quick.py  # the quick tests
#
# Inside the container the solver listens on 0.0.0.0, so that Docker can pass requests to it; "127.0.0.1:" in -p makes
# Docker take them only from this computer. Leave it out and other computers on your network can use the solver too.
FROM ubuntu:26.04

RUN apt-get update \
 && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends python3 python3-venv maxima maxima-share nodejs tini \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY solver/requirements.txt solver/requirements.txt
RUN python3 -m venv solver/.venv && solver/.venv/bin/pip install --no-cache-dir -r solver/requirements.txt

COPY . .
RUN useradd --create-home solver && chown -R solver /app
USER solver
ENV PYTHONUNBUFFERED=1
WORKDIR /app/solver
# tini collects stopped processes, which the first process of a container must do
ENTRYPOINT ["tini", "--"]
EXPOSE 8765
CMD [".venv/bin/python", "start.py", "--host", "0.0.0.0", "--no-browser"]
