# The solver on Linux (Ubuntu 26.04, as GitHub's ubuntu-latest, with Maxima), for running the tests or the solver itself.
#
#   docker build -t maths-workbench .
#   docker run --rm maths-workbench                 # the quick tests
#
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
CMD [".venv/bin/python", "tests/quick.py"]
