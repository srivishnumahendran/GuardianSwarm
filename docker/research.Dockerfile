# syntax=docker/dockerfile:1
# Research image: the simulator, the trained policies and the full test suite.
# Never deployed. Used to run tests, regenerate studio data and train the lab policies.
# The three dependency stages are independent, so BuildKit builds them in parallel.
FROM python:3.12.16-slim-bookworm AS base
ENV PIP_DISABLE_PIP_VERSION_CHECK=1

# pybullet 3.2.7 has no cp312 wheel, so it is compiled from source. The full Python image
# already ships a compiler, which avoids a separate apt download.
FROM python:3.12.16-bookworm AS pybullet
RUN pip wheel --no-deps -w /wheels pybullet==3.2.7

FROM base AS torch
RUN pip install --no-cache-dir --prefix=/deps torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu

FROM base AS wheels
COPY requirements.txt /tmp/requirements.txt
RUN grep -v '^pybullet==' /tmp/requirements.txt > /tmp/direct.txt \
 && pip wheel --no-deps -w /wheels -r /tmp/direct.txt

FROM base AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 NUMBA_CACHE_DIR=/tmp/numba
COPY --from=torch /deps /usr/local
COPY --from=pybullet /wheels /wheels
COPY --from=wheels /wheels /wheels
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir --find-links /wheels -r /tmp/requirements.txt \
 && pip check && pip freeze > /opt/research.freeze.txt && rm -rf /wheels
WORKDIR /work
CMD ["python", "-m", "pytest", "-q"]
