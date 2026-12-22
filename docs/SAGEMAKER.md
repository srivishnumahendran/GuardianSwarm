# SageMaker operation

Use a persistent project location such as the JupyterLab workspace under
`/home/sagemaker-user`. Keep the extracted project separate from the old environment.
Run shell commands from a terminal, not as bare Python notebook code.

```bash
cd GuardianSwarm
bash scripts/setup_sagemaker.sh
source .venv/bin/activate
python -m pytest -q
python scripts/run_experiments.py --stage smoke
```
The first physics call compiles Numba kernels; subsequent calls are faster. Training
does not require a display, EGL, X11, OpenGL GPU rendering or desktop forwarding.
PyBullet TinyRenderer produces RGB frames in DIRECT mode. Torch can use CUDA while
physics workers use CPU. Check `verification/preflight_local.json` on the actual instance.

If installation reports an unrelated base-image dependency conflict, do not upgrade
every package in the base environment. The project venv shadows only its pins; use
the preflight and tests to check the project. If Torch cannot import due to a base
image conflict, a clean Python 3.11 venv with project requirements and a Torch build
matching the driver is the fallback. Save the error output before changing anything.
No automatic driver/CUDA installation is performed.

## Runtime and recovery

Run `python scripts/benchmark.py --num-envs 2` and compare with four workers before
choosing concurrency. Increase workers only if CPU and memory permit. `--device cpu`
is supported; CUDA is not a requirement for the small MLPs. Benchmark output is a
physics-only lower-bound estimate; validation, optimization, checkpoints and process
startup add overhead. Training JSONL reports measured total throughput.

For a long run, a persistent terminal or tmux avoids a browser disconnect stopping
your shell. A detached command is also possible:

```bash
mkdir -p logs
nohup python -u scripts/run_experiments.py --stage main > logs/main.log 2>&1 &
```

This does not prevent AWS instance shutdown or stopping a Studio application.
Use `--resume` after interruption. Copy/download results and checkpoints before deleting
the space or storage. The script does not upload data to external tracking services.
Never load an untrusted `.pt` file: resumable checkpoints contain Python/NumPy state.

## Dashboard

```bash
python -m streamlit run app.py --server.address 0.0.0.0 --server.port 8501
```

Use SageMaker's authenticated proxy to port 8501. Typical JupyterLab paths replace
the trailing `lab...` portion with `proxy/8501/`, retaining the existing domain and
Jupyter app prefix. Studio Classic, newer Studio JupyterLab and Notebook Instances
have different prefixes. Do not copy a fabricated account-specific URL. Keep the
trailing slash. If your environment returns 404 or websocket errors, share its URL
shape without tokens so the prefix can be configured. Authentication/CORS protections
are not disabled by default.

AWS reference: https://repost.aws/knowledge-center/sagemaker-config-streamlit-gradio

The fully embedded HTML replay and MP4 are a separate reliable demo route. Download
them and open locally if the authenticated proxy is unavailable. No tunnel service
or public endpoint is required.
