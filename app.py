"""GuardianSwarm: interactive replay and evaluation of the pre-trained policies.

Start with `bash run_gui.sh` and open http://localhost:8501.
"""
import json
from pathlib import Path

import pandas as pd
import streamlit as st
import torch
from streamlit.runtime.scriptrunner import get_script_run_ctx

from swarm.checkpoints import ALGORITHM_LABELS, BY_ALGORITHM, available
from swarm.config import SCENARIOS, load_config
from swarm.evaluation import load_policy, run_episode, sha256_file
from swarm.visualization import replay_figure

PROJECT_ROOT = Path(__file__).resolve().parent
RUNS_DIR = PROJECT_ROOT / "runs"

BASELINES = {
    "Rule-based pursuit": "pursuit",
    "Random actions": "random",
    "Hover": "hover",
}


def policy_options():
    """Label -> checkpoint path, grouped by algorithm."""
    options = {}
    for algorithm, entries in BY_ALGORITHM.items():
        for entry in entries:
            if entry.exists:
                options[f"{ALGORITHM_LABELS[algorithm]} · {entry.variation} · {entry.title.split(' - ', 1)[1]}"] = entry.path
    return options


def metric_row(metrics):
    labels = ["Intercepted", "Breached", "Unresolved", "Weighted protection", "Flight collisions"]
    values = [
        f"{metrics['interception_rate']:.0%}",
        f"{metrics['breach_rate']:.0%}",
        f"{metrics['unresolved_rate']:.0%}",
        f"{metrics['weighted_protection_score']:.2f}",
        str(metrics["collisions"]),
    ]
    for column, label, value in zip(st.columns(len(labels)), labels, values):
        column.metric(label, value)


def checkpoint_table():
    rows = []
    for algorithm, entries in BY_ALGORITHM.items():
        for entry in entries:
            rows.append(
                dict(
                    algorithm=ALGORITHM_LABELS[algorithm],
                    variation=entry.variation,
                    file=entry.file,
                    transitions=f"{entry.steps:,}",
                    seed=entry.seed,
                    best_validation=f"{entry.best_validation:.4f}",
                    present=entry.exists,
                )
            )
    return pd.DataFrame(rows)


PLAYBACK_SPEEDS = {"Slow": 1, "Normal": 2, "Fast": 4, "Faster": 6, "Turbo": 8}
TICK_SECONDS = 0.2


def _advance_playback(index, last, speed_name):
    """Next frame index and whether playback reached the final frame."""
    steps = PLAYBACK_SPEEDS.get(speed_name, PLAYBACK_SPEEDS["Normal"])
    index = min(int(index) + steps, last)
    return index, index >= last


def _render_frame(replay, frames, index, key):
    """Scrubber, frame caption and animated chart for one replay frame."""
    last = len(frames) - 1
    index = min(max(int(index), 0), last)
    st.slider("Replay frame", 0, last, index, key=f"index_{key}")
    frame = frames[index]
    st.caption(f"Control step {frame['step']} · {frame['time']:.2f} simulated seconds")
    st.plotly_chart(replay_figure(replay, index=index), use_container_width=True)


@st.fragment(run_every=TICK_SECONDS)
def playback_clock(key):
    """Timer that moves the scrubber and re-renders the whole app.

    Plotly charts only update reliably when the app re-renders from main
    script scope, so the timer fragment never draws the chart itself. On every
    tick (a fragment-only rerun, detected via ``fragment_ids_this_run``) it
    advances the frame index and requests a full app rerun through
    ``st.rerun``. During full reruns it only emits an invisible placeholder
    and stays inert, which is what prevents rerun loops.
    """
    ctx = get_script_run_ctx()
    if ctx is None or not ctx.fragment_ids_this_run:
        st.html("<span></span>")
        return
    if not st.session_state.get(f"playing_{key}", False):
        return
    replay = st.session_state["replay"]
    last = len(replay["frames"]) - 1
    index, finished = _advance_playback(
        st.session_state.get(f"index_{key}", 0),
        last,
        st.session_state.get(f"speed_{key}", "Normal"),
    )
    st.session_state[f"index_{key}"] = index
    if finished:
        st.session_state[f"playing_{key}"] = False
    st.rerun(scope="app")


st.set_page_config(page_title="GuardianSwarm", page_icon="🛸", layout="wide")
st.markdown(
    "<style>.block-container{padding-top:2rem}h1{letter-spacing:-.04em}</style>",
    unsafe_allow_html=True,
)
st.title("GuardianSwarm")
st.caption("Multi-agent drone coordination in simulated urban airspace")
torch.set_num_threads(1)

options = policy_options()
with st.sidebar:
    st.header("Simulation controls")
    selection = st.selectbox(
        "Policy",
        list(BASELINES) + list(options),
        format_func=lambda label: label,
    )
    scenario = st.selectbox("Scenario", list(SCENARIOS))
    seed = st.number_input(
        "Episode seed", min_value=10000, max_value=19999, value=10000, step=1
    )
    st.caption("Seeds in this range are reserved for final testing. Training and validation use other seeds.")
    run = st.button("Run simulation", type="primary", use_container_width=True)

tabs = st.tabs(["Simulation replay", "Policies & training", "Environment details"])

if run:
    if selection in BASELINES:
        policy = BASELINES[selection]
        config = load_config(str(PROJECT_ROOT / "configs" / "main.yaml"))["env"]
        meta = dict(name=policy, training_steps=0, training_seed=None)
    else:
        checkpoint = options[selection]
        try:
            policy, saved = load_policy(checkpoint)
        except Exception as exc:
            st.error(f"Checkpoint could not be loaded: {type(exc).__name__}: {exc}")
            st.stop()
        report = saved.get("compatibility") or {}
        if not report.get("ok", True):
            st.error("This checkpoint is not compatible with the current source: "
                     + "; ".join(report.get("blocking", [])))
            st.stop()
        config = saved["config"]["env"]
        meta = dict(
            name=saved["algorithm"],
            training_steps=saved["step"],
            training_seed=saved["seed"],
            checkpoint_sha256=sha256_file(checkpoint),
        )
    with st.spinner("Running the policy in PyFlyt. The first run also compiles physics kernels…"):
        try:
            metrics, replay = run_episode({**config, **SCENARIOS[scenario]}, policy, int(seed), record=True)
            replay["policy"] = meta
            old_key = st.session_state.pop("playback_key", None)
            if old_key:
                st.session_state.pop(f"playing_{old_key}", None)
                st.session_state.pop(f"index_{old_key}", None)
            key = f"{meta['name']}_{replay['seed']}_{scenario}"
            st.session_state.playback_key = key
            st.session_state[f"index_{key}"] = 0
            st.session_state[f"playing_{key}"] = False
            st.session_state.replay = replay
            st.session_state.scenario = scenario
            st.session_state.pop("download_html", None)
        except Exception as exc:
            st.error(f"Simulation failed: {type(exc).__name__}: {exc}")

with tabs[0]:
    if "replay" not in st.session_state:
        st.info("Select a policy from the sidebar and run a simulation.")
        st.markdown(
            "Blue drones are defenders; red drones are intruders. Five colored assets sit within the original city layout. "
            "The replay supports rotation, zoom, a frame slider and an offline animated export."
        )
    else:
        replay = st.session_state.replay
        frames = replay["frames"]
        metrics = replay["metrics"]
        meta = replay["policy"]
        key = st.session_state.get(
            "playback_key", f"{meta['name']}_{replay['seed']}_{st.session_state.scenario}"
        )
        st.subheader(f"{meta['name'].upper()} · {st.session_state.scenario}")
        st.caption(
            f"Training transitions: {meta['training_steps']:,} · Episode seed: {replay['seed']} · Weather: {replay['frames'][0]['weather']}"
        )
        metric_row(metrics)
        playing = st.session_state.get(f"playing_{key}", False)
        controls = st.columns([1, 1, 2])
        if playing:
            if controls[0].button("⏸ Pause", key=f"pause_{key}"):
                st.session_state[f"playing_{key}"] = False
                st.rerun(scope="app")
            if controls[1].button("↻ Restart", key=f"restart_{key}"):
                st.session_state[f"index_{key}"] = 0
        else:
            if controls[0].button("▶ Play", key=f"play_{key}"):
                base = int(st.session_state.get(f"index_{key}", 0))
                st.session_state[f"index_{key}"] = base if base < len(frames) - 1 else 0
                st.session_state[f"playing_{key}"] = True
                st.rerun(scope="app")
            if controls[1].button("↻ Restart", key=f"restart_{key}"):
                st.session_state[f"index_{key}"] = 0
        controls[2].selectbox(
            "Playback speed",
            list(PLAYBACK_SPEEDS),
            key=f"speed_{key}",
            label_visibility="collapsed",
        )
        _render_frame(replay, frames, st.session_state.get(f"index_{key}", 0), key)
        if playing:
            playback_clock(key)
        st.caption(
            "Use ▶ Play to run the replay automatically, or drag the frame slider and rotate or zoom manually. "
            "Interception is a 3 m proximity event; intruder crashes are separate from interceptions. "
            "The display shows full state, while trained actors act on local observations only."
        )
        left, right = st.columns(2)
        left.download_button(
            "Download replay data",
            json.dumps(replay, indent=2),
            "guardian_replay.json",
            "application/json",
        )
        if right.button("Prepare animated offline replay"):
            st.session_state.download_html = replay_figure(replay).to_html(
                include_plotlyjs=True, full_html=True, auto_play=False
            )
        if "download_html" in st.session_state:
            right.download_button(
                "Download animated HTML",
                st.session_state.download_html,
                "guardian_replay.html",
                "text/html",
            )
        with st.expander("Episode events and metric definitions"):
            st.dataframe(pd.DataFrame(replay["events"]), use_container_width=True)
            st.json(metrics)
            st.write(
                "Weighted protection = intercepted target value / all target value. Asset protection counts unbreached unique assets. "
                "Coordination efficiency measures non-duplicate nearest-intruder assignments; it is a proxy."
            )

with tabs[1]:
    st.subheader("Pre-trained policies")
    st.dataframe(checkpoint_table(), use_container_width=True, hide_index=True)
    st.caption(
        "Each algorithm provides three variants: v1 and v2 are the validation-selected and final-step policies of the same "
        "250k run; v3 is a shorter Option A warm-start or fine-tune variant, trained in the Option A environment."
    )
    updates = sorted(RUNS_DIR.rglob("updates.jsonl"))
    if updates:
        st.subheader("Training runs")
        selected = st.selectbox("Training run", [str(path.parent) for path in updates])
        data = pd.read_json(Path(selected) / "updates.jsonl", lines=True)
        fields = [
            field
            for field in ("mean_return", "interception_rate", "policy_loss", "value_loss", "q_loss")
            if field in data
        ]
        if fields:
            st.line_chart(data.set_index("step")[fields])
        st.dataframe(data.tail(15), use_container_width=True)
    else:
        st.caption("Training curves appear when a run writes updates.jsonl.")
    results = sorted((PROJECT_ROOT / "results").rglob("summary.csv"))
    if results:
        selected = st.selectbox("Evaluation summary", [str(path) for path in results])
        st.dataframe(pd.read_csv(selected), use_container_width=True)
    else:
        st.caption("Evaluation summaries appear after evaluate.py and analyze.py run.")

with tabs[2]:
    st.markdown(
        "**3 defenders · 3 intruders · 5 protected assets · 12 other buildings**\n\n"
        "Actors use 86 normalized observations and four continuous controls: world X velocity, world Y velocity, yaw rate and vertical velocity. "
        "PyFlyt handles quadrotor dynamics at 240 Hz; decisions normally run at 20 Hz. "
        "Fog/rain reduce observation range; wind applies a time-varying field. Weather is a controlled simulation abstraction, not a meteorological model.\n\n"
        "IPPO has three local actor/critic pairs. Original MAPPO uses independent actors and central critics; the v4 shared variant uses one shared actor and one central team critic. "
        "MANSAC is this project's multi-agent SAC-family implementation, with three stochastic actors and three centralized twin-Q pairs."
    )
