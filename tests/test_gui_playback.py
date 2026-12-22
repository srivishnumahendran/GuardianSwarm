"""The demo's ▶ play button drives the frame scrubber like a video."""
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from app import PLAYBACK_SPEEDS, _advance_playback

# Mirrors the replay tab: while playing, a timer fragment nudges the frame
# index and the chart re-renders from the main script.
_PLAYBACK_SCRIPT = """
import streamlit as st
import numpy as np
from app import PLAYBACK_SPEEDS, _render_frame, playback_clock


def fake_replay(n=6):
    rng = np.random.default_rng(3)
    positions = rng.uniform(-10, 10, (6, 3))
    frames = [
        dict(positions=positions.copy(), alive=np.ones(6, float),
             step=i * 4, time=round(i * 0.5, 2),
             poi_positions=np.zeros((5, 3)), poi_values=np.ones(5), weather="clear")
        for i in range(n)
    ]
    return dict(schema_version=2, config={}, seed=10000, frames=frames, events=[],
                metrics=dict(interception_rate=1.0, breach_rate=0.0, unresolved_rate=0.0,
                             weighted_protection_score=1.0, collisions=0),
                policy=dict(name="fake"))


if "replay" not in st.session_state:
    st.session_state["replay"] = fake_replay()
    st.session_state["playback_key"] = "tt"
    st.session_state["scenario"] = "standard"
    st.session_state["index_tt"] = 0
key = "tt"
frames = st.session_state["replay"]["frames"]
last = len(frames) - 1
playing = st.session_state.get(f"playing_{key}", False)
c0, c1, c2 = st.columns([1, 1, 2])
if playing:
    if c0.button("⏸ Pause", key=f"pause_{key}"):
        st.session_state[f"playing_{key}"] = False
else:
    if c0.button("▶ Play", key=f"play_{key}"):
        base = int(st.session_state.get(f"index_{key}", 0))
        st.session_state[f"index_{key}"] = base if base < last else 0
        st.session_state[f"playing_{key}"] = True
if c1.button("↻ Restart", key=f"restart_{key}"):
    st.session_state[f"index_{key}"] = 0
c2.selectbox("Playback speed", list(PLAYBACK_SPEEDS), key=f"speed_{key}",
             label_visibility="collapsed")
_render_frame(st.session_state["replay"], frames,
              st.session_state.get(f"index_{key}", 0), key)
if playing:
    playback_clock(key)
"""


# Starts directly in the playing state so a fragment-only tick (simulated with
# a fake run context) advances the scrubber toward the final frame.
_CLOCK_TICK_SCRIPT = """
import streamlit as st
import numpy as np
import app as app_mod
from app import playback_clock


class FakeCtx:
    fragment_ids_this_run = ["clock"]


app_mod.get_script_run_ctx = lambda: FakeCtx()

if "index_tt" not in st.session_state:
    rng = np.random.default_rng(3)
    positions = rng.uniform(-10, 10, (6, 3))
    st.session_state["replay"] = dict(
        schema_version=2, config={}, seed=10000,
        frames=[
            dict(positions=positions.copy(), alive=np.ones(6, float),
                 step=i * 4, time=round(i * 0.5, 2),
                 poi_positions=np.zeros((5, 3)), poi_values=np.ones(5), weather="clear")
            for i in range(6)
        ],
        events=[], metrics=dict(interception_rate=1.0, breach_rate=0.0,
            unresolved_rate=0.0, weighted_protection_score=1.0, collisions=0),
        policy=dict(name="fake"))
    st.session_state["playback_key"] = "tt"
    st.session_state["scenario"] = "standard"
    st.session_state["index_tt"] = 2
    st.session_state["playing_tt"] = True
playback_clock("tt")
"""


def test_static_scrubber_has_play_button():
    app = AppTest.from_string(_PLAYBACK_SCRIPT).run(timeout=30)
    assert not app.exception
    assert any(button.label == "▶ Play" for button in app.button)
    assert app.slider[0].label == "Replay frame"


def test_play_enters_playing_state_and_creates_clock():
    app = AppTest.from_string(_PLAYBACK_SCRIPT).run(timeout=30)
    assert not app.exception
    play = next(button for button in app.button if button.label == "▶ Play")
    play.click().run(timeout=30)
    # The play handler requests an app rerun to switch into playing mode.
    app.run(timeout=30)
    assert not app.exception
    assert app.session_state["playing_tt"] is True
    # The timer fragment exists while playing and its placeholder reveals the
    # Pause button in the main script.
    assert any(button.label == "⏸ Pause" for button in app.button)


def test_clock_stays_inert_during_full_reruns():
    """A full rerun must not advance the frame; only the timer does."""
    app = AppTest.from_string(_PLAYBACK_SCRIPT).run(timeout=30)
    assert not app.exception
    play = next(button for button in app.button if button.label == "▶ Play")
    play.click().run(timeout=30)
    app.run(timeout=30)
    index_before = app.session_state["index_tt"]
    app.run(timeout=30)
    assert not app.exception
    assert app.session_state["index_tt"] == index_before


def test_clock_advances_to_last_frame_and_stops():
    """A timer tick advances the index; playback stops at the final frame."""
    app = AppTest.from_string(_CLOCK_TICK_SCRIPT).run(timeout=30)
    assert not app.exception
    for _ in range(6):
        if not app.session_state["playing_tt"]:
            break
        app.run(timeout=30)
    assert not app.exception
    assert app.session_state["index_tt"] == 5
    assert app.session_state["playing_tt"] is False


@pytest.mark.parametrize(
    "speed,start,expected",
    [
        ("Slow", 0, 1),
        ("Normal", 0, 2),
        ("Turbo", 0, 8),
        ("Normal", 48, 50),
        ("Normal", 62, 63),
        ("Normal", 63, 63),
    ],
)
def test_advance_math(speed, start, expected):
    index, finished = _advance_playback(start, 63, speed)
    assert index == expected
    assert finished == (expected >= 63)