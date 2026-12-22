from pathlib import Path
from streamlit.testing.v1 import AppTest


def test_dashboard_loads():
    app=AppTest.from_file(str(Path(__file__).resolve().parents[1]/"app.py")).run(timeout=30)
    assert not app.exception
    assert app.title[0].value=="GuardianSwarm"
    assert len(app.tabs)==3
