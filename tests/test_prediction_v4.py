
import numpy as np
from swarm.prediction import predicted_progress

def test_stationary_defender():
    p = np.array([[10., 0., 30.]])
    v = np.array([[2., 0., 0.]])
    start = np.array([0., 0., 30.])
    assert predicted_progress(start, start, p, v) == 0.

def test_predicted_direction():
    p = np.array([[10., 0., 30.]])
    v = np.array([[2., 0., 0.]])
    start = np.array([0., 0., 30.])
    assert predicted_progress(start, [1., 0., 30.], p, v) > 0.
    assert predicted_progress(start, [-1., 0., 30.], p, v) < 0.

def test_no_visible_intruders():
    assert predicted_progress(
        [0., 0., 20.], [1., 0., 20.], [], []
    ) == 0.
