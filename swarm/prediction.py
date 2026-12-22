
"""Short-horizon interception prediction."""
import numpy as np

def predicted_progress(start, end, intruders, velocities, horizon=1.5):
    """Reward own movement toward a predicted intercept position."""
    start = np.asarray(start)
    end = np.asarray(end)
    intruders = np.asarray(intruders)
    velocities = np.asarray(velocities)

    if len(intruders) == 0:
        return 0.0

    future = intruders + float(horizon) * velocities

    future[:, :2] = np.clip(future[:, :2], -75., 75.)
    future[:, 2] = np.clip(future[:, 2], 2., 46.)

    before = float(
        np.linalg.norm(future - start, axis=1).min()
    )
    after = float(
        np.linalg.norm(future - end, axis=1).min()
    )

    return float(np.clip(before - after, -2., 2.))
