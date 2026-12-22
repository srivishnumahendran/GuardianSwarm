
"""Optional local-state flight-safety projection."""
import numpy as np

def safe_action(action, position, velocity,
                horizontal_speed, vertical_speed):
    """Project next velocity toward an interior flight corridor."""
    a = np.asarray(action, dtype=float).copy()
    p = np.asarray(position, dtype=float)
    v = np.asarray(velocity, dtype=float)

    if a.shape != (4,) or p.shape != (3,) or v.shape != (3,):
        raise ValueError("Incorrect safety-filter input shape")

    if not all(np.isfinite(x).all() for x in (a, p, v)):
        raise ValueError("Non-finite safety-filter input")

    speed = np.array([
        horizontal_speed, horizontal_speed, vertical_speed
    ], dtype=float)

    if np.any(speed <= 0):
        raise ValueError("Speeds must be positive")

    controls = a[[0, 1, 3]] * speed

    # Interior operating corridor; physical limits remain unchanged.
    lower = np.array([-72., -72., 27.])
    upper = np.array([72., 72., 42.])

    forecast = p + 0.3 * v + 0.7 * controls

    for axis in range(3):
        if forecast[axis] > upper[axis]:
            cap = (
                upper[axis] - p[axis] - 0.3 * v[axis]
            ) / 0.7
            controls[axis] = min(controls[axis], cap)

        elif forecast[axis] < lower[axis]:
            floor = (
                lower[axis] - p[axis] - 0.3 * v[axis]
            ) / 0.7
            controls[axis] = max(controls[axis], floor)

    a[[0, 1, 3]] = np.clip(
        controls / speed, -1., 1.
    )

    return a.astype(np.float32)
