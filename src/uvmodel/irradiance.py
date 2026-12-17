"""UV irradiance fields in an indoor space.

Each lamp is modelled as an isotropic point source:
    E = P / (4 * pi * r^2)

This ignores reflections from walls and any directionality of the
fixture, so it underestimates the true fluence rate in a real room.
"""
import numpy as np


def point_source_irradiance(power_w, lamp_pos, points):
    """Irradiance (W/m^2) at the given points from a single lamp.

    power_w  : UV output power of the lamp (W)
    lamp_pos : lamp position (x, y, z) in metres
    points   : array of points, shape (..., 3)
    """
    lamp_pos = np.asarray(lamp_pos, dtype=float)
    points = np.asarray(points, dtype=float)

    r2 = np.sum((points - lamp_pos) ** 2, axis=-1)  # squared distance
    r2 = np.maximum(r2, 1e-6)                        # avoid division by zero
    return power_w / (4 * np.pi * r2)


def multi_lamp_irradiance(lamps, points):
    """Total irradiance (W/m^2) from several lamps.

    lamps : sequence of (power_w, (x, y, z)) pairs
    Irradiances from independent sources simply add up.
    """
    points = np.asarray(points, dtype=float)
    total = np.zeros(points.shape[:-1])
    for power_w, pos in lamps:
        total += point_source_irradiance(power_w, pos, points)
    return total


def grid_points(room_size, height, n=100):
    """Build a horizontal grid of points at a given height.

    room_size : (length, width) in metres
    height    : height of the plane above the floor (m)
    Returns X, Y (for plotting) and the points array, shape (n, n, 3).
    """
    length, width = room_size
    x = np.linspace(0, length, n)
    y = np.linspace(0, width, n)
    X, Y = np.meshgrid(x, y)
    points = np.stack([X, Y, np.full_like(X, height)], axis=-1)
    return X, Y, points


def mean_fluence_rate(lamps, room_size, room_height, n=30):
    """Volume-averaged irradiance (W/m^2) over the whole room.

    This is the quantity the room air models need, since an aerosol
    particle travels through the whole volume, not one plane.
    """
    length, width = room_size
    x = np.linspace(0, length, n)
    y = np.linspace(0, width, n)
    z = np.linspace(0, room_height, n)
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    points = np.stack([X, Y, Z], axis=-1)
    return float(np.mean(multi_lamp_irradiance(lamps, points)))