# Extracted computational definitions for the final manuscript.
from __future__ import annotations
import numpy as np

def staggered_velocity_to_cartesian(u, v, angle_degrees):
    """Delft3D low-padding U/V edges -> faces, followed by ALFAS rotation.

    Follows Deltares dfm_tools.delft3d4_convert_uv: interpolate each component
    at index-0.5. Closed-boundary sentinel values are zero; outer padding is NaN.
    Arrays have axes (M, N). Face index m uses U(m-1) and U(m).
    """
    u = np.array(np.ma.filled(u, np.nan), dtype=np.float64, copy=True)
    v = np.array(np.ma.filled(v, np.nan), dtype=np.float64, copy=True)
    for field in (u, v):
        invalid = ~np.isfinite(field) | (np.abs(field) > 10000000000.0)
        invalid |= np.isclose(field, -999.0) | np.isclose(field, -999.999)
        field[invalid] = 0.0
    uc, vc = (np.full_like(u, np.nan), np.full_like(v, np.nan))
    uc[1:] = 0.5 * (u[1:] + u[:-1])
    vc[:, 1:] = 0.5 * (v[:, 1:] + v[:, :-1])
    angle = np.deg2rad(angle_degrees)
    return (uc * np.cos(angle) - vc * np.sin(angle), uc * np.sin(angle) + vc * np.cos(angle))
