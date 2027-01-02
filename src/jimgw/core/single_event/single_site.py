"""Sky positions that detectors at one site cannot tell apart."""

from collections.abc import Mapping, Sequence

import numpy as np

from jimgw.core.constants import C_SI
from jimgw.core.single_event.detector import GroundBased2G

# Detectors closer than this (m) count as one site.
_SITE_SIZE = 5e4
# Largest angle (rad) between the planes of the detectors of one site.
_LARGEST_TILT = 0.02
_ANGLES = ("ra", "dec", "psi", "theta_jn", "phi_jl")
_PERIODS = {"ra": 2 * np.pi, "psi": np.pi, "phi_jl": 2 * np.pi}


def single_site(
    detectors: Sequence[GroundBased2G],
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return the centre (m) and the normal of the plane of detectors at one site.

    Args:
        detectors: The detectors of the network.

    Returns:
        The two vectors in Earth-fixed coordinates. The normal is the mean over the detectors.
        None for detectors at different sites.
    """
    vertices = np.array([np.asarray(detector.vertex) for detector in detectors])
    if np.linalg.norm(vertices[:, None] - vertices, axis=-1).max() > _SITE_SIZE:
        return None
    normals = []
    for detector in detectors:
        # The response has no component along the normal, so its eigenvalue is the smallest.
        size, axes = np.linalg.eigh(np.asarray(detector.tensor))
        normals.append(axes[:, np.abs(size).argmin()])
    aligned = np.array(normals) @ normals[0]
    if np.abs(aligned).min() < np.cos(_LARGEST_TILT):
        return None
    normal = np.sign(aligned) @ np.array(normals)
    return vertices.mean(0), normal / np.linalg.norm(normal)


def _basis(ra: np.ndarray, dec: np.ndarray, gmst: float) -> tuple[np.ndarray, ...]:
    """Return the directions to the source, of growing polar angle and of growing longitude."""
    longitude = ra - gmst
    sin, cos = np.sin(longitude), np.cos(longitude)
    source = np.stack([np.cos(dec) * cos, np.cos(dec) * sin, np.sin(dec)], -1)
    polar = np.stack([np.sin(dec) * cos, np.sin(dec) * sin, -np.cos(dec)], -1)
    return source, polar, np.stack([-sin, cos, np.zeros_like(sin)], -1)


def equivalent_positions(
    samples: Mapping[str, np.ndarray],
    centre: np.ndarray,
    normal: np.ndarray,
    gmst: float,
    first_vertex: np.ndarray,
) -> list[dict[str, np.ndarray]] | None:
    """Return the eight sources that give almost the same signal at one site.

    A turn of the source by 90 degrees about the normal of the detector plane changes the sign of
    the response, which a turn of the polarization by 90 degrees undoes. The reflection in the plane
    is the signal of the mirrored binary. The signal arrives at the centre of the site at the same
    time in all cases. The eight operations form a group, so each source gives the same set.

    Args:
        samples: Samples with ``ra``, ``dec``, ``psi``, ``theta_jn``, ``phi_jl`` and the time
            ``t_c`` or ``t_det``. Other parameters stay the same.
        centre: Centre of the site (m).
        normal: Unit normal of the plane of the detectors.
        gmst: Greenwich mean sidereal time in radians.
        first_vertex: Position (m) of the detector that ``t_det`` refers to.

    Returns:
        The parameters for each position, with the samples themselves first. None if a parameter
        is missing, or if an angle is not counted from zero.
    """
    time = [name for name in ("t_c", "t_det") if name in samples]
    if len(time) != 1 or any(name not in samples for name in _ANGLES):
        return None
    for name, period in _PERIODS.items():
        if not ((samples[name] >= 0) & (samples[name] <= period)).all():
            return None
    source, polar, east = _basis(samples["ra"], samples["dec"], gmst)
    sin, cos = np.sin(samples["psi"])[:, None], np.cos(samples["psi"])[:, None]
    axis = -polar * sin - east * cos
    lever = centre - (first_vertex if time[0] == "t_det" else 0.0)
    cross = np.cross(np.eye(3), normal)
    result = []
    for mirrored in (False, True):
        for quarter in range(4):
            # Exact quarter turns about the normal, after the reflection in the plane.
            turn = np.linalg.matrix_power(np.outer(normal, normal) + cross, quarter)
            if mirrored:
                turn = turn @ (np.eye(3) - 2 * np.outer(normal, normal))
            there = source @ turn.T
            new = dict(samples)
            if mirrored or quarter:
                new["ra"] = np.arctan2(there[:, 1], there[:, 0]) + gmst
                new["dec"] = np.arcsin(np.clip(there[:, 2], -1, 1))
                _, polar, east = _basis(new["ra"], new["dec"], gmst)
                moved = axis @ turn.T
                new["psi"] = np.arctan2(
                    -np.sum(moved * polar, -1), -np.sum(moved * east, -1)
                ) + (np.pi / 2 if quarter % 2 else 0.0)
                new[time[0]] = samples[time[0]] + (there - source) @ lever / C_SI
                if mirrored:
                    new["theta_jn"] = np.pi - samples["theta_jn"]
                    new["phi_jl"] = samples["phi_jl"] + np.pi
                for name, period in _PERIODS.items():
                    new[name] = np.mod(new[name], period)
            result.append(new)
    return result
