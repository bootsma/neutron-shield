"""Map a source spectrum (bins or discrete lines) onto the multigroup structure.

Bins: intensity is assumed flat per unit lethargy inside each source bin (default) or flat per
unit energy (`within_bin: energy`) and split by overlap fraction. Lines: the whole intensity goes
to the group containing E (a line on an interior edge goes to the upper group; a line on the top
edge goes to the top group). Any nonzero intensity outside [E_min, E_max] of the groups is an
error, never clipped.
"""

from __future__ import annotations

import numpy as np

from .models import Source

EDGE_RTOL = 1e-10  # tolerance on the outer group edges (restart files repeat them exactly)


def _fmt(e: float) -> str:
    return f"{e:.6g} eV"


def range_errors(source: Source, group_edges: np.ndarray) -> list[str]:
    """Messages for every bin/line with nonzero intensity that is not entirely inside the groups."""
    lo_g, hi_g = group_edges[0] * (1 - EDGE_RTOL), group_edges[-1] * (1 + EDGE_RTOL)
    s = source.intensity
    errors = []
    if source.edges_eV is not None:
        e = source.edges_eV
        for i in np.nonzero(s > 0)[0]:
            if e[i] < lo_g or e[i + 1] > hi_g:
                errors.append(
                    f"source bin {i} [{_fmt(e[i])}, {_fmt(e[i + 1])}] has intensity {s[i]:g} outside the group "
                    f"range [{_fmt(group_edges[0])}, {_fmt(group_edges[-1])}]"
                )
    else:
        e = source.energies_eV
        for i in np.nonzero(s > 0)[0]:
            if e[i] < lo_g or e[i] > hi_g:
                errors.append(
                    f"source line {i} at {_fmt(e[i])} (intensity {s[i]:g}) is outside the group "
                    f"range [{_fmt(group_edges[0])}, {_fmt(group_edges[-1])}]"
                )
    return errors


def rebin(source: Source, group_edges: np.ndarray) -> np.ndarray:
    """Source intensity per group (length G, ascending groups); preserves the total."""
    group_edges = np.asarray(group_edges, dtype=float)
    errors = range_errors(source, group_edges)
    if errors:
        raise ValueError("; ".join(errors))
    G = len(group_edges) - 1
    s = source.intensity
    out = np.zeros(G)
    if source.energies_eV is not None:
        idx = np.searchsorted(group_edges, source.energies_eV, side="right") - 1
        idx = np.clip(idx, 0, G - 1)  # within EDGE_RTOL of the outer edges
        np.add.at(out, idx, s)
        return out

    e = np.clip(source.edges_eV, group_edges[0], group_edges[-1])  # only zero-intensity or rounding
    lo, hi = e[:-1, None], e[1:, None]
    olo = np.maximum(lo, group_edges[None, :-1])
    ohi = np.minimum(hi, group_edges[None, 1:])
    if source.within_bin == "lethargy":
        width = np.log(hi / lo)
        overlap = np.log(np.maximum(ohi, olo) / olo)
    else:
        width = hi - lo
        overlap = np.maximum(ohi - olo, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = np.where(width > 0, overlap / width, 0.0)
    # Rows of a bin inside the range sum to 1 up to round-off; normalise them exactly
    rows = frac.sum(axis=1, keepdims=True)
    frac = np.divide(frac, rows, out=np.zeros_like(frac), where=rows > 0)
    return (s[:, None] * frac).sum(axis=0)
