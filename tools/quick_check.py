#!/usr/bin/env python
"""Quick-check attenuation benchmark (design §14), from xsgen HDF5 output only.

Usage:
    python tools/quick_check.py xs_out/                      # checks 1 and 2, print report
    python tools/quick_check.py xs_out/ --md xs_out/QUICK_CHECK.md --csv xs_out/quick_check.csv
    python tools/quick_check.py xs_out/ --concrete concrete_ordinary --energies 2e8 1e9 \
        --low-materials water polyethylene --low-energy 2e6

Method (no 1D solver, no nuclear data needed): the asymptotic attenuation length that a
1D transport solver fed with these P0 transport-corrected data would give deep in an
infinite homogeneous medium. Far from a plane source the fluence approaches one discrete
spatial mode phi_g(x, mu) = psi_g(mu) exp(-kappa x). With isotropic (P0, transport-
corrected) scattering, Sigma_g = sigma_tr and S = nu_scatter_matrix_tc (S[from, to]),
integrating the transport equation over mu gives

    Phi_g = L_g(kappa) * sum_g' S[g', g] Phi_g',   L_g(kappa) = artanh(kappa/Sigma_g)/kappa,

so kappa is the root of s(kappa) = 0, where s is the dominant (real) eigenvalue of the
Metzler matrix B(kappa) = S^T - diag(kappa/artanh(kappa/Sigma_g)). B grows entrywise with
kappa, so s is monotone and bisection on 0 < kappa < min Sigma_g is safe; the transport-
corrected diagonal may be negative. Only groups at or below the source group take part.
If no root exists below min Sigma_g, the deep fluence is set by uncollided neutrons in the
least-attenuated group and kappa = min Sigma_g ("uncollided-limited").

The equilibrium spectrum is the same at every depth in this mode, so the fluence and dose
attenuation lengths (any ICRP 116 weighting) are equal: no dose coefficients are needed.
This replaces steps 2-4 of §14 Check 1 (solver run + fit beyond ~100 cm) by their deep-
penetration limit; a solver/Monte Carlo comparison remains Check 3.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

NCRP144_LAMBDA_G_CM2 = 117.0  # high-energy neutrons in ordinary concrete (NCRP 144)
# Fast-neutron removal cross sections per unit density (cm^2/g), fission spectrum.
# Water: 0.103 cm^-1 at 1 g/cm3 (standard textbook value). Others: pass --low-ref.
REMOVAL_REF_CM2_G = {"water": 0.103}
DEPTHS_CM = (100.0, 200.0, 300.0)


@dataclass
class Result:
    case: str
    material: str
    source_eV: float
    source_group: int
    kappa_per_cm: float
    density_g_cm3: float
    limited_by: str  # "mode" or "uncollided"
    spectrum: np.ndarray
    edges: np.ndarray
    reference_g_cm2: float | None = None
    notes: list[str] = field(default_factory=list)
    input_sha256: str = ""

    @property
    def length_cm(self) -> float:
        return 1.0 / self.kappa_per_cm

    @property
    def lambda_g_cm2(self) -> float:
        return self.density_g_cm3 / self.kappa_per_cm

    @property
    def ratio(self) -> float | None:
        return None if self.reference_g_cm2 is None else self.lambda_g_cm2 / self.reference_g_cm2

    def error_factor(self, depth_cm: float) -> float | None:
        """exp[rho x (1/lambda_v1 - 1/lambda_ref)]: v1 fluence / reference fluence at depth x."""
        if self.reference_g_cm2 is None:
            return None
        return float(np.exp(self.density_g_cm3 * depth_cm * (1.0 / self.lambda_g_cm2 - 1.0 / self.reference_g_cm2)))

    @property
    def mean_energy_eV(self) -> float:
        mid = np.sqrt(self.edges[:-1] * np.maximum(self.edges[1:], 1e-300))
        w = self.spectrum / self.spectrum.sum()
        return float(np.dot(w, mid))

    def fraction_above(self, e_eV: float) -> float:
        w = self.spectrum / self.spectrum.sum()
        return float(w[self.edges[:-1] >= e_eV].sum())


def _inv_leakage(kappa: float, sigma: np.ndarray) -> np.ndarray:
    """1/L_g(kappa) = kappa / artanh(kappa/Sigma_g); equals Sigma_g at kappa = 0."""
    if kappa <= 0.0:
        return sigma.copy()
    return kappa / np.arctanh(np.minimum(kappa / sigma, 1.0 - 1e-15))


def _dominant(B: np.ndarray) -> tuple[float, np.ndarray]:
    w, v = np.linalg.eig(B)
    i = int(np.argmax(w.real))
    vec = np.abs(v[:, i].real)
    return float(w[i].real), vec


def asymptotic_kappa(
    sigma: np.ndarray, S: np.ndarray, top_group: int | None = None, rtol: float = 1e-10
) -> tuple[float, np.ndarray, str]:
    """Deep-penetration decay constant (1/cm) for groups 0..top_group (ascending order).

    sigma: total (transport-corrected) cross section per group; S[from, to] the matching
    transfer matrix. Returns (kappa, equilibrium scalar-flux spectrum over all G groups,
    "mode" | "uncollided").
    """
    sigma = np.asarray(sigma, float)
    S = np.asarray(S, float)
    G = len(sigma)
    top = G - 1 if top_group is None else int(top_group)
    idx = np.arange(top + 1)
    sig, St = sigma[idx], S[np.ix_(idx, idx)].T
    if np.any(sig <= 0):
        raise ValueError("non-positive total cross section in the groups used")

    def s(k: float) -> tuple[float, np.ndarray]:
        return _dominant(St - np.diag(_inv_leakage(k, sig)))

    s0, _ = s(0.0)
    if s0 >= 0:
        raise ValueError("medium is not subcritical in these groups (s(0) >= 0); no decaying mode")
    hi = float(sig.min())
    s_hi, vec = s(hi * (1 - 1e-12))
    spectrum = np.zeros(G)
    if s_hi < 0:
        g = int(np.argmin(sig))
        spectrum[idx[g]] = 1.0
        return hi, spectrum, "uncollided"
    lo = 0.0
    while hi - lo > rtol * hi:
        mid = 0.5 * (lo + hi)
        if s(mid)[0] < 0:
            lo = mid
        else:
            hi = mid
    kappa = 0.5 * (lo + hi)
    _, vec = s(kappa)
    spectrum[idx] = vec
    return kappa, spectrum, "mode"


def load_xs(path: Path) -> dict:
    import h5py

    with h5py.File(path, "r") as f:
        if "nu_scatter_matrix_tc" not in f:
            raise ValueError(f"{path}: no transfer matrices (cross sections only); rerun xsgen with matrices")
        if f.attrs.get("group_order", "ascending") != "ascending":
            raise ValueError(f"{path}: expected ascending group order")
        return {
            "edges": f["group_edges"][()],
            "sigma_tr": f["sigma_tr"][()],
            "S_tc": f["nu_scatter_matrix_tc"][()],
            "density": float(f.attrs["density_g_cm3"]),
            "material": str(f.attrs.get("material", path.stem)),
            "input_sha256": str(f.attrs.get("input_sha256", "")),
        }


def source_group(edges: np.ndarray, e_eV: float) -> tuple[int, str | None]:
    G = len(edges) - 1
    if e_eV >= edges[-1]:
        return G - 1, f"source {e_eV:.3g} eV at/above top edge {edges[-1]:.3g} eV: top group used"
    if e_eV < edges[0]:
        raise ValueError(f"source {e_eV:g} eV below lowest edge {edges[0]:g} eV")
    return int(np.searchsorted(edges, e_eV, side="right") - 1), None


def run_case(xs: dict, case: str, e_eV: float, reference_g_cm2: float | None) -> Result:
    g, note = source_group(xs["edges"], e_eV)
    kappa, spec, how = asymptotic_kappa(xs["sigma_tr"], xs["S_tc"], g)
    r = Result(case, xs["material"], e_eV, g, kappa, xs["density"], how, spec, xs["edges"],
               reference_g_cm2, [note] if note else [], xs["input_sha256"])
    if how == "uncollided":
        r.notes.append("no collided mode below min sigma_tr: uncollided-limited")
    return r


def _fmt(x: float | None, spec: str = ".3g") -> str:
    return "—" if x is None else format(x, spec)


def report_lines(results: list[Result], skipped: list[str]) -> list[str]:
    out = ["# xsgen quick check (design §14)", "",
           "Method: asymptotic (deep-penetration) attenuation of the infinite-medium transport mode "
           "with P0 transport-corrected data (`sigma_tr`, `nu_scatter_matrix_tc`); fluence and dose "
           "lengths are equal in this mode. See `tools/quick_check.py` docstring.", "",
           "| case | material | source (eV) | top group | λ (cm) | λ (g/cm²) | ref (g/cm²) | ratio v1/ref "
           "| error factor 1 m | 2 m | 3 m | ⟨E⟩ eq. spectrum (eV) | >20 MeV frac |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        ef = [_fmt(r.error_factor(d)) for d in DEPTHS_CM]
        out.append(f"| {r.case} | {r.material} | {r.source_eV:.3g} | {r.source_group} | {r.length_cm:.4g} "
                   f"| {r.lambda_g_cm2:.4g} | {_fmt(r.reference_g_cm2, '.4g')} | {_fmt(r.ratio)} | "
                   f"{' | '.join(ef)} | {r.mean_energy_eV:.3g} | {r.fraction_above(2e7):.3f} |")
    notes = [f"- {r.case}/{r.material}@{r.source_eV:.3g} eV: {n}" for r in results for n in r.notes]
    if notes:
        out += ["", "Notes:"] + notes
    if skipped:
        out += ["", "Skipped:"] + [f"- {s}" for s in skipped]
    out += ["", "Error factor = exp[ρx(1/λ_v1 − 1/λ_ref)] = v1 fluence / reference fluence at depth x. "
            "Check 1 reference: NCRP 144, λ = 117 g/cm² for high-energy neutrons in ordinary concrete. "
            "Check 2 reference: fast-neutron removal cross section (fission spectrum): indicative only, "
            "expect agreement within ~10–30 %. Check 3 (OpenMC / PHITS / FLUKA multi-shell comparison) "
            "is not automated."]
    hashes = {r.material: r.input_sha256 for r in results if r.input_sha256}
    if hashes:
        out += ["", "Input hashes (xsgen `input_sha256`):"] + [f"- {m}: `{h}`" for m, h in hashes.items()]
    return out


def write_csv(path: Path, results: list[Result]) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["case", "material", "source_eV", "lambda_cm", "lambda_g_cm2", "reference_g_cm2", "ratio"]
                   + [f"error_factor_{int(d)}cm" for d in DEPTHS_CM] + ["limited_by"])
        for r in results:
            w.writerow([r.case, r.material, r.source_eV, r.length_cm, r.lambda_g_cm2, r.reference_g_cm2, r.ratio]
                       + [r.error_factor(d) for d in DEPTHS_CM] + [r.limited_by])


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("xs_dir", type=Path, help="xsgen output folder (<material>.h5)")
    p.add_argument("--concrete", default="concrete_ordinary", help="Check 1 material")
    p.add_argument("--energies", type=float, nargs="+", default=[2e8, 1e9], help="Check 1 source energies (eV)")
    p.add_argument("--ref", type=float, default=NCRP144_LAMBDA_G_CM2, help="Check 1 reference λ (g/cm²)")
    p.add_argument("--low-materials", nargs="*", default=["water", "polyethylene"], help="Check 2 materials")
    p.add_argument("--low-energy", type=float, default=2e6, help="Check 2 source energy (eV)")
    p.add_argument("--low-ref", type=str, default=None,
                   help='Check 2 removal references, JSON {"material": Sigma_R/rho in cm2/g}')
    p.add_argument("--md", type=Path, help="write a Markdown summary")
    p.add_argument("--csv", type=Path, help="write a CSV table")
    a = p.parse_args(argv)

    removal = dict(REMOVAL_REF_CM2_G)
    if a.low_ref:
        removal.update(json.loads(a.low_ref))
    results: list[Result] = []
    skipped: list[str] = []

    def load(name: str) -> dict | None:
        path = a.xs_dir / f"{name}.h5"
        if not path.is_file():
            skipped.append(f"{name}: {path} not found")
            return None
        try:
            return load_xs(path)
        except ValueError as e:
            skipped.append(str(e))
            return None

    xs = load(a.concrete)
    if xs is not None:
        for e in a.energies:
            results.append(run_case(xs, "check1", e, a.ref))
    for name in a.low_materials:
        xs = load(name)
        if xs is not None:
            ref = removal.get(name)
            results.append(run_case(xs, "check2", a.low_energy, None if ref is None else 1.0 / ref))

    lines = report_lines(results, skipped)
    print("\n".join(lines))
    for out in (a.md, a.csv):
        if out:
            out.parent.mkdir(parents=True, exist_ok=True)
    if a.md:
        a.md.write_text("\n".join(lines) + "\n")
    if a.csv:
        write_csv(a.csv, results)
    return 0 if results else 1


if __name__ == "__main__":
    sys.exit(main())
