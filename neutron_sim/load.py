"""Read simulation.yaml, the restart source file and the material files; validate everything up front.

All problems found are collected and raised together as one `InputError`, before any computation.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pydantic import ValidationError
from ruamel.yaml import YAML
from ruamel.yaml.error import YAMLError

from .models import RestartFile, Simulation
from .rebin import range_errors, rebin
from .xsdata import MaterialXS, load_materials


class InputError(Exception):
    """One or more input problems; `errors` lists them all."""

    def __init__(self, errors: list[str]):
        self.errors = list(errors)
        super().__init__("\n".join(f"- {e}" for e in self.errors))


@dataclass(frozen=True)
class Problem:
    yaml_path: Path
    yaml_text: str
    simulation: Simulation
    source_file: Path | None  # restart file given as `source: <file>`, if any
    data_dir: Path
    materials: dict[str, MaterialXS]
    group_edges: np.ndarray  # G+1, eV, ascending
    source_groups: np.ndarray  # G, source intensity per group (source units)
    outer_radii_cm: np.ndarray  # L, outer radius of each layer

    @property
    def n_groups(self) -> int:
        return len(self.group_edges) - 1


def _read_yaml(path: Path) -> tuple[object, str]:
    try:
        text = path.read_text()
    except OSError as e:
        raise InputError([f"cannot read {path}: {e}"]) from None
    try:
        return YAML(typ="safe", pure=True).load(text), text
    except YAMLError as e:
        raise InputError([f"{path}: invalid YAML: {e}"]) from None


def _format_validation_errors(exc: ValidationError, raw, prefix: str = "") -> list[str]:
    out = []
    for err in exc.errors():
        parts = []
        loc = err["loc"]
        for i, p in enumerate(loc):
            if isinstance(p, int):
                parts[-1] += f"[{p}]"
                if loc[:i] == ("geometry",) and isinstance(raw, dict):
                    layers = raw.get("geometry")
                    if isinstance(layers, list) and p < len(layers) and isinstance(layers[p], dict) and "name" in layers[p]:
                        parts[-1] += f" ({layers[p]['name']})"
            else:
                parts.append(str(p))
        where = prefix + ".".join(parts)
        msg = err["msg"].removeprefix("Value error, ")
        for m in msg.split("; "):
            out.append(f"{where}: {m}" if where else m)
    return out


def load_problem(yaml_path: str | Path, data_dir: str | Path = "xs_out") -> Problem:
    yaml_path, data_dir = Path(yaml_path), Path(data_dir)
    raw, text = _read_yaml(yaml_path)
    if not isinstance(raw, dict):
        raise InputError([f"{yaml_path}: expected a mapping with 'source', 'geometry' and optional 'settings'"])
    errors: list[str] = []

    # `source: <file>` -> restart file (path relative to the simulation YAML)
    source_file, restart_failed = None, False
    if isinstance(raw.get("source"), str):
        source_file = Path(raw["source"])
        if not source_file.is_absolute():
            source_file = yaml_path.parent / source_file
        try:
            rraw, _ = _read_yaml(source_file)
            restart = RestartFile.model_validate(rraw)
            raw = {**raw, "source": restart.source.model_dump(exclude_none=True)}
        except InputError as e:
            restart_failed = True
            errors += [f"source file: {m}" for m in e.errors]
        except ValidationError as e:
            restart_failed = True
            errors += _format_validation_errors(e, rraw, prefix=f"source file {source_file}: ")

    sim = None
    try:
        sim = Simulation.model_validate(raw)
    except ValidationError as e:
        msgs = _format_validation_errors(e, raw)
        if restart_failed:  # already reported against the restart file
            msgs = [m for m in msgs if not m.startswith("source")]
        errors += msgs

    # Material files: check every layer name that parsed, even if other fields failed
    layers = raw.get("geometry") if isinstance(raw.get("geometry"), list) else []
    names = [la["name"] for la in layers if isinstance(la, dict) and isinstance(la.get("name"), str)
             and la["name"] and not any(c in la["name"] for c in "/\\")]
    settings = raw.get("settings") if isinstance(raw.get("settings"), dict) else {}
    tc = settings.get("transport_correction", True)
    materials, mat_errors = load_materials(names, data_dir, tc if isinstance(tc, bool) else True)
    errors += mat_errors

    edges = next(iter(materials.values())).group_edges if materials and not mat_errors else None
    if sim is not None and edges is not None:
        errors += range_errors(sim.source, edges)

    if errors or sim is None:
        raise InputError(errors or ["invalid input"])
    return Problem(
        yaml_path=yaml_path, yaml_text=text, simulation=sim, source_file=source_file, data_dir=data_dir,
        materials=materials, group_edges=edges, source_groups=rebin(sim.source, edges),
        outer_radii_cm=sim.outer_radii_cm,
    )
