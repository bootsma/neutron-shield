"""Fixtures for neutron_sim tests (helpers in sim_helpers.py)."""

import pytest
from sim_helpers import SIM, write_xs


@pytest.fixture
def xs_dir(tmp_path):
    d = tmp_path / "xs"
    d.mkdir()
    write_xs(d / "mat_a.h5")
    write_xs(d / "mat_b.h5", sigma_t=[2.0, 2.0, 1.5, 1.0])
    return d


@pytest.fixture
def write_sim(tmp_path):
    def _write(text=SIM, name="sim.yaml"):
        p = tmp_path / name
        p.write_text(text)
        return p
    return _write
