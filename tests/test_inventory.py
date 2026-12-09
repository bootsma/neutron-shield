"""Law inventory on ENDF/B-VIII.0 (skipped without nuclear data)."""

from xsgen.transfer.inventory import ELASTIC_LAW, nuclide_inventory, summarize, thermal_inventory
from xsgen.tsl import TSL


def test_h1_only_elastic(endf8):
    entries = nuclide_inventory(endf8.nuclide_data("H1"))
    assert [(e.mt, e.law, e.frame) for e in entries] == [(2, ELASTIC_LAW, "cm")]


def test_fe56_levels_and_correlated(endf8):
    entries = nuclide_inventory(endf8.nuclide_data("Fe56"))
    laws = {e.law for e in entries}
    assert {ELASTIC_LAW, 3, 61} <= laws
    assert all(e.law == 3 for e in entries if 51 <= e.mt <= 90)
    n2n = [e for e in entries if e.mt == 16]
    assert n2n and n2n[0].yield_ == "2"
    assert not any(e.law < 0 or e.fission for e in entries)


def test_summary_counts_add_up(endf8):
    entries = nuclide_inventory(endf8.nuclide_data("O16")) + nuclide_inventory(endf8.nuclide_data("Si28"))
    assert sum(r["count"] for r in summarize(entries)) == len(entries)


def test_thermal_inventory(endf8):
    rows = thermal_inventory(endf8.thermal_table(TSL.H_IN_H2O))
    assert [r["part"] for r in rows] == ["inelastic"]
    assert rows[0]["distribution"] == "IncoherentInelasticAE"
