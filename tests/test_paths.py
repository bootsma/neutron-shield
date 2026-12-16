"""Configurable data locations."""

from pathlib import Path

import pytest

from xsgen.paths import PathConfigError, expand_path
from xsgen.providers import ProviderError, load_data_sources


def test_expand_variables_defaults_and_relative(monkeypatch, tmp_path):
    monkeypatch.setenv("XSGEN_TEST_DIR", "/mnt/share/data")
    assert expand_path("${XSGEN_TEST_DIR}/lib.xml") == Path("/mnt/share/data/lib.xml")
    assert expand_path("$XSGEN_TEST_DIR/lib.xml") == Path("/mnt/share/data/lib.xml")
    monkeypatch.delenv("XSGEN_TEST_DIR")
    assert expand_path("${XSGEN_TEST_DIR:-~/nd}/x") == Path.home() / "nd" / "x"
    assert expand_path("../nd/x", base_dir=tmp_path / "cfg") == (tmp_path / "nd" / "x").resolve()
    with pytest.raises(PathConfigError, match="XSGEN_TEST_DIR is not set"):
        expand_path("${XSGEN_TEST_DIR}/x")


def test_data_sources_resolve_relative_to_file(tmp_path, monkeypatch):
    lib = tmp_path / "share" / "lib"
    lib.mkdir(parents=True)
    (lib / "cross_sections.xml").write_text("<?xml version='1.0'?><cross_sections/>")
    cfg = tmp_path / "cfg"
    cfg.mkdir()
    (cfg / "ds.yaml").write_text(
        "providers:\n  - {name: a, type: openmc_hdf5, energy_range: [1.0e-5, 2.0e7],\n"
        "     params: {cross_sections_xml: ../share/lib/cross_sections.xml}}\n")
    ds = load_data_sources(cfg / "ds.yaml")
    assert ds.resolved_params(ds.providers[0])["cross_sections_xml"] == str(lib / "cross_sections.xml")
    assert ds.build().providers[0].xml == lib / "cross_sections.xml"
    (cfg / "bad.yaml").write_text(
        "providers:\n  - {name: a, type: openmc_hdf5, energy_range: [1.0e-5, 2.0e7],\n"
        "     params: {cross_sections_xml: '${XSGEN_UNSET_VAR}/x.xml'}}\n")
    monkeypatch.delenv("XSGEN_UNSET_VAR", raising=False)
    with pytest.raises(ProviderError, match="XSGEN_UNSET_VAR is not set"):
        load_data_sources(cfg / "bad.yaml").build()
