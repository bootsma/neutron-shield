import os
from pathlib import Path

import pytest

# Default: a nuclear_data folder next to the repository (same as examples/data_sources.yaml)
DATA_DIR = Path(os.environ.get("NUCLEAR_DATA_DIR") or Path(__file__).resolve().parents[2] / "nuclear_data")
DEFAULT_XML = DATA_DIR / "endfb-viii.0-hdf5" / "cross_sections.xml"


@pytest.fixture(scope="session")
def endf8_xml() -> Path:
    """ENDF/B-VIII.0 OpenMC library; tests using it are skipped when it is not installed."""
    path = Path(os.environ.get("OPENMC_CROSS_SECTIONS", DEFAULT_XML))
    if not path.is_file():
        pytest.skip(f"nuclear data not installed ({path}); run scripts/download_nuclear_data.sh")
    return path


@pytest.fixture(scope="session")
def endf8(endf8_xml):
    from xsgen.providers.openmc_hdf5 import OpenMCHDF5Provider

    return OpenMCHDF5Provider("endf8", (1e-5, 2e7), cross_sections_xml=str(endf8_xml))


JENDL_HE_XML = DATA_DIR / "jendl-he2007-hdf5" / "cross_sections.xml"


@pytest.fixture(scope="session")
def jendl_he_xml() -> Path:
    """JENDL/HE-2007 processed by scripts/process_jendl_he.py; skipped when not built."""
    if not JENDL_HE_XML.is_file():
        pytest.skip(f"JENDL/HE-2007 HDF5 not built ({JENDL_HE_XML}); run scripts/process_jendl_he.py")
    return JENDL_HE_XML


@pytest.fixture(scope="session")
def jendl_he(jendl_he_xml):
    from xsgen.providers.openmc_hdf5 import OpenMCHDF5Provider

    return OpenMCHDF5Provider("jendl_he", (2e7, 1e9), cross_sections_xml=str(jendl_he_xml))
