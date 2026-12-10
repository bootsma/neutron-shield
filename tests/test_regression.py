"""Golden-value regression (design §11 step 9): example materials against tests/data/regression.json.

A failure means the numbers changed. If the change is deliberate (physics, numerics or
nuclear data), regenerate with `python tools/update_regression.py` and say why in the
commit. Skipped when the nuclear data for a case is not installed.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = json.loads((ROOT / "tests" / "data" / "regression.json").read_text())
sys.path.insert(0, str(ROOT / "tools"))

from update_regression import compute  # noqa: E402

RTOL = 1e-8  # deterministic computation: only round-off may differ


@pytest.mark.parametrize("case", sorted(GOLDEN))
def test_regression(case, endf8_xml, request):
    if case == "1gev":
        request.getfixturevalue("jendl_he_xml")
    golden = GOLDEN[case]
    values = compute(golden["case"])
    np.testing.assert_allclose(values["_edges"], golden["values"]["_edges"], rtol=1e-14)
    assert set(values) == set(golden["values"])
    for material, quantities in golden["values"].items():
        if material == "_edges":
            continue
        for q, ref in quantities.items():
            np.testing.assert_allclose(values[material][q], ref, rtol=RTOL, atol=1e-14,
                                       err_msg=f"{case}: {material} {q}")
