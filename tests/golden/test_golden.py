"""The references still produce the output recorded in ``references.json``, bit for bit."""

import json

import numpy as np
import pytest
from golden_cases import CASES, REFERENCES, summarise, this_platform

GOLDEN = json.loads(REFERENCES.read_text())
SAME_PLATFORM = GOLDEN["platform"] == this_platform()


def test_every_case_is_recorded():
    assert set(GOLDEN["cases"]) == set(CASES)


@pytest.mark.parametrize("name", CASES)
def test_reference_output_is_unchanged(name):
    recorded = GOLDEN["cases"][name]
    outputs = CASES[name]()
    assert set(outputs) == set(recorded)
    for key, array in outputs.items():
        got, want = summarise(array), recorded[key]
        assert want["peak"] > 0.0, f"{key} is silent: it pins nothing"
        if SAME_PLATFORM:
            assert got["sha256"] == want["sha256"], f"{name}: {key} changed ({got} != {want})"
        else:
            # Another math library: round-off of the working precision, over a short run.
            rtol = 1e-10 if array.dtype == np.float64 and "fp32" not in name else 1e-4
            for measure in ("rms", "peak"):
                np.testing.assert_allclose(got[measure], want[measure], rtol=rtol, err_msg=key)
