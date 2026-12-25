import os
import sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

REFERENCE = Path(os.environ.get(
    "DENSITYFORGE_REFERENCE",
    "/tmp/ddec6_chargemol_3.5_oracle/chargemol_09_26_2017/atomic_densities"))


@pytest.fixture(scope="session")
def reference_dir():
    if not REFERENCE.is_dir():
        pytest.skip(f"reference densities not found: {REFERENCE}")
    return REFERENCE
