import os
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["KAGE_DATA_DIR"] = tempfile.mkdtemp(prefix="kage_test_")

DATA = Path(__file__).parent / "data"

from app.common.models import ObservedValue, Provenance  # noqa: E402


def fact(value, conf=0.9, t=0.0, prov=Provenance.INFERRED, unit=""):
    return ObservedValue(value, conf, t, prov, "test", unit)


def facts(t=0.0, **kw):
    """Fact dict with sensible 'nothing observed' defaults overridden by kwargs."""
    base = {"observations_stale": fact(False, 1.0, t, Provenance.MEASURED)}
    for k, v in kw.items():
        base[k] = v if isinstance(v, ObservedValue) else fact(v, t=t)
    return base


@pytest.fixture
def tmp_data(tmp_path, monkeypatch):
    monkeypatch.setenv("KAGE_DATA_DIR", str(tmp_path))
    return tmp_path


@pytest.fixture(scope="session")
def qapp():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])
