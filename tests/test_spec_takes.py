"""A scaffold that names its takes (instrument.json "takes") must not read another instrument's (pianonn/spec_model.check_takes, 2026-12-13)."""
import json
import sys
import types

import pytest

from pianonn import spec_model as sm


@pytest.fixture
def scaffold(tmp_path, monkeypatch):
    """A scaffold folder naming data/pianoteq/bluethner_dry; the module's settings and the scripts' modules put back afterwards."""
    (tmp_path / "instrument.json").write_text(json.dumps({"last_damper": 88, "takes": "data/pianoteq/bluethner_dry", "between": "cubic"}))
    keep = (sm.SCAFFOLD, sm.LAST_DAMPER, sm.BETWEEN, sm.OWN_START)
    for m, _ in sm.TAKES_HELD:                                  # the scripts' modules as tests see them: none imported, unless set below
        monkeypatch.delitem(sys.modules, m, raising=False)
    yield str(tmp_path)
    sm.SCAFFOLD, sm.LAST_DAMPER, sm.BETWEEN, sm.OWN_START = keep
    sm._KEYS.clear()


def test_another_instruments_takes_raise(scaffold, monkeypatch):
    keep = (sm.SCAFFOLD, sm.LAST_DAMPER, sm.BETWEEN)
    monkeypatch.delenv("PIANONN_TAKES", raising=False)          # unset: the scripts would read the Steinway's
    with pytest.raises(ValueError, match="bluethner_dry"):
        sm.set_scaffold(scaffold)
    monkeypatch.setenv("PIANONN_TAKES", "data/pianoteq/steinway_d_dry")
    with pytest.raises(ValueError, match="PIANONN_TAKES is data/pianoteq/steinway_d_dry"):
        sm.set_scaffold(scaffold)
    assert (sm.SCAFFOLD, sm.LAST_DAMPER, sm.BETWEEN) == keep    # nothing set when it raises


def test_a_module_imported_with_other_takes_raises(scaffold, monkeypatch):
    """The variable right but a script's module imported before it was set (it read the Steinway's at its import)."""
    monkeypatch.setenv("PIANONN_TAKES", "data/pianoteq/bluethner_dry")
    monkeypatch.setitem(sys.modules, "grown_step2", types.SimpleNamespace(ROOT="data/pianoteq/steinway_d_dry"))
    with pytest.raises(ValueError, match="grown_step2.ROOT"):
        sm.set_scaffold(scaffold)


def test_the_named_takes_pass(scaffold, monkeypatch):
    monkeypatch.setenv("PIANONN_TAKES", "data/pianoteq/./bluethner_dry/")              # the same folder, written otherwise
    monkeypatch.setitem(sys.modules, "grown_step2", types.SimpleNamespace(ROOT="data/pianoteq/bluethner_dry"))
    sm.set_scaffold(scaffold)
    assert (sm.SCAFFOLD, sm.LAST_DAMPER, sm.BETWEEN) == (scaffold, 88, "cubic")


def test_without_the_key_as_before(tmp_path, scaffold, monkeypatch):
    """A scaffold whose instrument.json names no takes, and one without the file (the Steinway's), whatever is in force."""
    monkeypatch.setenv("PIANONN_TAKES", "data/pianoteq/bluethner_dry")
    d = tmp_path / "other"
    d.mkdir()
    (d / "instrument.json").write_text(json.dumps({"last_damper": 91}))
    sm.set_scaffold(str(d))
    e = tmp_path / "steinway"
    e.mkdir()
    sm.set_scaffold(str(e))
    assert (sm.LAST_DAMPER, sm.BETWEEN, sm.OWN_START) == (sm.LAST_STEINWAY, "line", False)
