"""The specification documents are reused only when they match the run."""

from __future__ import annotations

import os

from harness import spec_source

CONFIG = {"core_languages": {"backend_language": "Python"}, "planning": {}}


def _fp(product="a product", cfg=None, agile=True):
    return spec_source.fingerprint(product, cfg or CONFIG, agile=agile)


def test_nothing_recorded_is_not_reusable(tmp_path):
    assert "nothing records" in spec_source.stale_reason(str(tmp_path), _fp())


def test_a_stage_that_did_not_finish_is_not_reusable(tmp_path):
    spec_source.write(str(tmp_path), _fp(), complete=False)
    assert "stopped before the architecture" in spec_source.stale_reason(str(tmp_path), _fp())


def test_a_finished_stage_for_the_same_inputs_is_reusable(tmp_path):
    spec_source.write(str(tmp_path), _fp(), complete=True)
    assert spec_source.stale_reason(str(tmp_path), _fp()) == ""
    assert os.path.exists(tmp_path / "docs" / ".spec_source.json")


def test_each_input_that_shapes_the_documents_invalidates_them(tmp_path):
    spec_source.write(str(tmp_path), _fp(), complete=True)
    changed = {
        "product specification": _fp(product="an edited product"),
        "agile": _fp(agile=False),
        "embed": _fp(cfg={**CONFIG, "planning": {"embed_constraint_nfrs": True}}),
        "architecture": _fp(cfg={**CONFIG, "architecture": {"enabled": False}}),
    }
    for name, fp in changed.items():
        assert spec_source.stale_reason(str(tmp_path), fp), name


def test_a_damaged_record_is_not_reusable(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / ".spec_source.json").write_text("{not json")
    assert "nothing records" in spec_source.stale_reason(str(tmp_path), _fp())
