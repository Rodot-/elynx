"""The settings list (configs/schema.yaml) matches the defaults, the run files and the code."""

from __future__ import annotations

import glob

import pytest
import yaml

from elynx import CONFIG_DIR, schema
from elynx.spectra import SPECTRA_DEFAULTS
from elynx.specz import ELASTICC_DEFAULTS, TIDES_DEFAULTS


def test_fields_are_valid():
    groups = set(schema.groups())
    keys = [s["key"] for s in schema.settings()]
    assert len(keys) == len(set(keys)), "a setting is listed twice"
    for s in schema.settings():
        assert s["type"] in schema.TYPES, s
        assert s["group"] in groups, s
        assert s.get("help"), s
        if s["type"] == "choice":
            assert s["default"] in s["choices"], s
        assert schema._type_ok(s, s["default"]), s


def test_matches_default_yaml():
    """Every setting in default.yaml is listed, with the same default."""
    default = yaml.safe_load((CONFIG_DIR / "default.yaml").read_text())
    known = schema.by_key()
    for key, val in schema.flatten(default).items():
        assert key in known, f"{key} is in default.yaml but not in configs/schema.yaml"
        assert known[key]["default"] == val, f"{key}: schema says {known[key]['default']!r}"


@pytest.mark.parametrize("path", sorted(glob.glob(str(CONFIG_DIR / "runs" / "*.yaml"))))
def test_run_files_pass(path):
    """Every shipped run file uses only listed settings, with allowed values."""
    assert schema.check(yaml.safe_load(open(path)) or {}) == []


def test_code_defaults():
    """spectra.* and hosts.specz.* (TiDES, elasticc) defaults are the ones the code uses."""
    known = schema.by_key()
    for k, v in SPECTRA_DEFAULTS.items():
        assert known[f"spectra.{k}"]["default"] == v, k
    for k, v in {**TIDES_DEFAULTS, **ELASTICC_DEFAULTS}.items():
        assert known[f"hosts.specz.{k}"]["default"] == v, k


def test_check_finds_mistakes():
    problems = schema.check({"redshfit": {"max": 1}, "format": "csv", "jobs": "8"})
    assert any("did you mean redshift.max" in p for p in problems)
    assert any(p.startswith("format:") for p in problems)
    assert any(p.startswith("jobs:") for p in problems)


def test_flatten_round_trip_and_diff():
    cfg = {"spectra": {}, "hosts": {"specz": {"model": "tides"}},
           "class_sizes": {"per_class": {"TDE": 5}}}  # fmt: skip
    flat = schema.flatten(cfg)
    assert flat == {
        "spectra": {},
        "hosts.specz.model": "tides",
        "class_sizes.per_class": {"TDE": 5},
    }
    assert schema.unflatten(flat) == cfg
    d = schema.diff(cfg, {**cfg, "seed": 1})
    assert d == [{"key": "seed", "old": "(not set)", "new": 1}]
    assert yaml.safe_load(schema.to_yaml(cfg)) == cfg


def test_markdown_table_lists_everything():
    table = schema.markdown_table()
    for s in schema.settings():
        assert f"`{s['key']}`" in table
