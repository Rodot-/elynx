from elynx.config import (
    available_classes,
    available_surveys,
    deep_merge,
    load_class_config,
    load_config,
)


def test_defaults_load():
    cfg = load_config()
    assert cfg["redshift"]["max"] == 4.0
    assert cfg["truth"]["grid_step_days"] == 0.5
    assert cfg["surveys"][0] == "rubin"


def test_dotted_overrides():
    cfg = load_config(
        overrides={"redshift.max": 0.5, "n_per_class": 7, "window.pre_detection_days": 30}
    )
    assert cfg["redshift"]["max"] == 0.5
    assert cfg["redshift"]["min"] == 0.0  # untouched sibling
    assert cfg["n_per_class"] == 7
    assert cfg["window"]["pre_detection_days"] == 30


def test_none_override_ignored():
    assert (
        load_config(overrides={"n_per_class": None})["n_per_class"] == load_config()["n_per_class"]
    )


def test_deep_merge_does_not_mutate():
    a = {"x": {"y": 1, "z": 2}}
    b = deep_merge(a, {"x": {"y": 5}})
    assert b == {"x": {"y": 5, "z": 2}} and a["x"]["y"] == 1


def test_class_and_survey_configs_complete():
    from elynx.models.factory import _BUILDERS

    assert {"rubin", "ztf", "ps1", "roman", "euclid", "jwst"} <= set(available_surveys())
    gentypes = set()
    for c in available_classes():
        cc = load_class_config(c)
        assert {"gentype", "classid", "model", "window_rest", "rate"} <= set(cc), c
        assert cc["model"]["kind"] in _BUILDERS
        assert cc["gentype"] not in gentypes, c
        gentypes.add(cc["gentype"])
        assert cc["window_rest"][0] < cc["window_rest"][1]


def test_trigger_survey_selection():
    import pytest

    from elynx.pipeline import trigger_surveys

    class S:
        def __init__(self, name):
            self.name = name
            self.kind = "survey"

    ss = [S("LSST"), S("ZTF"), S("ROMAN")]
    assert [s.name for s in trigger_surveys({"trigger": {"surveys": ["LSST"]}}, ss)] == ["LSST"]
    assert len(trigger_surveys({"trigger": {"surveys": "any"}}, ss)) == 3
    with pytest.raises(ValueError):
        trigger_surveys({"trigger": {"surveys": ["PS1"]}}, ss)
