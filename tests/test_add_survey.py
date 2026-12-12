"""`elynx add-survey`: rebuild objects from HEAD and observe them with a new survey (toy setup)."""

import dataclasses
import json

import numpy as np
import pandas as pd
import pytest
from test_simulation_e2e import ctx, toy_library, toy_survey  # noqa: F401  (shared fixtures)

from elynx.augment import augment_chunk, rebuild_states, verify_class
from elynx.io import annotate_readme, read_chunk, write_chunk
from elynx.simulate import simulate_batch

PROV = {
    "RUN_ID": 1,
    "RUN_DATE": "2026-01-01T00:00:00",
    "APPENDED": False,
    "ELYNXGIT": "abc",
    "DATASET_CREATED": "x",
}


@pytest.fixture
def chunk(ctx, tmp_path):
    recs = simulate_batch(ctx, 12, seed=21, id_offset=500)["records"]
    mdir = tmp_path / "V_TOY"
    write_chunk(recs, mdir, "V_TOY-0001", "both", PROV)
    return mdir, "V_TOY-0001"


def _aug_ctx(ctx, survey, run_id=2):
    return {
        "spec": ctx.spec,
        "cfg": ctx.cfg,
        "cosmo": ctx.cosmo,
        "class": "TOY",
        "new_surveys": [survey],
        "ref": ctx.surveys[0],
        "run_id": run_id,
        "run_date": "2026-02-02T00:00:00",
    }


def test_rebuilt_state_reproduces_truegrid(ctx, chunk):
    ch = read_chunk(*chunk)
    v = verify_class(ctx.spec, ch, {"TOY": ctx.surveys[0]}, ctx.cosmo, ctx.cfg, n=4)
    assert v["checked"] == 4 and v["max_rel_err"] < 1e-6


def test_add_survey_keeps_existing_data(ctx, chunk):
    toy2 = dataclasses.replace(ctx.surveys[0], name="TOY2", meta={})
    before = read_chunk(*chunk)
    augment_chunk(_aug_ctx(ctx, toy2), *chunk)
    after = read_chunk(*chunk)
    h0, h1 = before["head"], after["head"]
    for c in h0.columns:
        if c not in ("NOBS", "PTROBS_MIN", "PTROBS_MAX"):
            pd.testing.assert_series_equal(h0[c], h1[c], check_names=False)
    p1 = after["phot"]
    old = p1[p1["SURVEY"] != "TOY2"].reset_index(drop=True)[before["phot"].columns]
    pd.testing.assert_frame_equal(before["phot"].reset_index(drop=True), old)
    assert (h1["NOBS"] - h0["NOBS"]).equals(h1["NOBS_TOY2"])
    assert h1["NOBS_TOY2"].sum() > 0 and {
        "NDET_TOY2",
        "TRIGGER_TOY2",
        "SIM_TSHIFT_TOY2",
        "SIM_FIELDGROUP_TOY2",
    } <= set(h1)
    assert set(after["grid"]["SURVEY"]) == {"TOY", "TOY2"}
    assert after["provenance"]["ADDED_SURVEYS"] == "TOY2@2" and after["provenance"]["RUN_ID"] == 1
    assert after["provenance"]["APPENDED"] is False
    # same object, same band, same model: TOY2 truth grid equals TOY truth grid (identical
    # passbands)
    g = after["grid"]
    a = g[(g["SURVEY"] == "TOY") & (g["BAND"] == "g")]["SIM_FLUXCAL_TRUE"].iloc[0]
    b = g[(g["SURVEY"] == "TOY2") & (g["BAND"] == "g")]["SIM_FLUXCAL_TRUE"].iloc[0]
    assert np.array_equal(a, b)


def test_add_survey_is_idempotent(ctx, chunk):
    toy2 = dataclasses.replace(ctx.surveys[0], name="TOY2", meta={})
    augment_chunk(_aug_ctx(ctx, toy2), *chunk)
    first = read_chunk(*chunk)
    augment_chunk(_aug_ctx(ctx, toy2), *chunk)  # e.g. a resumed run
    second = read_chunk(*chunk)
    pd.testing.assert_frame_equal(first["phot"], second["phot"])
    pd.testing.assert_frame_equal(first["head"], second["head"])


def test_read_chunk_fits_only(ctx, tmp_path):
    recs = simulate_batch(ctx, 6, seed=4, id_offset=1)["records"]
    write_chunk(recs, tmp_path / "F", "F-0001", "fits", PROV)
    ch = read_chunk(tmp_path / "F", "F-0001")
    assert ch["format"] == "fits" and len(ch["head"]) == len(recs)
    assert len(ch["phot"]) == ch["head"]["NOBS"].sum() and ch["provenance"]["RUN_ID"] == 1
    states, params = rebuild_states(ctx.spec, ch["head"], ctx.cosmo)
    assert len(states) == len(recs) and "selected_template" in params[0]


def test_param_name_collision():
    """A class parameter named like a reserved HEAD column (POSSIS 'T0') goes to SIM_PAR_<name>;
    for older datasets (parameter stored in SIM_T0) t0 is recovered from SIM_PEAKMJD."""
    from types import SimpleNamespace

    from elynx.augment import explosion_time
    from elynx.simulate import param_column

    assert param_column("T0", {"SIM_T0": 1.0}) == "SIM_PAR_T0"
    assert param_column("MEJ", {"SIM_T0": 1.0}) == "SIM_MEJ"
    spec = SimpleNamespace(
        param_names=["selected_template", "T0"], meta={"peak_phase_b": np.array([1.0, 2.0])}
    )
    head = pd.DataFrame(
        {
            "SIM_T0": [9000.0, 3000.0],
            "SIM_PEAKMJD": [60002.2, 61004.0],
            "SIM_REDSHIFT_CMB": [0.1, 1.0],
        }
    )
    t0 = explosion_time(spec, head, {"selected_template": np.array([1, 1])})
    assert np.allclose(t0, [60002.2 - 2.2, 61004.0 - 4.0])
    head2 = head.assign(SIM_PAR_T0=[9000.0, 3000.0], SIM_T0=[60000.0, 61000.0])
    assert np.allclose(explosion_time(spec, head2, {}), [60000.0, 61000.0])


def test_annotate_readme_resume_replaces_entry(tmp_path):
    e = {
        "label": "DECAM",
        "surveys": ["decam"],
        "date": "d",
        "run_id": 2,
        "git": "aaa",
        "n_objects": 1,
        "n_obs": 5,
    }
    path = tmp_path / "X.README"

    def state():
        text = path.read_text()
        body = json.loads(text[text.index("{") :])
        lines = [ln for ln in text.splitlines() if ln.startswith("# ADDED")]
        return lines, [(a["run_id"], a["git"]) for a in body["added_surveys"]]

    annotate_readme(tmp_path, "X", e)
    annotate_readme(tmp_path, "X", {**e, "git": "bbb"}, data_changed=False)  # nothing rewritten
    lines, entries = state()
    assert len(lines) == 1 and "git aaa" in lines[0] and entries == [(2, "aaa")]
    annotate_readme(tmp_path, "X", {**e, "git": "bbb"})  # chunks rewritten by the resume
    # a different run is kept separately
    annotate_readme(tmp_path, "X", {**e, "run_id": 3, "git": "ccc"})
    lines, entries = state()
    assert len(lines) == 2 and entries == [(2, "bbb"), (3, "ccc")]


@pytest.mark.parametrize("has_exptime", [True, False])
def test_add_survey_follows_the_chunk_exptime(ctx, tmp_path, has_exptime):
    """Chunks made before EXPTIME existed must not get the column (or a column of NaN) from
    add-survey."""
    recs = simulate_batch(ctx, 12, seed=21, id_offset=500)["records"]
    mdir = tmp_path / "V_TOY"
    write_chunk(
        recs, mdir, "V_TOY-0001", "both", PROV, phot_extra=("EXPTIME",) if has_exptime else ()
    )
    toy2 = dataclasses.replace(ctx.surveys[0], name="TOY2", meta={})
    augment_chunk(_aug_ctx(ctx, toy2), mdir, "V_TOY-0001")
    phot = read_chunk(mdir, "V_TOY-0001")["phot"]
    assert (phot["SURVEY"] == "TOY2").any()
    if has_exptime:
        assert (phot["EXPTIME"] > 0).all()
    else:
        assert "EXPTIME" not in phot


def test_runs_with_some_classes_stay_open_until_every_class_is_done():
    """add-survey --class A, then --class B: the surveys count as added only after both."""
    from elynx.augment import _record_classes

    run = {"run_id": 3}
    assert _record_classes(run, ["A"], ["A", "B", "C"], {"A": 1}) == ["B", "C"]
    assert _record_classes(run, ["C", "A"], ["A", "B", "C"], {"C": 3}) == ["B"]
    assert _record_classes(run, ["B"], ["A", "B", "C"], {"B": 2}) == []
    assert run["classes_done"] == ["A", "B", "C"]
    assert run["summary"] == {"A": 1, "B": 2, "C": 3}
