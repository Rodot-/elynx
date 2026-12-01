"""--resume: skipped classes must consume the same seeds and SNID ranges as an uninterrupted run."""

from types import SimpleNamespace

import elynx.pipeline as pl
from elynx.config import load_config


def _patch(monkeypatch, calls):
    monkeypatch.setattr(pl, "build_surveys", lambda cfg: [SimpleNamespace(name="LSST", meta={})])
    monkeypatch.setattr(pl, "trigger_surveys", lambda cfg, s: s)
    monkeypatch.setattr(pl, "MWDust", lambda cfg: None)
    monkeypatch.setattr(pl, "build_model", lambda ccfg: SimpleNamespace(meta={}))
    monkeypatch.setattr(pl, "estimate_zmax", lambda *a, **k: 1.0)
    monkeypatch.setattr(pl, "SimContext", lambda *a, **k: None)
    monkeypatch.setattr(pl, "write_top_level", lambda *a, **k: None)

    def fake_run_class(ctx, n_target, seed, id_start, **kw):
        calls.append((seed, id_start))
        return {"n_sim": n_target, "n_accepted": n_target}

    monkeypatch.setattr(pl, "run_class", fake_run_class)


def _cfg(tmp_path, resume):
    return load_config(None, {"classes": ["CART", "ILOT", "PISN"], "genversion": "RESUME_TEST",
                              "output_root": str(tmp_path), "n_per_class": 1, "format": "parquet",
                              "hosts.enabled": False, "resume": resume or None})


def test_resume_matches_uninterrupted(monkeypatch, tmp_path):
    full = []
    _patch(monkeypatch, full)
    pl.generate(_cfg(tmp_path / "a", False), log=lambda *a: None)

    # Interrupted run: CART complete (README present), ILOT partially written (no README).
    root = tmp_path / "b" / "RESUME_TEST"
    (root / "RESUME_TEST_CART").mkdir(parents=True)
    (root / "RESUME_TEST_CART" / "RESUME_TEST_CART.README").write_text("done")
    (root / "RESUME_TEST_ILOT").mkdir()
    (root / "RESUME_TEST_ILOT" / "stale.parquet").write_text("x")

    resumed = []
    _patch(monkeypatch, resumed)
    pl.generate(_cfg(tmp_path / "b", True), log=lambda *a: None)

    assert resumed == full[1:]
    assert not (root / "RESUME_TEST_ILOT" / "stale.parquet").exists()
    assert (root / "RESUME_TEST_CART" / "RESUME_TEST_CART.README").read_text() == "done"
