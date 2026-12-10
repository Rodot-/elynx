"""Made-up surveys in elynx_data: cards stored in datasets, many surveys, survey groups, survey
splits and cross-survey loaders."""

from importlib import resources

import numpy as np
import pandas as pd
import pytest
import yaml
from conftest import write_dataset

from elynx_data import Balance, Catalog, Prepare, Split, export, split_surveys
from elynx_data.balance import _mask_names, survey_group_names, survey_sets

QUIET = {"log": lambda *a: None}
MADE_UP = [f"MUA{k:03d}" for k in range(1, 7)]
MODELS = {"SNIa-SALT3": (2222, 120, None), "SNII-NMF": (2224, 120, 147)}


def _card(ddir, label, depth=21.0):
    """A made-up survey card: a copy of the built-in ZTF card with a new label and depth."""
    root = resources.files("elynx_data.cards")
    info = yaml.safe_load(root.joinpath("ZTF.yaml").read_text())
    info.update(survey=label, made_up=True, telescope="made-up survey")
    info["curves"]["file"] = f"{label}.curves.csv"
    for b in info["bands"].values():
        b["depth_5sigma_mag"] = {"p10": depth, "p50": depth, "p90": depth}
    out = ddir / "A_CARDS"
    out.mkdir(exist_ok=True)
    (out / f"{label}.yaml").write_text(yaml.safe_dump(info, sort_keys=False))
    (out / f"{label}.curves.csv").write_text(root.joinpath("ZTF.curves.csv").read_text())


def write_madeup_dataset(root, name="MU_DS", seed=3):
    """A dataset with LSST and ZTF, plus six made-up surveys (ZTF-like r band every 4 days), each
    seeing about 60% of the objects."""
    ddir = write_dataset(root, name, new_style=True, seed=seed, models=MODELS)
    rng = np.random.default_rng(seed)
    for f in sorted(ddir.glob("*/parquet/*_PHOT.parquet")):
        ph = pd.read_parquet(f)
        add = []
        for _snid, g in ph.groupby("SNID"):
            t0 = g["MJD"].min()
            for k, label in enumerate(MADE_UP):
                if rng.uniform() > 0.6:
                    continue
                t = t0 + np.arange(0, 300, 4.0) + rng.uniform(0, 4)
                true = np.interp(t, g["MJD"], g["SIM_FLUXCAL_TRUE"])
                err = np.full(len(t), 30.0 + 10 * k)
                row = g.iloc[:1].drop(columns=["MJD", "SIM_FLUXCAL_TRUE"]).to_dict("records")[0]
                add.append(
                    pd.DataFrame(
                        {
                            **row,
                            "MJD": t,
                            "MJD_NATIVE": t,
                            "SURVEY": label,
                            "BAND": "r",
                            "SIM_FLUXCAL_TRUE": true,
                            "FLUXCAL": true + rng.normal(0, err),
                            "FLUXCALERR": err,
                            "PHOTFLAG": np.int32(0),
                        }
                    )
                )
        pd.concat([ph, *add], ignore_index=True).sort_values(["SNID", "MJD"]).to_parquet(
            f, index=False
        )
    for k, label in enumerate(MADE_UP):
        _card(ddir, label, depth=20.0 + 0.2 * k)
    return ddir


@pytest.fixture(scope="module")
def mu_export(tmp_path_factory):
    root = tmp_path_factory.mktemp("mu")
    ddir = write_madeup_dataset(root)
    cat = Catalog.open([ddir])
    prep = Prepare(
        points=["flux", "flux_err", "band"],
        targets=["class"],
        band_features=["curve_summary", "depth"],
    )
    export(cat, Split.make(cat, "random", seed=0), prep, root / "ex", **QUIET)
    return root / "ex"


# ----------------------------------------------------------------------------- cards
def test_catalog_finds_dataset_cards(tmp_path):
    ddir = write_madeup_dataset(tmp_path)
    cards = Catalog.open([ddir]).cards()
    assert sorted(cards) == MADE_UP
    assert all(v.endswith(".yaml") for v in cards.values())


def test_clashing_cards_are_refused(tmp_path):
    a = write_madeup_dataset(tmp_path, "A_DS", seed=3)
    b = write_dataset(tmp_path, "B_DS", new_style=True, seed=4, snid_start=10000, models=MODELS)
    _card(b, "MUA001", depth=25.0)  # same label, different card
    with pytest.raises(ValueError, match="different cards"):
        Catalog.open([a, b]).cards()
    _card(b, "MUA001", depth=20.0)  # the same card again is fine
    assert Catalog.open([a, b]).cards()["MUA001"].startswith(str(a))


def test_export_copies_the_cards(mu_export):
    import json

    m = json.loads((mu_export / "manifest.json").read_text())
    assert sorted(m["card_files"]) == MADE_UP
    for label in MADE_UP:
        assert (mu_export / "cards" / f"{label}.yaml").exists()
        assert (mu_export / "cards" / f"{label}.curves.csv").exists()
        assert m["cards"][label]["source"] == "dataset"
    assert m["cards"]["LSST"]["source"] == "built-in"


def test_loader_reads_the_export_cards(mu_export):
    from elynx_data import make_loader

    ds = make_loader(mu_export, "train", batch_size=16).dataset
    cards = ds.batch_info["cards"]
    assert all(cards[s].info.get("made_up") for s in MADE_UP)
    assert not cards["LSST"].info.get("made_up")
    piv = {r["survey"]: r["pivot_A"] for r in ds.batch_info["bands"] if r["band"] == "r"}
    assert piv["MUA001"] == pytest.approx(piv["ZTF"])  # a ZTF-like r band


# ----------------------------------------------------------------------------- many surveys
class _Store:
    """The parts of a PointStore that survey_sets uses: 70 surveys of one band each."""

    def __init__(self, n_obj=5, n_s=70, seed=0):
        self.surveys = [f"S{k:02d}" for k in range(n_s)]
        self.survey_of_band = np.arange(n_s)
        self._has = np.random.default_rng(seed).uniform(size=(n_obj, n_s)) < 0.3

    def __len__(self):
        return len(self._has)

    def points_in_bands(self, kb):
        return (self._has & kb[None, :]).sum(1)


def test_survey_sets_beyond_63_surveys():
    st = _Store()
    m = survey_sets(st)
    assert m.shape == (5, 70) and m.dtype == bool
    assert np.array_equal(m, st._has)
    names = _mask_names(m, st.surveys)
    assert names[0] == "+".join(s for s, h in zip(st.surveys, st._has[0], strict=True) if h)
    assert _mask_names(np.zeros((1, 3), bool), ["a", "b", "c"]) == ["none"]
    # groups: each group name once, in order
    assert _mask_names(np.array([[True, True, False]]), ["real", "made_up", "real"]) == [
        "real+made_up"
    ]


def test_balance_by_survey_groups(mu_export):
    from elynx_data.store import PointStore

    st = PointStore(mu_export, "train")
    assert survey_group_names(st, "made_up") == [
        "made_up" if s in MADE_UP else "real" for s in st.surveys
    ]
    assert survey_group_names(st, {"LSST": "rubin"})[st.surveys.index("LSST")] == "rubin"
    keys = Balance(by=["survey"], survey_groups="made_up").group_keys(st)["survey"]
    assert set(keys) <= {"real", "real+made_up", "made_up", "none"}
    assert "real+made_up" in set(keys)
    deep = Balance(
        by=["survey"],
        survey_groups=lambda s, c: (
            "deep" if c and c.band_value("r", "depth_5sigma_mag") > 20.5 else "shallow"
        ),
    ).group_keys(st)["survey"]
    assert set(deep) <= {"deep", "shallow", "deep+shallow", "shallow+deep", "none"}
    with pytest.raises(ValueError):
        survey_group_names(st, 3)


# ----------------------------------------------------------------------------- survey splits
def test_split_surveys(mu_export):
    made_up = lambda s, c: bool(getattr(c, "info", {}).get("made_up"))  # noqa: E731
    p = split_surveys(mu_export, (0.5, 0.25, 0.25), seed=1, where=made_up)
    assert sorted(p["train"] + p["val"] + p["test"]) == MADE_UP
    assert sorted(p["other"]) == ["LSST", "ZTF"]
    assert len(p["train"]) == 3 and len(p["val"]) >= 1 and len(p["test"]) >= 1
    assert p == split_surveys(mu_export, (0.5, 0.25, 0.25), seed=1, where=made_up)
    assert p != split_surveys(mu_export, (0.5, 0.25, 0.25), seed=2, where=made_up)
    allp = split_surveys(mu_export, (0.6, 0.2, 0.2))
    assert len(allp["train"] + allp["val"] + allp["test"]) == 8 and allp["other"] == []
    with pytest.raises(ValueError):
        split_surveys(mu_export, (0.4, 0.3, 0.3), where=lambda s, c: s == "LSST")


def test_cross_survey_loaders(mu_export):
    from elynx_data import cross_survey

    out = cross_survey(mu_export, ["LSST", "MUA001"], ["MUA002", "MUA003"], batch_size=32)
    for name, allowed in (
        ("train", {"LSST", "MUA001"}),
        ("test_seen", {"LSST", "MUA001"}),
        ("test_unseen", {"MUA002", "MUA003"}),
    ):
        ds = out[name].dataset
        have = ds.survey_sets()
        used = {s for k, s in enumerate(ds.surveys) if have[:, k].any()}
        assert used and used <= allowed, (name, used)
    with pytest.raises(ValueError, match="both"):
        cross_survey(mu_export, ["LSST"], ["LSST"])


def test_recipe_cross_survey(mu_export):
    from elynx_data import recipes

    out = recipes.cross_survey(mu_export, seed=0, batch_size=32, max_points=None, bucket=False)
    parts = out["surveys"]
    assert sorted(parts["other"]) == ["LSST", "ZTF"]
    ds = out["test_real"].dataset
    used = {s for k, s in enumerate(ds.surveys) if ds.survey_sets()[:, k].any()}
    assert used <= {"LSST", "ZTF"}
    b = next(iter(out["train"]))
    assert b["class"].ndim == 1 and len(b["class"]) == len(b["flux"])


# ----------------------------------------------------------------------------- card coverage
def test_card_coverage_finds_features_outside_training(mu_export):
    from elynx_data.checks import card_coverage

    # made-up depths are 20.0, 20.2, ..., 21.0; train on the first four, test on the last two
    df = card_coverage(mu_export, MADE_UP[:4], MADE_UP[4:])
    depth = df[df["feature"] == "depth_5sigma_mag"].set_index("survey")
    assert depth.loc["MUA005", "n_outside"] == 1 and depth.loc["MUA006", "n_outside"] == 1
    assert depth.loc["MUA006", "distance"] == pytest.approx((21.0 - 20.6) / 0.6, rel=1e-3)
    # the curves are copies of the ZTF r band: nothing outside
    others = df[df["feature"] != "depth_5sigma_mag"]
    assert len(others) and (others["n_outside"] == 0).all()
    assert df.iloc[0]["feature"] == "depth_5sigma_mag"  # worst rows first
    with pytest.raises(ValueError, match="not in the export"):
        card_coverage(mu_export, ["MUA001"], ["NOPE"])


def test_cross_survey_warns_about_unseen_card_values(mu_export):
    import warnings

    from elynx_data import cross_survey
    from elynx_data.checks import card_coverage_warning

    with pytest.warns(UserWarning, match=r"depth_5sigma_mag \(MUA005, MUA006\)"):
        cross_survey(mu_export, MADE_UP[:4], MADE_UP[4:], batch_size=32)
    # validation surveys are checked too
    with pytest.warns(UserWarning, match=r"depth_5sigma_mag \(MUA006\)"):
        train = ["MUA001", "MUA003", "MUA004"]  # depths 20.0, 20.4, 20.6
        cross_survey(mu_export, train, ["MUA002"], val_surveys=["MUA006"], batch_size=32)
    # inside the training range: no warning
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cross_survey(mu_export, ["MUA001", "MUA006"], ["MUA002", "MUA003"], batch_size=32)
    assert card_coverage_warning(mu_export, ["MUA001", "MUA006"], MADE_UP[1:5]) is None


def test_card_coverage_needs_band_features(tmp_path):
    import json

    from elynx_data.checks import card_coverage, card_coverage_warning

    (tmp_path / "manifest.json").write_text(json.dumps({"bands": [], "band_features": None}))
    with pytest.raises(ValueError, match="no band features"):
        card_coverage(tmp_path, ["LSST"], ["ZTF"])
    assert card_coverage_warning(tmp_path, ["LSST"], ["ZTF"]) is None
