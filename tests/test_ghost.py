"""Tests for hosts matched to GHOST (issue #67)."""

import json

import numpy as np
import pytest

import elynx  # noqa: F401  (import before sncosmo)
from elynx import ghost


def test_class_groups():
    assert ghost.class_group("SN Ia") == "snia"
    assert ghost.class_group("SN IIP") == "snii"
    assert ghost.class_group("SN Ib/c") == "snibc"
    assert ghost.class_group("Ia?") is None  # uncertain classes are left out
    assert ghost.class_group("SLSN") is None


def test_grid_is_flat_when_hosts_follow_the_field():
    rng = np.random.default_rng(1)
    mr, gr = rng.normal(-19, 1.5, 200_000), rng.normal(0.5, 0.2, 200_000)
    grid = ghost.build_grid(mr[:100_000], gr[:100_000], mr[100_000:], gr[100_000:])
    w = ghost.grid_weight(grid, mr[100_000:], gr[100_000:])
    assert np.mean(w) == pytest.approx(1.0, abs=0.02)
    core = (np.abs(mr[100_000:] + 19) < 1.5) & (np.abs(gr[100_000:] - 0.5) < 0.2)
    assert np.percentile(w[core], [5, 95]) == pytest.approx([1.0, 1.0], abs=0.15)


def test_grid_favours_where_hosts_are():
    rng = np.random.default_rng(2)
    field_mr, field_gr = rng.uniform(-23, -14, 100_000), rng.uniform(-0.1, 1.0, 100_000)
    host_mr, host_gr = rng.normal(-21, 0.5, 5000), rng.normal(0.7, 0.05, 5000)
    grid = ghost.build_grid(host_mr, host_gr, field_mr, field_gr)
    w = ghost.grid_weight(grid, np.array([-21.0, -15.0]), np.array([0.7, 0.2]))
    assert w[0] > 20 * max(w[1], 1e-9)


def test_field_weights_count():
    # the same field galaxies, but the bright half weighted 10x: the grid follows the weights
    rng = np.random.default_rng(3)
    mr, gr = rng.uniform(-23, -15, 50_000), rng.uniform(0.0, 1.0, 50_000)
    fw = np.where(mr < -19, 10.0, 1.0)
    host = rng.choice(50_000, 20_000, p=fw / fw.sum())
    grid = ghost.build_grid(mr[host], gr[host], mr, gr, fw, sigma=0.5)
    w = ghost.grid_weight(grid, np.array([-21.0, -17.0]), np.array([0.5, 0.5]))
    assert w[0] / w[1] == pytest.approx(1.0, abs=0.25)


def test_grid_weight_missing_and_edges():
    grid = np.arange((len(ghost.MR_EDGES) - 1) * (len(ghost.GR_EDGES) - 1), dtype=float).reshape(
        len(ghost.MR_EDGES) - 1, len(ghost.GR_EDGES) - 1
    )
    w = ghost.grid_weight(grid, np.array([np.nan, -40.0, 5.0]), np.array([0.5, -9.0, 9.0]))
    assert w[0] == 0.0
    assert w[1] == grid[0, 0]
    # fainter than the grid: the faintest row, scaled by the galaxy's light
    last = 0.5 * (ghost.MR_EDGES[-2] + ghost.MR_EDGES[-1])
    assert w[2] == pytest.approx(grid[-1, -1] * 10 ** (-0.4 * (5.0 - last)))


def test_faint_rows_follow_light():
    rng = np.random.default_rng(4)
    mr, gr = rng.uniform(-23, -13, 50_000), rng.uniform(0.0, 1.0, 50_000)
    host = rng.choice(50_000, 20_000)
    grid = ghost.build_grid(mr[host], gr[host], mr, gr, sigma=0.5, faint_mr=-16.0)
    w = ghost.grid_weight(grid, np.array([-15.75, -13.75]), np.array([0.5, 0.5]))
    assert w[1] / w[0] == pytest.approx(10 ** (-0.4 * 2.0))


def test_load_grids_checks_edges(tmp_path):
    p = tmp_path / "g.json"
    shape = (len(ghost.MR_EDGES) - 1, len(ghost.GR_EDGES) - 1)
    d = {
        "mr_edges": ghost.MR_EDGES.round(6).tolist(),
        "gr_edges": ghost.GR_EDGES.round(6).tolist(),
        "grids": {"ghost_snia": np.ones(shape).tolist()},
    }
    p.write_text(json.dumps(d))
    assert ghost.load_grids(p)["ghost_snia"].shape == shape
    d["mr_edges"] = d["mr_edges"][:-1]
    p.write_text(json.dumps(d))
    with pytest.raises(ValueError, match="bin edges"):
        ghost.load_grids(p)


def test_packaged_grids():
    grids = ghost.load_grids()
    assert set(grids) == {"ghost_snia", "ghost_snii", "ghost_snibc"}
    for g in grids.values():
        assert g.shape == (len(ghost.MR_EDGES) - 1, len(ghost.GR_EDGES) - 1)
        # SN hosts favour bright galaxies; the faint end follows light
        assert g[4:10].mean() > 10 * g[-6:].mean()
        assert np.all(np.isfinite(g)) and np.all(g >= 0)
