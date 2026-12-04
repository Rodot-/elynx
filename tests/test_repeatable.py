"""The kept objects must not depend on the number of workers or on which batch finishes first."""

import time

import numpy as np
import pytest

import elynx.simulate as sim


def _fake_batch(ctx, n, seed, id_offset):
    rng = np.random.default_rng(seed)
    if (id_offset // n) % 3 == 0:
        time.sleep(0.05)  # some batches are slow, so they finish out of order
    keep = np.flatnonzero(rng.random(n) < 0.3)
    recs = [{"head": {"SNID": int(id_offset + k)}, "x": float(rng.random())} for k in keep]
    return {"records": recs, "n_sim": n, "n_trigger_fail": n - len(recs)}


def _run(jobs, n_target=60, **kw):
    sunk = []
    res = sim.run_class(None, n_target, seed=5, jobs=jobs, batch_size=10, sink=sunk.extend, **kw)
    return [(r["head"]["SNID"], r["x"]) for r in sunk], res["n_sim"], res["n_accepted"]


@pytest.mark.parametrize("jobs", [2, 4, 8])
def test_same_result_for_any_number_of_workers(monkeypatch, jobs):
    monkeypatch.setattr(sim, "simulate_batch", _fake_batch)
    one = _run(1)
    assert one[2] == 60
    assert _run(jobs) == one


@pytest.mark.parametrize("n_sim_max", [10, 95, 100])
def test_same_result_when_the_attempt_limit_is_hit(monkeypatch, n_sim_max):
    monkeypatch.setattr(sim, "simulate_batch", _fake_batch)
    one = _run(1, n_target=10_000, n_sim_max=n_sim_max)
    assert one[1] == -(-n_sim_max // 10) * 10
    assert _run(4, n_target=10_000, n_sim_max=n_sim_max) == one
