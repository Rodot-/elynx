"""Parquet exports, and loading on several GPUs (tested with several CPU processes, as on a cluster)."""

import json
import os

import numpy as np
import pyarrow.parquet as pq
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from elynx_data import ExportReader, make_loader


def test_parquet_export_matches_safetensors(ex, ex_parquet):
    m1 = json.loads((ex / "manifest.json").read_text())
    m2 = json.loads((ex_parquet / "manifest.json").read_text())
    assert m2["file_format"] == "parquet" and m1["file_format"] == "safetensors"
    assert all(s["file"].endswith(".parquet") for s in m2["shards"])
    assert m1["counts"] == m2["counts"] and m1["scaling"] == m2["scaling"]
    for split in ("train", "val", "test"):
        a, b = ExportReader(ex, split), ExportReader(ex_parquet, split)
        assert len(a) == len(b)
        for i in range(0, len(a), 7):
            oa, ob = a[i], b[i]
            for c in oa["points"]:
                assert (
                    np.array_equal(oa["points"][c], ob["points"][c])
                    and oa["points"][c].dtype == ob["points"][c].dtype
                )
            assert np.array_equal(oa["features"], ob["features"]) and oa["meta"] == ob["meta"]
            assert oa["targets"] == ob["targets"]
        assert np.array_equal(a.lengths(), b.lengths())
        assert np.array_equal(a.column("target.class"), b.column("target.class"))
    for x, y in zip(
        make_loader(ex, "train", seed=1), make_loader(ex_parquet, "train", seed=1), strict=True
    ):
        assert all(torch.equal(x[k], y[k]) for k in x)


def test_parquet_is_one_row_per_object(ex_parquet):
    """Other tools can read the files: one row per object, points as lists."""
    m = json.loads((ex_parquet / "manifest.json").read_text())
    sh = m["shards"][0]
    df = pq.read_table(ex_parquet / sh["file"]).to_pandas()
    assert len(df) == sh["n_objects"]
    assert sum(len(x) for x in df["points.flux"]) == sh["n_points"]
    assert len(df["object.features"].iloc[0]) == len(m["object_columns"])
    r = ExportReader(ex_parquet, sh["split"])
    assert np.array_equal(df["points.time"].iloc[3], r[3]["points"]["time"])


def test_bad_file_format_refused(ex):
    from elynx_data import Catalog, Prepare, Split, export

    with pytest.raises(ValueError, match="file_format"):
        export(
            Catalog.__new__(Catalog), Split.__new__(Split), Prepare(), ex / "x", file_format="csv"
        )


# ---------------------------------------------------------------------- several GPUs, simulated
# with CPU processes
def _rank_worker(rank, world, init_file, out_dir, export_dir, balance):
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world)
    try:
        kw = {"balance": ["class"]} if balance else {}
        loader = make_loader(
            export_dir, "train", batch_size=32, seed=7, **kw
        )  # rank and world size from dist
        seen = {}
        for epoch in range(2):
            loader.set_epoch(epoch)
            seen[epoch] = [b["index"].tolist() for b in loader]
        # a few steps of a model trained across ranks: weights must stay the same on every rank
        torch.manual_seed(0)
        model = torch.nn.parallel.DistributedDataParallel(
            torch.nn.Linear(2, len(loader.dataset.manifest["class_map"]["labels"]))
        )
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        loader.set_epoch(0)
        for k, b in enumerate(loader):
            m = b["mask"]
            x = torch.stack([(b["flux"] * m).sum(1) / m.sum(1) / 1000, b["length"] / 100.0], 1)
            loss = torch.nn.functional.cross_entropy(model(x), b["class"])
            opt.zero_grad()
            loss.backward()
            opt.step()
            if k == 4:
                break
        w = model.module.weight.detach().numpy().tolist()
        with open(os.path.join(out_dir, f"rank{rank}.json"), "w") as fh:
            json.dump({"seen": seen, "weights": w, "n_batches": len(loader)}, fh)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world,balance", [(2, False), (3, True)])
def test_several_ranks(ex, tmp_path, world, balance):
    mp.spawn(
        _rank_worker,
        args=(world, str(tmp_path / "init"), str(tmp_path), str(ex), balance),
        nprocs=world,
    )
    res = [json.loads((tmp_path / f"rank{r}.json").read_text()) for r in range(world)]
    n = len(make_loader(ex, "train").dataset)
    assert len({r["n_batches"] for r in res}) == 1  # every rank runs the same number of steps
    for epoch in ("0", "1"):
        batches = [b for r in res for b in r["seen"][epoch]]
        assert len({len(r["seen"][epoch]) for r in res}) == 1
        flat = [i for b in batches for i in b]
        if not balance:
            assert set(flat) == set(
                range(n)
            )  # every object once (a few repeated to even out the ranks)
            assert len(flat) - n < world * 32
        # no batch is given to two ranks, except the few repeated so every rank has the same number
        tb = [tuple(b) for b in batches]
        assert len(tb) - len(set(tb)) < world
    assert res[0]["seen"]["0"] != res[0]["seen"]["1"]  # epochs differ
    for r in res[1:]:
        assert np.allclose(r["weights"], res[0]["weights"])  # gradients were shared
