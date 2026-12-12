import os

import pytest

from syncproto.experiment import RunConfig, evaluate, run_once
from syncproto.storage import Source, Warehouse
from syncproto.strategies import Proposed
from syncproto.workload import WorkloadConfig, generate

SMALL = WorkloadConfig(rate_per_s=50, duration_s=1200, seed=7)


@pytest.fixture()
def env(tmp_path):
    src = Source(generate(SMALL), os.path.join(tmp_path, "s.duckdb"))
    wh = Warehouse(os.path.join(tmp_path, "w.duckdb"))
    yield src, wh, str(tmp_path)
    src.close()
    wh.close()


def test_workload_is_reproducible():
    a, b = generate(SMALL), generate(SMALL)
    assert a.equals(b)


def test_commit_order_differs_from_id_order():
    ev = generate(SMALL)
    assert not ev["commit_ts"].is_monotonic_increasing


@pytest.mark.parametrize("mode", ["replace", "merge"])
def test_proposed_is_complete_and_fresh(mode):
    r = run_once(SMALL, RunConfig(f"proposed_{mode}"))
    assert r["missing"] == 0
    assert r["duplicates"] == 0
    assert r["stale"] == 0
    assert r["incomplete_reads"] == 0


def test_max_id_loses_rows():
    r = run_once(SMALL, RunConfig("max_id", reader=False))
    assert r["missing"] > 0


def test_delete_insert_has_unavailability_gap():
    r = run_once(SMALL, RunConfig("delete_insert"))
    assert r["missing"] == 0
    assert r["gap_ms_mean"] > 0


def test_cycle_is_idempotent(env):
    src, wh, wd = env
    p = Proposed(src, wh, wd, window_s=600)
    for k in range(1, 4):
        p.run_cycle(k * 300.0)
    before = wh.fingerprint()
    p.run_cycle(900.0)
    assert wh.fingerprint() == before


def test_resync_by_range_is_idempotent_and_never_deletes(env):
    src, wh, wd = env
    p = Proposed(src, wh, wd, window_s=600)
    for k in range(1, 5):
        p.run_cycle(k * 300.0)
    wh.con.execute("DELETE FROM target WHERE id BETWEEN 1000 AND 1100")
    n_before = wh.count()
    p.resync_range(1200.0, 900, 1200)
    first = wh.fingerprint()
    p.resync_range(1200.0, 900, 1200)
    assert wh.fingerprint() == first
    assert wh.count() >= n_before
    q = evaluate(src, wh, 1200.0)
    assert q["missing"] == 0 and q["duplicates"] == 0


def test_latency_is_about_half_cycle():
    r = run_once(SMALL, RunConfig("proposed_replace", window_s=600, cycle_s=300,
                                  reader=False, track_latency=True))
    assert 100 < r["lat_mean_s"] < 200
    assert r["lat_max_s"] <= 300 + 5
