"""E5 — контрольная серия на Google BigQuery (условия E1: 100 транз./с, Δ = 5 мин, W = H = 10 мин).

Источник и поток транзакций — те же, что в E1 (DuckDB, те же seed); хранилище — BigQuery.
Нужен собственный проект Google Cloud с включённой оплатой (в режиме sandbox DML недоступен)
и Application Default Credentials:

    gcloud auth application-default login
    python run_bigquery.py --project <PROJECT_ID> [--location EU] [--seeds 101 202 303] [--hours 2]

Результаты: results/e5_raw.csv, results/e5_summary.csv, results/e5_environment.json.
Таблицы прогонов удаляются после проверки; набор данных остаётся пустым.

Между циклами выдерживается пауза (по умолчанию 10 с, в замер не входит): BigQuery ограничивает
частоту изменений одной таблицы, а в реальной системе между циклами проходит Δ = 5 мин.
"""

import argparse
import json
import os
import platform
import shutil
import tempfile
import time
from datetime import datetime, timezone

import pandas as pd

from run_experiments import summarize
from syncproto import bigquery_backend as bqb
from syncproto.experiment import evaluate
from syncproto.storage import Source
from syncproto.workload import WorkloadConfig, generate

STRATEGIES = ["delete_insert", "max_id", "proposed_replace", "proposed_merge"]
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


class _Snap:
    """Обёртка, чтобы evaluate() из основного стенда работала со снимком таблицы BigQuery."""

    def __init__(self, con):
        self.con = con


def run_once(args, strategy, seed):
    w = WorkloadConfig(duration_s=args.hours * 3600.0, seed=seed)
    workdir = tempfile.mkdtemp(prefix="syncproto_bq_")
    tag = f"e5_{strategy}_{seed}_{int(time.time())}"
    wh = reader = None
    try:
        events = generate(w)
        src = Source(events, os.path.join(workdir, "source.duckdb"))
        wh = bqb.BQWarehouse(args.project, args.dataset, args.location, tag)
        strat = bqb.make(strategy, src, wh, workdir, args.window)
        reader = bqb.BQReader(wh)
        reader.start()
        cycles = []
        n = int(w.duration_s // args.cycle)
        for k in range(1, n + 1):
            t = k * args.cycle
            if k > 1:
                time.sleep(args.pause)
            reader.baseline = wh.count()
            rt0 = wh.retries
            r0, i0 = reader.reads, reader.incomplete
            reader.active = True
            c = strat.run_cycle(t)
            reader.active = False
            c.update(cycle=k, reads=reader.reads - r0, incomplete_reads=reader.incomplete - i0,
                     retries=wh.retries - rt0)
            cycles.append(c)
            print(f"  {strategy:<17} seed={seed} cycle {k:>2}/{n} {c['cycle_ms']:7.0f} ms"
                  f" gap={c['gap_ms']:6.0f} incomplete={c['incomplete_reads']}", flush=True)
        reader.stop_flag.set()
        reader.join()
        snap = wh.snapshot()
        q = evaluate(src, _Snap(snap), n * args.cycle)
        snap.close()
        src.close()
        return {"strategy": strategy, "seed": seed, "rate_per_s": w.rate_per_s,
                "window_s": args.window, "cycle_s": args.cycle, "cycles": n,
                "source_rows": len(events),
                "rows_read_total": sum(c["rows_read"] for c in cycles),
                "cycle_ms_mean": sum(c["cycle_ms"] for c in cycles) / n,
                "gap_ms_mean": sum(c["gap_ms"] for c in cycles) / n,
                "gap_ms_max": max(c["gap_ms"] for c in cycles),
                "reads": reader.reads, "incomplete_reads": reader.incomplete,
                "max_deficit": reader.max_deficit, "retries": wh.retries,
                "gb_billed": wh.bytes_billed / 1e9, **q}
    finally:
        if reader is not None:
            reader.stop_flag.set()
            reader.join(timeout=60)
        if wh is not None:
            wh.drop()
        shutil.rmtree(workdir, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", required=True)
    ap.add_argument("--dataset", default="syncproto_e5")
    ap.add_argument("--location", default="EU")
    ap.add_argument("--seeds", type=int, nargs="+", default=[101, 202, 303])
    ap.add_argument("--hours", type=float, default=2.0)
    ap.add_argument("--cycle", type=float, default=300.0)
    ap.add_argument("--window", type=float, default=600.0)
    ap.add_argument("--pause", type=float, default=10.0, help="пауза между циклами, с (не входит в замер)")
    ap.add_argument("--strategies", nargs="+", default=STRATEGIES)
    args = ap.parse_args()

    rows = []
    for st in args.strategies:
        for sd in args.seeds:
            r = run_once(args, st, sd)
            rows.append(r)
            print(f"{st:<17} seed={sd} missing={r['missing']} stale={r['stale']} "
                  f"dup={r['duplicates']} incomplete={r['incomplete_reads']}/{r['reads']} "
                  f"cycle={r['cycle_ms_mean']:.0f} ms gap={r['gap_ms_mean']:.0f} ms retries={r['retries']}", flush=True)
            pd.DataFrame(rows).to_csv(os.path.join(RES, "e5_raw.csv"), index=False)
    raw = pd.DataFrame(rows)
    summarize(raw, ["strategy"]).to_csv(os.path.join(RES, "e5_summary.csv"), index=False)
    from google.cloud import bigquery as bq
    env = {"date_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d"), "location": args.location,
           "python": platform.python_version(), "google-cloud-bigquery": bq.__version__,
           "client_os": f"{platform.system()} {platform.release()}", "seeds": args.seeds,
           "hours": args.hours, "cycle_s": args.cycle, "window_s": args.window, "pause_s": args.pause,
           "pricing": "on-demand", "gb_billed_total": round(float(raw["gb_billed"].sum()), 3)}
    with open(os.path.join(RES, "e5_environment.json"), "w") as f:
        json.dump(env, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
