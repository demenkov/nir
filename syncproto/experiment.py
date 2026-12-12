"""Один прогон эксперимента: стратегия × конфигурация нагрузки × seed.

Во время синхронизации в отдельном потоке работает «аналитик» — непрерывно выполняет
запрос count(*) к целевой таблице. Чтение считается неполным, если оно вернуло меньше
строк, чем было зафиксировано в хранилище до начала текущего цикла (данные «пропали»).
"""

import os
import shutil
import tempfile
import threading
import time
from dataclasses import dataclass

from .storage import Source, Warehouse
from .strategies import make
from .workload import WorkloadConfig, generate


@dataclass(frozen=True)
class RunConfig:
    strategy: str
    window_s: float = 600.0       # H для DELETE+INSERT, W для предложенного метода
    cycle_s: float = 300.0        # период запуска синхронизации (5 минут)
    reader: bool = True
    track_latency: bool = False   # фиксировать момент первой загрузки каждой строки


class Reader(threading.Thread):
    def __init__(self, cursor):
        super().__init__(daemon=True)
        self.cur = cursor
        self.baseline = 0
        self.stop_flag = threading.Event()
        self.reads = 0
        self.incomplete = 0
        self.max_deficit = 0

    def run(self):
        while not self.stop_flag.is_set():
            base = self.baseline
            n = self.cur.execute("SELECT count(*) FROM target").fetchone()[0]
            self.reads += 1
            if n < base:
                self.incomplete += 1
                self.max_deficit = max(self.max_deficit, base - n)


def evaluate(src: Source, wh: Warehouse, t_last: float) -> dict:
    truth = src.truth(t_last)
    wh.con.register("truth_df", truth)
    r = wh.con.execute("""
        SELECT
          (SELECT count(*) FROM truth_df t ANTI JOIN target USING (id))            AS missing,
          (SELECT count(*) - count(DISTINCT id) FROM target)                       AS duplicates,
          (SELECT count(*) FROM truth_df t JOIN target g USING (id)
             WHERE g.status <> t.status OR g.settled_amount <> CAST(t.settled_amount AS DECIMAL(12,2)))
                                                                                   AS stale,
          (SELECT count(*) FROM truth_df)                                          AS truth_rows
    """).fetchone()
    wh.con.unregister("truth_df")
    return dict(zip(["missing", "duplicates", "stale", "truth_rows"], r))


def latency(src: Source, wh: Warehouse) -> dict:
    """Задержка видимости: от фиксации в источнике до первого появления в хранилище, с."""
    commits = src.con.execute("SELECT id, commit_ts FROM events").df()
    wh.con.register("commits_df", commits)
    r = wh.con.execute("""
        SELECT avg(f.t_visible - c.commit_ts),
               quantile_cont(f.t_visible - c.commit_ts, 0.95),
               max(f.t_visible - c.commit_ts)
        FROM first_seen f JOIN commits_df c USING (id)
    """).fetchone()
    wh.con.unregister("commits_df")
    return dict(zip(["lat_mean_s", "lat_p95_s", "lat_max_s"], r))


def run_once(wcfg: WorkloadConfig, rcfg: RunConfig, workdir: str = None) -> dict:
    own_dir = workdir is None
    workdir = workdir or tempfile.mkdtemp(prefix="syncproto_")
    try:
        events = generate(wcfg)
        src = Source(events, os.path.join(workdir, "source.duckdb"))
        wh = Warehouse(os.path.join(workdir, "warehouse.duckdb"))
        strat = make(rcfg.strategy, src, wh, workdir, rcfg.window_s)

        if rcfg.track_latency:
            wh.con.execute("CREATE TABLE first_seen (id BIGINT, t_visible DOUBLE)")
        reader = Reader(wh.reader()) if rcfg.reader else None
        if reader:
            reader.start()

        cycles = []
        n_cycles = int(wcfg.duration_s // rcfg.cycle_s)
        t_wall = time.perf_counter()
        for k in range(1, n_cycles + 1):
            t = k * rcfg.cycle_s
            if reader:
                reader.baseline = wh.count()
                r0, i0 = reader.reads, reader.incomplete
            c = strat.run_cycle(t)
            if rcfg.track_latency:
                t_vis = t + c["cycle_ms"] / 1000.0
                wh.con.execute(f"""
                    INSERT INTO first_seen
                    SELECT id, {t_vis} FROM target ANTI JOIN first_seen USING (id)
                """)
            if reader:
                c["reads"] = reader.reads - r0
                c["incomplete_reads"] = reader.incomplete - i0
            c["cycle"] = k
            cycles.append(c)
        wall_s = time.perf_counter() - t_wall
        if reader:
            reader.stop_flag.set()
            reader.join()

        quality = evaluate(src, wh, n_cycles * rcfg.cycle_s)
        if rcfg.track_latency:
            quality.update(latency(src, wh))
        hours = n_cycles * rcfg.cycle_s / 3600.0
        res = {
            "strategy": rcfg.strategy, "window_s": rcfg.window_s, "cycle_s": rcfg.cycle_s,
            "seed": wcfg.seed, "rate_per_s": wcfg.rate_per_s,
            "source_rows": len(events), "cycles": n_cycles, "wall_s": wall_s,
            "rows_read_total": sum(c["rows_read"] for c in cycles),
            "cycle_ms_mean": sum(c["cycle_ms"] for c in cycles) / n_cycles,
            "gap_ms_mean": sum(c["gap_ms"] for c in cycles) / n_cycles,
            "gap_ms_max": max(c["gap_ms"] for c in cycles),
            "rows_read_per_h": sum(c["rows_read"] for c in cycles) / hours,
            "proc_s_per_h": sum(c["cycle_ms"] for c in cycles) / 1000.0 / hours,
            "read_amp": sum(c["rows_read"] for c in cycles) / len(events),
            "gap_share_pct": sum(c["gap_ms"] for c in cycles) / 1000.0 / (n_cycles * rcfg.cycle_s) * 100,
            **quality,
        }
        if reader:
            res["reads"] = reader.reads
            res["incomplete_reads"] = reader.incomplete
            res["max_deficit"] = reader.max_deficit
        res["per_cycle"] = cycles
        src.close()
        wh.close()
        return res
    finally:
        if own_dir:
            shutil.rmtree(workdir, ignore_errors=True)
