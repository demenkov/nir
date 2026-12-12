"""Стратегии инкрементальной синхронизации источник -> хранилище.

* DeleteInsert   — базовый метод (baseline 1): удаление «хвоста» за последние H секунд
                   и повторная загрузка (две независимые операции).
* MaxIdIncrement — базовый метод (baseline 2): догрузка строк с id > max(id) хранилища.
* Proposed       — предложенный метод: промежуточная таблица-клон, граница чтения по
                   перекрывающемуся трейлинговому окну W (min(id) строк хранилища за
                   последние W секунд), атомарная замена окна (mode="replace") или
                   слияние MERGE без удаления (mode="merge").
"""

import os
import time

from .storage import COLUMNS, TARGET_DDL, ts_sql


class Strategy:
    name = "base"

    def __init__(self, source, warehouse, workdir):
        self.src = source
        self.wh = warehouse
        self.con = warehouse.con
        self.csv = os.path.join(workdir, f"batch_{self.name}.csv")

    def _load(self, table: str):
        self.con.execute(f"COPY {table} FROM '{self.csv}' (HEADER, DELIMITER ',')")

    def run_cycle(self, t: float, on_gap_start=None) -> dict:
        raise NotImplementedError


class DeleteInsert(Strategy):
    name = "delete_insert"

    def __init__(self, source, warehouse, workdir, tail_s: float):
        super().__init__(source, warehouse, workdir)
        self.tail_s = tail_s

    def run_cycle(self, t, on_gap_start=None):
        t0 = time.perf_counter()
        t_from = max(0.0, t - self.tail_s)
        rows = self.src.export_csv(t, f"t_created >= {t_from}", self.csv)
        self.con.execute(f"DELETE FROM target WHERE created_at >= {ts_sql(t_from)}")
        g0 = time.perf_counter()
        self._load("target")
        g1 = time.perf_counter()
        return {"rows_read": rows, "cycle_ms": (g1 - t0) * 1e3, "gap_ms": (g1 - g0) * 1e3}


class MaxIdIncrement(Strategy):
    name = "max_id"

    def run_cycle(self, t, on_gap_start=None):
        t0 = time.perf_counter()
        max_id = self.con.execute("SELECT coalesce(max(id), 0) FROM target").fetchone()[0]
        rows = self.src.export_csv(t, f"id > {max_id}", self.csv)
        self._load("target")
        return {"rows_read": rows, "cycle_ms": (time.perf_counter() - t0) * 1e3, "gap_ms": 0.0}


class Proposed(Strategy):
    def __init__(self, source, warehouse, workdir, window_s: float, mode: str = "replace"):
        self.name = f"proposed_{mode}"
        super().__init__(source, warehouse, workdir)
        self.window_s = window_s
        self.mode = mode

    def boundary(self, t: float) -> int:
        return self.con.execute(f"""
            SELECT coalesce(
                (SELECT min(id) FROM target WHERE created_at >= {ts_sql(t - self.window_s)}),
                (SELECT max(id) FROM target),
                0)
        """).fetchone()[0]

    def _apply(self, boundary: int):
        if self.mode == "replace":
            self.con.execute("BEGIN TRANSACTION")
            try:
                self.con.execute(f"DELETE FROM target WHERE id >= {boundary}")
                self.con.execute("INSERT INTO target SELECT * FROM staging")
                self.con.execute("COMMIT")
            except Exception:
                self.con.execute("ROLLBACK")
                raise
        else:
            upd = ", ".join(f"{c} = s.{c}" for c in COLUMNS if c != "id")
            self.con.execute(f"""
                MERGE INTO target AS t USING staging AS s ON t.id = s.id
                WHEN MATCHED THEN UPDATE SET {upd}
                WHEN NOT MATCHED THEN INSERT ({", ".join(COLUMNS)})
                                      VALUES ({", ".join("s." + c for c in COLUMNS)})
            """)

    def run_cycle(self, t, on_gap_start=None):
        t0 = time.perf_counter()
        self.con.execute("DROP TABLE IF EXISTS staging")
        self.con.execute(TARGET_DDL.format(name="staging"))
        b = self.boundary(t)
        rows = self.src.export_csv(t, f"id >= {b}", self.csv)
        self._load("staging")
        self._apply(b)
        self.con.execute("DROP TABLE staging")
        return {"rows_read": rows, "cycle_ms": (time.perf_counter() - t0) * 1e3,
                "gap_ms": 0.0, "boundary": b}

    def resync_range(self, t: float, id_from: int, id_to: int) -> int:
        """Повторная синхронизация диапазона идентификаторов через MERGE (без удаления)."""
        self.con.execute("DROP TABLE IF EXISTS staging")
        self.con.execute(TARGET_DDL.format(name="staging"))
        rows = self.src.export_csv(t, f"id BETWEEN {id_from} AND {id_to}", self.csv)
        self._load("staging")
        mode, self.mode = self.mode, "merge"
        try:
            self._apply(id_from)
        finally:
            self.mode = mode
        self.con.execute("DROP TABLE staging")
        return rows


def make(name: str, source, warehouse, workdir, window_s: float):
    if name == "delete_insert":
        return DeleteInsert(source, warehouse, workdir, tail_s=window_s)
    if name == "max_id":
        return MaxIdIncrement(source, warehouse, workdir)
    if name == "proposed_replace":
        return Proposed(source, warehouse, workdir, window_s, "replace")
    if name == "proposed_merge":
        return Proposed(source, warehouse, workdir, window_s, "merge")
    raise ValueError(name)
