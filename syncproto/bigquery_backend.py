"""Контрольная серия на Google BigQuery: хранилище — BigQuery, источник — прежний (DuckDB).

Поток транзакций и источник те же, что в E1–E4; меняется только хранилище.
Данные передаются в хранилище, как и в основном стенде, через CSV (задание загрузки BigQuery).

* DeleteInsert   — DELETE «хвоста» и загрузка CSV в целевую таблицу (два независимых шага);
* MaxIdIncrement — загрузка CSV со строками id > max(id);
* Proposed       — промежуточная таблица CREATE TABLE … LIKE target (копирует схему, а также
                   партиционирование и кластеризацию, если они заданы; в E5 целевая таблица
                   не партиционирована), загрузка CSV в неё, затем
                   многооператорная транзакция DELETE id >= b + INSERT (mode="replace")
                   или один оператор MERGE без удаления (mode="merge").

Учётные данные берутся из Application Default Credentials (gcloud auth application-default login);
в коде и репозитории их нет.
"""

import os
import threading
import time

RETRIES = 6

import duckdb

from .storage import COLUMNS

EPOCH = "TIMESTAMP '2026-12-07 00:00:00'"

DDL = """
CREATE TABLE `{name}` (
    id INT64, domain_id INT64, customer_id INT64,
    order_amount NUMERIC, settled_amount NUMERIC, status STRING,
    created_at TIMESTAMP, updated_at TIMESTAMP
)
"""


def ts_sql(seconds: float) -> str:
    return f"TIMESTAMP_ADD({EPOCH}, INTERVAL {seconds * 1e6:.0f} MICROSECOND)"


def _schema():
    from google.cloud import bigquery as bq
    t = {"id": "INT64", "domain_id": "INT64", "customer_id": "INT64", "order_amount": "NUMERIC",
         "settled_amount": "NUMERIC", "status": "STRING", "created_at": "TIMESTAMP",
         "updated_at": "TIMESTAMP"}
    return [bq.SchemaField(c, t[c]) for c in COLUMNS]


class BQWarehouse:
    """Целевая таблица в наборе данных BigQuery; у каждого прогона своё имя таблицы."""

    def __init__(self, project: str, dataset: str, location: str, run_tag: str):
        from google.cloud import bigquery as bq
        self.bq = bq
        self.client = bq.Client(project=project, location=location)
        self.location = location
        self.ds = f"{project}.{dataset}"
        ds = bq.Dataset(self.ds)
        ds.location = location
        self.client.create_dataset(ds, exists_ok=True)
        self.bytes_billed = 0
        self.retries = 0
        self.target = f"{self.ds}.{run_tag}_target"
        self.staging = f"{self.ds}.{run_tag}_staging"
        self.q(f"DROP TABLE IF EXISTS `{self.target}`")
        self.q(DDL.format(name=self.target))

    def _retry(self, fn):
        """Повтор при превышении лимита частоты изменений таблицы (HTTP 429/403 rateLimitExceeded).
        Число повторов учитывается: время ожидания попадает в длительность цикла."""
        from google.api_core import exceptions as ex
        for k in range(RETRIES):
            try:
                return fn()
            except (ex.TooManyRequests, ex.Forbidden) as e:
                if "rateLimitExceeded" not in str(e) or k == RETRIES - 1:
                    raise
                self.retries += 1
                time.sleep(2 ** k)

    def q(self, sql: str):
        def go():
            job = self.client.query(sql)
            rows = job.result()
            self.bytes_billed += job.total_bytes_billed or 0
            return rows
        return self._retry(go)

    def scalar(self, sql: str):
        return next(iter(self.q(sql)))[0]

    def load_csv(self, table: str, path: str):
        cfg = self.bq.LoadJobConfig(source_format=self.bq.SourceFormat.CSV, skip_leading_rows=1,
                                    write_disposition=self.bq.WriteDisposition.WRITE_APPEND,
                                    schema=_schema())
        def go():
            with open(path, "rb") as f:
                self.client.load_table_from_file(f, table, job_config=cfg).result()
        self._retry(go)

    def count(self) -> int:
        return self.scalar(f"SELECT count(*) FROM `{self.target}`")

    def snapshot(self):
        """Копия целевой таблицы в локальной DuckDB — для той же проверки полноты, что в E1."""
        df = self.client.list_rows(self.target, selected_fields=_schema()).to_dataframe()
        df["order_amount"] = df["order_amount"].astype(float)
        df["settled_amount"] = df["settled_amount"].astype(float)
        con = duckdb.connect()
        con.register("t_df", df)
        con.execute("""CREATE TABLE target AS SELECT id, domain_id, customer_id,
                         CAST(order_amount AS DECIMAL(12,2)) AS order_amount,
                         CAST(settled_amount AS DECIMAL(12,2)) AS settled_amount,
                         status, created_at, updated_at FROM t_df""")
        con.unregister("t_df")
        return con

    def drop(self):
        self.q(f"DROP TABLE IF EXISTS `{self.target}`")
        self.q(f"DROP TABLE IF EXISTS `{self.staging}`")


class BQReader(threading.Thread):
    """«Аналитик»: непрерывно выполняет count(*) отдельным клиентом."""

    def __init__(self, wh: BQWarehouse):
        super().__init__(daemon=True)
        self.client = wh.bq.Client(project=wh.client.project, location=wh.location)
        self.sql = f"SELECT count(*) FROM `{wh.target}`"
        self.baseline = 0
        self.active = False           # чтения считаются только во время цикла синхронизации
        self.stop_flag = threading.Event()
        self.reads = self.incomplete = self.max_deficit = 0

    def run(self):
        while not self.stop_flag.is_set():
            base = self.baseline
            try:
                n = next(iter(self.client.query(self.sql).result()))[0]
            except Exception:
                if self.stop_flag.is_set():
                    return
                time.sleep(1)
                continue
            if not self.active:
                time.sleep(0.5)
                continue
            self.reads += 1
            if n < base:
                self.incomplete += 1
                self.max_deficit = max(self.max_deficit, base - n)


class Strategy:
    name = "base"

    def __init__(self, source, wh: BQWarehouse, workdir):
        self.src, self.wh = source, wh
        self.csv = os.path.join(workdir, f"bq_batch_{self.name}.csv")


class DeleteInsert(Strategy):
    name = "delete_insert"

    def __init__(self, source, wh, workdir, tail_s):
        super().__init__(source, wh, workdir)
        self.tail_s = tail_s

    def run_cycle(self, t):
        t0 = time.perf_counter()
        t_from = max(0.0, t - self.tail_s)
        rows = self.src.export_csv(t, f"t_created >= {t_from}", self.csv)
        self.wh.q(f"DELETE FROM `{self.wh.target}` WHERE created_at >= {ts_sql(t_from)}")
        g0 = time.perf_counter()
        self.wh.load_csv(self.wh.target, self.csv)
        g1 = time.perf_counter()
        return {"rows_read": rows, "cycle_ms": (g1 - t0) * 1e3, "gap_ms": (g1 - g0) * 1e3}


class MaxIdIncrement(Strategy):
    name = "max_id"

    def run_cycle(self, t):
        t0 = time.perf_counter()
        max_id = self.wh.scalar(f"SELECT coalesce(max(id), 0) FROM `{self.wh.target}`")
        rows = self.src.export_csv(t, f"id > {max_id}", self.csv)
        if rows:
            self.wh.load_csv(self.wh.target, self.csv)
        return {"rows_read": rows, "cycle_ms": (time.perf_counter() - t0) * 1e3, "gap_ms": 0.0}


class Proposed(Strategy):
    def __init__(self, source, wh, workdir, window_s, mode):
        self.name = f"proposed_{mode}"
        super().__init__(source, wh, workdir)
        self.window_s, self.mode = window_s, mode

    def boundary(self, t):
        tg = self.wh.target
        return self.wh.scalar(f"""
            SELECT coalesce(
              (SELECT min(id) FROM `{tg}` WHERE created_at >= {ts_sql(t - self.window_s)}),
              (SELECT max(id) FROM `{tg}`), 0)""")

    def run_cycle(self, t):
        t0 = time.perf_counter()
        tg, st = self.wh.target, self.wh.staging
        self.wh.q(f"CREATE OR REPLACE TABLE `{st}` LIKE `{tg}`")
        b = self.boundary(t)
        rows = self.src.export_csv(t, f"id >= {b}", self.csv)
        if rows:
            self.wh.load_csv(st, self.csv)
        if self.mode == "replace":
            # незафиксированная транзакция при ошибке откатывается по завершении скрипта
            self.wh.q(f"""
                BEGIN TRANSACTION;
                DELETE FROM `{tg}` WHERE id >= {b};
                INSERT INTO `{tg}` SELECT * FROM `{st}`;
                COMMIT TRANSACTION;""")
        else:
            upd = ", ".join(f"{c} = s.{c}" for c in COLUMNS if c != "id")
            self.wh.q(f"""
                MERGE `{tg}` AS t USING `{st}` AS s ON t.id = s.id
                WHEN MATCHED THEN UPDATE SET {upd}
                WHEN NOT MATCHED THEN INSERT ({", ".join(COLUMNS)})
                                      VALUES ({", ".join("s." + c for c in COLUMNS)})""")
        return {"rows_read": rows, "cycle_ms": (time.perf_counter() - t0) * 1e3,
                "gap_ms": 0.0, "boundary": b}


def make(name, source, wh, workdir, window_s):
    if name == "delete_insert":
        return DeleteInsert(source, wh, workdir, window_s)
    if name == "max_id":
        return MaxIdIncrement(source, wh, workdir)
    if name in ("proposed_replace", "proposed_merge"):
        return Proposed(source, wh, workdir, window_s, name.split("_")[1])
    raise ValueError(name)
