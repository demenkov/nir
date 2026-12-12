"""Источник (эмуляция транзакционной СУБД) и аналитическое хранилище (DuckDB).

Источник и хранилище — две независимые базы DuckDB. Данные между ними передаются
только через промежуточный CSV-файл, как в исследуемой системе
(выгрузка из источника -> файл -> пакетная загрузка в хранилище).
"""

import os

import duckdb
import pandas as pd

EPOCH = "TIMESTAMP '2026-12-07 00:00:00'"
COLUMNS = ["id", "domain_id", "customer_id", "order_amount", "settled_amount",
           "status", "created_at", "updated_at"]

TARGET_DDL = """
CREATE TABLE IF NOT EXISTS {name} (
    id          BIGINT,
    domain_id   INTEGER,
    customer_id   INTEGER,
    order_amount  DECIMAL(12, 2),
    settled_amount  DECIMAL(12, 2),
    status      VARCHAR,
    created_at  TIMESTAMP,
    updated_at  TIMESTAMP
)
"""


def ts_sql(seconds: float) -> str:
    return f"({EPOCH} + to_microseconds(CAST({seconds * 1e6:.0f} AS BIGINT)))"


class Source:
    """Транзакционный источник: строка видна в момент T, только если commit_ts <= T."""

    def __init__(self, events: pd.DataFrame, path: str):
        self.path = path
        for p in (path, path + ".wal"):
            if os.path.exists(p):
                os.remove(p)
        self.con = duckdb.connect(path)
        self.con.register("events_df", events)
        self.con.execute("CREATE TABLE events AS SELECT * FROM events_df")
        self.con.unregister("events_df")
        self.con.execute("CREATE INDEX events_id ON events(id)")

    def _visible_sql(self, t: float, predicate: str) -> str:
        return f"""
            SELECT id, domain_id, customer_id, order_amount,
                   CASE WHEN update_ts <= {t} THEN settled_amount ELSE 0 END AS settled_amount,
                   CASE WHEN update_ts <= {t} THEN 'settled' ELSE 'pending' END AS status,
                   {EPOCH} + to_microseconds(CAST(t_created * 1e6 AS BIGINT)) AS created_at,
                   {EPOCH} + to_microseconds(CAST(
                        (CASE WHEN update_ts <= {t} THEN update_ts ELSE commit_ts END) * 1e6
                        AS BIGINT)) AS updated_at
            FROM events
            WHERE commit_ts <= {t} AND ({predicate})
            ORDER BY id
        """

    def export_csv(self, t: float, predicate: str, csv_path: str) -> int:
        """Выгружает видимые в момент t строки, удовлетворяющие предикату, в CSV."""
        sql = self._visible_sql(t, predicate)
        self.con.execute(f"COPY ({sql}) TO '{csv_path}' (HEADER, DELIMITER ',')")
        return self.con.execute(f"SELECT count(*) FROM ({sql})").fetchone()[0]

    def truth(self, t: float) -> pd.DataFrame:
        """Эталонное состояние источника в момент t (для проверки полноты и актуальности)."""
        return self.con.execute(self._visible_sql(t, "TRUE")).df()

    def close(self):
        self.con.close()


class Warehouse:
    """Аналитическое хранилище с целевой таблицей target."""

    def __init__(self, path: str):
        self.path = path
        for p in (path, path + ".wal"):
            if os.path.exists(p):
                os.remove(p)
        self.con = duckdb.connect(path)
        self.con.execute(TARGET_DDL.format(name="target"))

    def reader(self):
        return self.con.cursor()

    def count(self) -> int:
        return self.con.execute("SELECT count(*) FROM target").fetchone()[0]

    def fingerprint(self) -> tuple:
        return self.con.execute(
            "SELECT count(*), sum(hash(id, status, settled_amount, updated_at)) FROM target"
        ).fetchone()

    def close(self):
        self.con.close()
