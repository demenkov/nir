"""Генератор нагрузки на транзакционный источник (эмуляция OLTP).

Каждая транзакция получает идентификатор в момент начала (alloc), а становится
видимой читателям только после фиксации (commit). Задержка фиксации случайна,
поэтому порядок фиксации не совпадает с порядком идентификаторов — именно это
приводит к пропуску строк при инкременте по max(id).
"""

from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class WorkloadConfig:
    rate_per_s: float = 100.0          # интенсивность вставок, транзакций/с
    duration_s: float = 7200.0         # длительность моделируемого периода, с
    n_domains: int = 20                # число клиентов (доменов)
    delay_median_s: float = 0.05       # медиана задержки фиксации обычной транзакции
    delay_sigma: float = 1.0           # параметр логнормального распределения задержки
    long_tx_share: float = 0.002       # доля «длинных» транзакций
    long_tx_max_s: float = 60.0        # максимальная задержка длинной транзакции
    update_share: float = 0.3          # доля строк, которые позже обновляются (смена статуса)
    update_max_s: float = 240.0        # максимальная задержка обновления после фиксации
    seed: int = 1

    def as_dict(self):
        return asdict(self)


def generate(cfg: WorkloadConfig) -> pd.DataFrame:
    rng = np.random.default_rng(cfg.seed)
    n_expected = int(cfg.rate_per_s * cfg.duration_s * 1.05) + 100
    gaps = rng.exponential(1.0 / cfg.rate_per_s, n_expected)
    alloc = np.cumsum(gaps)
    alloc = alloc[alloc < cfg.duration_s]
    n = alloc.size

    delay = rng.lognormal(np.log(cfg.delay_median_s), cfg.delay_sigma, n)
    is_long = rng.random(n) < cfg.long_tx_share
    delay[is_long] = rng.uniform(1.0, cfg.long_tx_max_s, is_long.sum())
    commit = alloc + delay

    is_upd = rng.random(n) < cfg.update_share
    update_ts = np.where(is_upd, commit + rng.uniform(1.0, cfg.update_max_s, n), np.inf)

    amount = np.round(rng.gamma(2.0, 5.0, n), 2)
    settled = np.round(amount * rng.choice([0.0, 0.0, 0.5, 1.0, 2.0, 5.0], n), 2)

    return pd.DataFrame({
        "id": np.arange(1, n + 1, dtype=np.int64),
        "domain_id": rng.integers(1, cfg.n_domains + 1, n).astype(np.int32),
        "customer_id": rng.integers(1, 50_000, n).astype(np.int32),
        "order_amount": amount,
        "settled_amount": settled,
        "t_created": alloc,
        "commit_ts": commit,
        "update_ts": update_ts,
    })
