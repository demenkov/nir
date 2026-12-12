"""Серия экспериментов: python run_experiments.py [--quick]

E1 — сравнение стратегий при базовой нагрузке (5 запусков, seed 101..505);
E2 — чувствительность предложенного метода к величине перекрытия окна W;
E3 — влияние интенсивности вставок на дефекты базовых методов;
E4 — влияние периода цикла Δ на оперативность данных и издержки обработки.
Отдельные серии: python run_experiments.py --series e4
Результаты: results/*.csv, results/environment.json, figures/*.png.
"""

import argparse
import json
import os
import platform
import subprocess
import sys
import time

import duckdb
import matplotlib
import numpy as np
import pandas as pd
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from syncproto.experiment import RunConfig, run_once  # noqa: E402
from syncproto.workload import WorkloadConfig  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
FIG = os.path.join(HERE, "figures")
SEEDS = [101, 202, 303, 404, 505]
LABELS = {
    "delete_insert": "DELETE+\nINSERT",
    "max_id": "max(id)",
    "proposed_replace": "Метод:\nзамена",
    "proposed_merge": "Метод:\nMERGE",
}
METRICS = ["missing", "stale", "duplicates", "gap_ms_mean", "gap_ms_max",
           "incomplete_reads", "reads", "cycle_ms_mean", "rows_read_total",
           "lat_mean_s", "lat_p95_s", "lat_max_s", "rows_read_per_h", "proc_s_per_h",
           "read_amp", "gap_share_pct", "max_deficit"]


def environment() -> dict:
    def sysctl(key):
        try:
            return subprocess.run(["sysctl", "-n", key], capture_output=True,
                                  text=True, check=True).stdout.strip()
        except Exception:  # pylint: disable=broad-except
            return platform.processor()
    return {
        "date": time.strftime("%Y-%m-%d %H:%M"),
        "os": platform.platform(),
        "cpu": sysctl("machdep.cpu.brand_string"),
        "cpu_threads": os.cpu_count(),
        "ram_gb": round(int(sysctl("hw.memsize") or 0) / 2**30, 1) if sys.platform == "darwin" else None,
        "python": platform.python_version(),
        "duckdb": duckdb.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "seeds": SEEDS,
    }


def ci95(x):
    x = np.asarray(x, dtype=float)
    if len(x) < 2 or np.allclose(x, x[0]):
        return 0.0
    return float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))


def summarize(df: pd.DataFrame, keys) -> pd.DataFrame:
    rows = []
    for k, g in df.groupby(keys, sort=False):
        k = k if isinstance(k, tuple) else (k,)
        row = dict(zip(keys, k), n=len(g))
        for m in METRICS:
            if m in g and g[m].notna().all():
                row[f"{m}_mean"] = g[m].mean()
                row[f"{m}_sd"] = g[m].std(ddof=1) if len(g) > 1 else 0.0
                row[f"{m}_ci95"] = ci95(g[m])
        rows.append(row)
    return pd.DataFrame(rows)


def series(runs, tag):
    raw, per_cycle = [], []
    for i, (w, r) in enumerate(runs, 1):
        t0 = time.time()
        res = run_once(w, r)
        for c in res.pop("per_cycle"):
            per_cycle.append({"strategy": res["strategy"], "seed": res["seed"],
                              "window_s": res["window_s"], "rate_per_s": res["rate_per_s"], **c})
        raw.append(res)
        print(f"[{tag} {i}/{len(runs)}] {res['strategy']:<17} W={res['window_s']:<5g} "
              f"rate={res['rate_per_s']:<4g} seed={res['seed']} missing={res['missing']} "
              f"stale={res['stale']} gap={res['gap_ms_mean']:.0f}ms ({time.time() - t0:.1f}s)",
              flush=True)
    return pd.DataFrame(raw), pd.DataFrame(per_cycle)


def style(ax):
    ax.grid(axis="y", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)


LINE = {  # совпадающие значения остаются различимыми: крупный закрашенный маркер под полым
    "delete_insert":    dict(color="#c0504d", marker="o", ls="-",  ms=9, zorder=2),
    "max_id":           dict(color="#e3a33b", marker="^", ls="-",  ms=8, zorder=3),
    "proposed_replace": dict(color="#2e6aa8", marker="s", ls="--", ms=6, zorder=4, mfc="white", mew=1.6),
}


def fig_e1(s: pd.DataFrame):
    names = list(s["strategy"])
    x = np.arange(len(names))
    colors = ["#c0504d", "#e3a33b", "#4f81bd", "#2e6aa8"]
    panels = [("gap_ms_mean", "Окно недоступности, мс/цикл"),
              ("missing", "Пропущено строк за прогон"),
              ("stale", "Устаревших строк за прогон"),
              ("cycle_ms_mean", "Длительность цикла, мс")]
    fig, axes = plt.subplots(1, 4, figsize=(14, 4))
    for ax, (m, title) in zip(axes, panels):
        ax.bar(x, s[f"{m}_mean"], yerr=s[f"{m}_ci95"], color=colors, capsize=4)
        ax.set_xticks(x, [LABELS[n] for n in names], fontsize=9)
        ax.set_title(title, fontsize=10)
        tops = s[f"{m}_mean"] + s[f"{m}_ci95"].fillna(0)
        for xi, v, top in zip(x, s[f"{m}_mean"], tops):
            ax.annotate(f"{v:,.0f}".replace(",", " "), (xi, top), ha="center", va="bottom",
                        fontsize=9, xytext=(0, 4), textcoords="offset points")
        ax.set_ylim(0, max(tops.max(), 1) * 1.15)
        style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_e1_comparison.png"), dpi=200)
    plt.close(fig)


def fig_e2(s: pd.DataFrame, cycle_s: float, long_tx_max_s: float):
    fig, ax1 = plt.subplots(figsize=(7.5, 4.2))
    w = s["window_s"]
    ax1.errorbar(w, s["missing_mean"], yerr=[np.minimum(s["missing_ci95"], s["missing_mean"]), s["missing_ci95"]], marker="o", color="#c0504d",
                 label="пропущено строк", capsize=3)
    ax1.errorbar(w, s["stale_mean"], yerr=s["stale_ci95"], marker="s", color="#e3a33b",
                 label="устаревших строк", capsize=3)
    ax1.set_yscale("symlog", linthresh=1)
    ax1.set_ylim(bottom=0)
    ax1.set_xlabel("Перекрытие трейлингового окна W, с")
    ax1.set_ylabel("Строк за прогон (симлог-шкала)")
    ax1.axvline(cycle_s, ls="--", color="grey", lw=1)
    ax1.text(cycle_s, 3e4, " W = Δ (период цикла)", fontsize=8, color="grey")
    ax2 = ax1.twinx()
    ax2.plot(w, s["rows_read_total_mean"] / 1e6, marker="^", color="#4f81bd",
             label="прочитано строк, млн")
    ax2.set_ylabel("Прочитано из источника, млн строк")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, fontsize=8, loc="center right")
    ax1.spines["top"].set_visible(False)
    ax1.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_e2_window.png"), dpi=200)
    plt.close(fig)


def fig_e3(s: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for name in ["delete_insert", "max_id", "proposed_replace"]:
        g = s[s["strategy"] == name]
        lab = LABELS[name].replace("\n", " ")
        axes[0].errorbar(g["rate_per_s"], g["gap_ms_mean_mean"], yerr=g["gap_ms_mean_ci95"],
                         label=lab, capsize=3, **LINE[name])
        axes[1].errorbar(g["rate_per_s"], g["missing_mean"], yerr=g["missing_ci95"],
                         label=lab, capsize=3, **LINE[name])
    axes[0].set_title("Окно недоступности, мс/цикл", fontsize=10)
    axes[1].set_title("Пропущено строк за прогон (1 ч)", fontsize=10)
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xticks([25, 100, 400], ["25", "100", "400"])
        ax.minorticks_off()
        ax.set_xlabel("Интенсивность вставок, транзакций/с")
        ax.legend(fontsize=8)
        style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_e3_load.png"), dpi=200)
    plt.close(fig)


def fig_e4(s: pd.DataFrame):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    p = s[s["strategy"] == "proposed_replace"].sort_values("cycle_s")
    d = s[s["strategy"] == "delete_insert"].sort_values("cycle_s")
    m = p["cycle_s"] / 60
    axes[0].errorbar(m, p["lat_mean_s_mean"] / 60, yerr=p["lat_mean_s_ci95"] / 60, marker="o",
                     color="#2e6aa8", label="средняя", capsize=3)
    axes[0].errorbar(m, p["lat_p95_s_mean"] / 60, yerr=p["lat_p95_s_ci95"] / 60, marker="s",
                     color="#2e6aa8", ls="--", label="95-й перцентиль", capsize=3)
    axes[0].set_title("Задержка видимости изменений, мин\n(одинакова для обоих методов)", fontsize=10)
    axes[1].errorbar(d["cycle_s"] / 60, d["read_amp_mean"], yerr=d["read_amp_ci95"],
                     label="DELETE+INSERT", capsize=3, **LINE["delete_insert"])
    axes[1].errorbar(m, p["read_amp_mean"], yerr=p["read_amp_ci95"],
                     label="предложенный", capsize=3, **LINE["proposed_replace"])
    axes[1].set_title("Коэффициент повторного чтения\n(одинаков для обоих методов)", fontsize=10)
    axes[2].errorbar(d["cycle_s"] / 60, d["proc_s_per_h_mean"], yerr=d["proc_s_per_h_ci95"],
                     label="DELETE+INSERT", capsize=3, **LINE["delete_insert"])
    axes[2].errorbar(m, p["proc_s_per_h_mean"], yerr=p["proc_s_per_h_ci95"],
                     label="предложенный", capsize=3, **LINE["proposed_replace"])
    axes[2].set_title("Время обработки, с на 1 ч данных", fontsize=10)
    for ax in axes:
        ax.set_xlabel("Период цикла Δ, мин")
        ax.set_xticks([5, 15, 30, 60])
        ax.legend(fontsize=8)
        style(ax)
    axes[0].set_ylim(bottom=0)
    axes[1].set_ylim(bottom=0)
    axes[2].set_ylim(bottom=0)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_e4_cycle.png"), dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="короткий прогон для проверки (~1 мин)")
    ap.add_argument("--series", default="e1,e2,e3,e4", help="какие серии запускать, через запятую")
    ap.add_argument("--replot", action="store_true", help="перерисовать графики по results/*_summary.csv без прогонов")
    args = ap.parse_args()
    if args.replot:
        rd = lambda n: pd.read_csv(os.path.join(RES, f"{n}_summary.csv"))
        os.makedirs(FIG, exist_ok=True)
        fig_e1(rd("e1"))
        fig_e2(rd("e2"), 300.0, WorkloadConfig().long_tx_max_s)
        fig_e3(rd("e3"))
        fig_e4(rd("e4"))
        return
    todo = set(args.series.lower().split(","))
    os.makedirs(RES, exist_ok=True)
    os.makedirs(FIG, exist_ok=True)

    duration = 1800.0 if args.quick else 7200.0
    seeds = SEEDS[:2] if args.quick else SEEDS
    base = WorkloadConfig()
    env = environment()
    env["workload"] = base.as_dict()
    env["duration_s"] = duration
    with open(os.path.join(RES, "environment.json"), "w", encoding="utf-8") as f:
        json.dump(env, f, ensure_ascii=False, indent=2)

    def w(seed, **kw):
        return WorkloadConfig(**{**base.as_dict(), "duration_s": duration, "seed": seed, **kw})

    if "e1" in todo:
        e1(w, seeds)
    if "e2" in todo:
        e2(w, seeds, base)
    if "e3" in todo:
        e3(base, seeds, args.quick)
    if "e4" in todo:
        e4(base, seeds, args.quick)
    print("Готово:", RES, FIG)


def e1(w, seeds):
    runs = [(w(sd), RunConfig(st)) for st in LABELS for sd in seeds]
    raw, cyc = series(runs, "E1")
    raw.to_csv(os.path.join(RES, "e1_raw.csv"), index=False)
    cyc.to_csv(os.path.join(RES, "e1_per_cycle.csv"), index=False)
    s1 = summarize(raw, ["strategy"])
    s1["unavailability_share_prod_pct"] = s1["gap_ms_mean_mean"] / (300 * 1000) * 100
    s1["incomplete_reads_share_pct"] = s1["incomplete_reads_mean"] / s1["reads_mean"] * 100
    s1.to_csv(os.path.join(RES, "e1_summary.csv"), index=False)
    fig_e1(s1)


def e2(w, seeds, base):
    windows = [0, 30, 60, 150, 300, 330, 450, 600, 900]
    runs = [(w(sd), RunConfig("proposed_replace", window_s=float(W), reader=False))
            for W in windows for sd in seeds]
    raw2, _ = series(runs, "E2")
    raw2.to_csv(os.path.join(RES, "e2_raw.csv"), index=False)
    s2 = summarize(raw2, ["window_s"])
    s2.to_csv(os.path.join(RES, "e2_summary.csv"), index=False)
    fig_e2(s2, 300.0, base.long_tx_max_s)


def e3(base, seeds, quick):
    rates = [25.0, 100.0, 400.0]
    d3 = 900.0 if quick else 3600.0
    runs = [(WorkloadConfig(**{**base.as_dict(), "duration_s": d3, "seed": sd, "rate_per_s": rt}),
             RunConfig(st)) for rt in rates for st in ["delete_insert", "max_id", "proposed_replace"]
            for sd in seeds]
    raw3, _ = series(runs, "E3")
    raw3.to_csv(os.path.join(RES, "e3_raw.csv"), index=False)
    s3 = summarize(raw3, ["rate_per_s", "strategy"])
    s3.to_csv(os.path.join(RES, "e3_summary.csv"), index=False)
    fig_e3(s3)


def e4(base, seeds, quick):
    cycles = [300.0, 900.0, 1800.0, 3600.0]
    d4 = 3600.0 if quick else 14400.0
    margin = 300.0
    runs = [(WorkloadConfig(**{**base.as_dict(), "duration_s": d4, "seed": sd}),
             RunConfig(st, window_s=dc + margin, cycle_s=dc, track_latency=True))
            for dc in cycles for st in ["delete_insert", "proposed_replace"] for sd in seeds]
    raw4, _ = series(runs, "E4")
    raw4.to_csv(os.path.join(RES, "e4_raw.csv"), index=False)
    s4 = summarize(raw4, ["cycle_s", "strategy"])
    s4.to_csv(os.path.join(RES, "e4_summary.csv"), index=False)
    fig_e4(s4)


if __name__ == "__main__":
    main()
