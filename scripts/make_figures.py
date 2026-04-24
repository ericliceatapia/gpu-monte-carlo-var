#!/usr/bin/env python3
import argparse
import glob
import os
from typing import List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def pick_file(pattern: str) -> str:
    matches = sorted(glob.glob(pattern))
    return matches[0] if matches else ""


def load_summary(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Summary CSV not found: {path}")

    df = pd.read_csv(path)
    required = [
        "backend", "paths", "days", "trial", "seed", "mu", "sigma", "s0",
        "var_5_price", "var_1_price", "mean_terminal", "median_terminal", "std_terminal",
        "runtime_total_s", "runtime_kernel_s", "host_to_device_s", "device_to_host_s",
        "node_name", "timestamp"
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Summary CSV missing required columns: {missing}")

    numeric_cols = [
        "paths", "days", "trial", "seed", "mu", "sigma", "s0", "var_5_price", "var_1_price",
        "mean_terminal", "median_terminal", "std_terminal", "runtime_total_s", "runtime_kernel_s",
        "host_to_device_s", "device_to_host_s"
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["backend", "paths", "trial", "runtime_total_s", "var_5_price"])
    df["paths"] = df["paths"].astype(int)
    df["trial"] = df["trial"].astype(int)
    df["backend"] = df["backend"].astype(str)
    return df


def plot_sample_paths(paths_file: str, out_file: str) -> None:
    if not paths_file or not os.path.exists(paths_file):
        return

    df = pd.read_csv(paths_file)
    if df.empty:
        return

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(10, 6))

    for pid, g in df.groupby("path_id"):
        ax.plot(g["day"], g["price"], alpha=0.15, linewidth=1.0, color="#0f766e")

    day_quantiles = df.groupby("day")["price"].quantile([0.05, 0.5, 0.95]).unstack()
    day_quantiles.columns = ["q05", "q50", "q95"]
    x = day_quantiles.index.values
    ax.fill_between(x, day_quantiles["q05"], day_quantiles["q95"], color="#99f6e4", alpha=0.45, label="5-95% band")
    ax.plot(x, day_quantiles["q50"], color="#134e4a", linewidth=2.2, label="Median sample path")

    ax.set_title("Sample Monte Carlo Paths with Percentile Band")
    ax.set_xlabel("Day")
    ax.set_ylabel("Price")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_file, dpi=180)
    plt.close(fig)


def plot_terminal_distribution(dist_files: List[str], summary_df: pd.DataFrame, out_file: str) -> None:
    if not dist_files:
        return

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(10, 6))

    palette = {"cpu": "#2563eb", "gpu": "#dc2626"}
    for path in dist_files:
        name = os.path.basename(path)
        backend = "cpu" if name.startswith("cpu") else "gpu"
        ddf = pd.read_csv(path)
        if "terminal_price" not in ddf.columns or ddf.empty:
            continue
        sns.kdeplot(
            ddf["terminal_price"],
            ax=ax,
            fill=False,
            linewidth=2,
            color=palette[backend],
            label=f"{backend.upper()} KDE"
        )

        n_val = int(name.split("_N")[1].split("_")[0]) if "_N" in name else None
        t_val = int(name.split("trial")[1].split(".")[0]) if "trial" in name else None
        if n_val is not None and t_val is not None:
            row = summary_df[(summary_df["backend"] == backend) & (summary_df["paths"] == n_val) & (summary_df["trial"] == t_val)]
            if not row.empty:
                var5 = row.iloc[0]["var_5_price"]
                var1 = row.iloc[0]["var_1_price"]
                ax.axvline(var5, color=palette[backend], linestyle="--", alpha=0.8)
                ax.axvline(var1, color=palette[backend], linestyle=":", alpha=0.8)

    ax.set_title("Terminal Price Distribution with VaR Markers")
    ax.set_xlabel("Terminal Price")
    ax.set_ylabel("Density")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_file, dpi=180)
    plt.close(fig)


def plot_runtime_scaling(summary_df: pd.DataFrame, out_file: str) -> None:
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(10, 6))

    grouped = (
        summary_df.groupby(["backend", "paths"], as_index=False)
        .agg(runtime_mean=("runtime_total_s", "mean"), runtime_std=("runtime_total_s", "std"))
        .sort_values(["backend", "paths"])
    )
    grouped["runtime_std"] = grouped["runtime_std"].fillna(0.0)

    palette = {"cpu": "#2563eb", "gpu": "#dc2626"}
    for backend, g in grouped.groupby("backend"):
        ax.errorbar(
            g["paths"],
            g["runtime_mean"],
            yerr=g["runtime_std"],
            marker="o",
            linewidth=2,
            capsize=4,
            label=backend.upper(),
            color=palette.get(backend, None),
        )

    ax.set_xscale("log")
    ax.set_title("Runtime Scaling vs Number of Paths")
    ax.set_xlabel("Paths (log scale)")
    ax.set_ylabel("Total Runtime (s)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_file, dpi=180)
    plt.close(fig)


def plot_speedup(summary_df: pd.DataFrame, out_file: str) -> None:
    cpu = summary_df[summary_df["backend"] == "cpu"][["paths", "trial", "runtime_total_s"]].rename(columns={"runtime_total_s": "cpu_time"})
    gpu = summary_df[summary_df["backend"] == "gpu"][ ["paths", "trial", "runtime_total_s"]].rename(columns={"runtime_total_s": "gpu_time"})
    merged = pd.merge(cpu, gpu, on=["paths", "trial"], how="inner")
    if merged.empty:
        return

    merged["speedup"] = merged["cpu_time"] / merged["gpu_time"]
    grouped = merged.groupby("paths", as_index=False).agg(speedup_mean=("speedup", "mean"), speedup_std=("speedup", "std")).sort_values("paths")
    grouped["speedup_std"] = grouped["speedup_std"].fillna(0.0)

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.errorbar(grouped["paths"], grouped["speedup_mean"], yerr=grouped["speedup_std"], marker="o", linewidth=2, capsize=4, color="#7c3aed")
    ax.set_xscale("log")
    ax.set_title("CPU/GPU Speedup vs Number of Paths")
    ax.set_xlabel("Paths (log scale)")
    ax.set_ylabel("Speedup (CPU time / GPU time)")
    fig.tight_layout()
    fig.savefig(out_file, dpi=180)
    plt.close(fig)


def plot_var_stability(summary_df: pd.DataFrame, out_file: str) -> None:
    grouped = (
        summary_df.groupby(["backend", "paths"], as_index=False)
        .agg(var5_mean=("var_5_price", "mean"), var5_std=("var_5_price", "std"))
        .sort_values(["backend", "paths"])
    )
    grouped["var5_std"] = grouped["var5_std"].fillna(0.0)

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(10, 6))
    palette = {"cpu": "#2563eb", "gpu": "#dc2626"}

    for backend, g in grouped.groupby("backend"):
        ax.errorbar(
            g["paths"],
            g["var5_mean"],
            yerr=g["var5_std"],
            marker="o",
            linewidth=2,
            capsize=4,
            label=backend.upper(),
            color=palette.get(backend, None),
        )

    ax.set_xscale("log")
    ax.set_title("5% VaR Stability Across Trials")
    ax.set_xlabel("Paths (log scale)")
    ax.set_ylabel("5% VaR Price")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_file, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Monte Carlo project figures from sweep outputs.")
    parser.add_argument("--summary-csv", default="results/runs_summary.csv")
    parser.add_argument("--dist-dir", default="results/distributions")
    parser.add_argument("--paths-dir", default="results/paths")
    parser.add_argument("--figures-dir", default="figures")
    args = parser.parse_args()

    ensure_dir(args.figures_dir)
    summary_df = load_summary(args.summary_csv)

    sample_paths_file = pick_file(os.path.join(args.paths_dir, "cpu_paths_sample_*.csv"))
    if not sample_paths_file:
        sample_paths_file = pick_file(os.path.join(args.paths_dir, "gpu_paths_sample_*.csv"))

    plot_sample_paths(sample_paths_file, os.path.join(args.figures_dir, "01_sample_paths_fanchart.png"))

    max_paths = int(summary_df["paths"].max())
    dist_candidates = [
        os.path.join(args.dist_dir, f"cpu_N{max_paths}_trial1.csv"),
        os.path.join(args.dist_dir, f"gpu_N{max_paths}_trial1.csv"),
    ]
    dist_files = [p for p in dist_candidates if os.path.exists(p)]
    plot_terminal_distribution(dist_files, summary_df, os.path.join(args.figures_dir, "02_terminal_distribution_var.png"))

    plot_runtime_scaling(summary_df, os.path.join(args.figures_dir, "03_runtime_scaling.png"))
    plot_speedup(summary_df, os.path.join(args.figures_dir, "04_speedup_scaling.png"))
    plot_var_stability(summary_df, os.path.join(args.figures_dir, "05_var_stability_errorbars.png"))


if __name__ == "__main__":
    main()
