#!/usr/bin/env python3
import argparse
import csv
import os
import pathlib
from collections import defaultdict

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib.pyplot as plt


def load_rows(path):
    rows = []
    with open(path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            row["nx"] = int(row["nx"])
            row["ranks"] = int(row["ranks"])
            row["total_median"] = float(row["total_median"])
            row["scalar_halo_median"] = float(row["scalar_halo_median"])
            row["vertex_exchange_median"] = float(row["vertex_exchange_median"])
            row["qef_interior_median"] = float(row["qef_interior_median"])
            row["qef_boundary_median"] = float(row["qef_boundary_median"])
            row["face_generation_median"] = float(row["face_generation_median"])
            ratio = row.get("rma_over_isend_total", "")
            row["rma_over_isend_total"] = float(ratio) if ratio else None
            rows.append(row)
    return rows


def plot_total(rows, out_dir):
    fields = sorted({row["field"] for row in rows})
    for n in sorted({row["nx"] for row in rows}):
        ranks_for_n = sorted({row["ranks"] for row in rows if row["nx"] == n})
        fig, axes = plt.subplots(1, len(fields), figsize=(13, 3.6), sharey=True)
        if len(fields) == 1:
            axes = [axes]
        for ax, field in zip(axes, fields):
            for comm, marker in [("isend", "o"), ("rma", "s")]:
                values = sorted(
                    [row for row in rows if row["nx"] == n and row["field"] == field and row["comm"] == comm],
                    key=lambda row: row["ranks"],
                )
                ax.plot(
                    [row["ranks"] for row in values],
                    [row["total_median"] for row in values],
                    marker=marker,
                    label=comm,
                )
            ax.set_title(field)
            ax.set_xlabel("MPI ranks")
            ax.set_xticks(ranks_for_n)
            ax.grid(True, alpha=0.3)
        axes[0].set_ylabel("median total runtime (s)")
        axes[-1].legend()
        fig.suptitle(f"Strong scaling total runtime, {n}^3")
        fig.tight_layout()
        fig.savefig(out_dir / f"scaling_total_{n}.png", dpi=180)
        plt.close(fig)


def plot_rma_ratio(rows, out_dir):
    ratio_rows = [row for row in rows if row["comm"] == "rma" and row["rma_over_isend_total"] is not None]
    fields = sorted({row["field"] for row in ratio_rows})
    for n in sorted({row["nx"] for row in ratio_rows}):
        ranks = sorted({row["ranks"] for row in ratio_rows if row["nx"] == n})
        fig, ax = plt.subplots(figsize=(7, 4))
        width = 0.22
        offsets = {field: (i - (len(fields) - 1) / 2) * width for i, field in enumerate(fields)}
        for field in fields:
            values_by_rank = {
                row["ranks"]: row["rma_over_isend_total"]
                for row in ratio_rows
                if row["nx"] == n and row["field"] == field
            }
            ax.bar(
                [rank + offsets[field] for rank in ranks],
                [values_by_rank[rank] for rank in ranks],
                width=width,
                label=field,
            )
        ax.axhline(1.0, color="black", linewidth=1)
        ax.set_xticks(ranks)
        ax.set_xlabel("MPI ranks")
        ax.set_ylabel("RMA total / Isend total")
        ax.set_title(f"Communication-mode runtime ratio, {n}^3")
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / f"rma_vs_isend_ratio_{n}.png", dpi=180)
        plt.close(fig)


def plot_phase_breakdown(rows, out_dir):
    phases = [
        ("qef_interior_median", "QEF interior"),
        ("qef_boundary_median", "QEF boundary"),
        ("scalar_halo_median", "scalar halo"),
        ("vertex_exchange_median", "vertex exchange"),
        ("face_generation_median", "faces"),
    ]
    for n in sorted({row["nx"] for row in rows if row["field"] == "sphere"}):
        chosen = [
            row
            for row in rows
            if row["nx"] == n and row["field"] == "sphere"
        ]
        chosen = sorted(chosen, key=lambda row: (row["comm"], row["ranks"]))
        labels = [f"{row['comm']}\n{row['ranks']}r" for row in chosen]

        fig, ax = plt.subplots(figsize=(10, 4.8))
        bottoms = [0.0] * len(chosen)
        for key, label in phases:
            values = [row[key] for row in chosen]
            ax.bar(labels, values, bottom=bottoms, label=label)
            bottoms = [a + b for a, b in zip(bottoms, values)]
        ax.set_ylabel("median phase time (s)")
        ax.set_title(f"Phase breakdown, sphere {n}^3")
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(ncols=2)
        fig.tight_layout()
        fig.savefig(out_dir / f"phase_breakdown_sphere_{n}.png", dpi=180)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Plot scaling figures from scaling_summary.csv.")
    parser.add_argument("--summary", type=pathlib.Path, default=pathlib.Path("output/metrics/scaling_summary.csv"))
    parser.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("output/figures"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = load_rows(args.summary)
    plot_total(rows, args.out_dir)
    plot_rma_ratio(rows, args.out_dir)
    plot_phase_breakdown(rows, args.out_dir)
    print(f"wrote figures under {args.out_dir}")


if __name__ == "__main__":
    main()
