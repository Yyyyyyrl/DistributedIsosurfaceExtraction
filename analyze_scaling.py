#!/usr/bin/env python3
import argparse
import csv
import pathlib
import statistics
from collections import defaultdict


PHASES = [
    "scalar_sampling",
    "scalar_halo",
    "qef_interior",
    "qef_boundary",
    "vertex_exchange",
    "face_generation",
    "total",
]


def load_rows(paths):
    rows = []
    for path in paths:
        with open(path, newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                row["nx"] = int(row["nx"])
                row["ny"] = int(row["ny"])
                row["nz"] = int(row["nz"])
                row["ranks"] = int(row["ranks"])
                row["bytes_moved"] = int(row["bytes_moved"])
                row["comm_ops"] = int(row["comm_ops"])
                row["active_cells"] = int(row["active_cells"])
                row["fallback_cells"] = int(row["fallback_cells"])
                row["triangles"] = int(row["triangles"])
                row["validation_ok"] = int(row["validation_ok"])
                for phase in PHASES:
                    row[f"{phase}_mean"] = float(row[f"{phase}_mean"])
                rows.append(row)
    return rows


def median(values):
    return statistics.median(values)


def aggregate(rows):
    groups = defaultdict(list)
    for row in rows:
        key = (row["nx"], row["field"], row["comm"], row["ranks"])
        groups[key].append(row)

    summaries = []
    for (n, field, comm, ranks), items in sorted(groups.items()):
        out = {
            "nx": n,
            "field": field,
            "comm": comm,
            "ranks": ranks,
            "repeats": len(items),
            "validation_ok": min(item["validation_ok"] for item in items),
            "bytes_moved": int(median(item["bytes_moved"] for item in items)),
            "comm_ops": int(median(item["comm_ops"] for item in items)),
            "active_cells": int(median(item["active_cells"] for item in items)),
            "triangles": int(median(item["triangles"] for item in items)),
        }
        for phase in PHASES:
            out[f"{phase}_median"] = median(item[f"{phase}_mean"] for item in items)
        summaries.append(out)

    baseline = {
        (item["nx"], item["field"], item["comm"]): item["total_median"]
        for item in summaries
        if item["ranks"] == 1
    }
    for item in summaries:
        base = baseline[(item["nx"], item["field"], item["comm"])]
        item["speedup_vs_1_rank"] = base / item["total_median"]

    by_same_case = {(item["nx"], item["field"], item["ranks"], item["comm"]): item for item in summaries}
    for item in summaries:
        if item["comm"] == "rma":
            isend = by_same_case.get((item["nx"], item["field"], item["ranks"], "isend"))
            item["rma_over_isend_total"] = item["total_median"] / isend["total_median"] if isend else None
        else:
            item["rma_over_isend_total"] = None
    return summaries


def write_summary_csv(path, summaries):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "nx",
        "field",
        "comm",
        "ranks",
        "repeats",
        "validation_ok",
        "total_median",
        "speedup_vs_1_rank",
        "scalar_halo_median",
        "vertex_exchange_median",
        "qef_interior_median",
        "qef_boundary_median",
        "face_generation_median",
        "bytes_moved",
        "comm_ops",
        "active_cells",
        "triangles",
        "rma_over_isend_total",
    ]
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in summaries:
            writer.writerow({field: row.get(field, "") for field in fields})


def fmt(value):
    if value is None:
        return ""
    if isinstance(value, int):
        return str(value)
    return f"{value:.6g}"


def write_markdown(path, summaries, input_paths):
    path.parent.mkdir(parents=True, exist_ok=True)
    all_ok = all(item["validation_ok"] == 1 for item in summaries)
    total_runs = sum(item["repeats"] for item in summaries)
    n_values = sorted({item["nx"] for item in summaries})
    fields = sorted({item["field"] for item in summaries})

    lines = [
        "# Scaling Evaluation Summary",
        "",
        f"Input metrics: {', '.join(str(p) for p in input_paths)}",
        f"Total measured MPI runs: {total_runs}",
        f"Grid sizes: {', '.join(str(n) + '^3' for n in n_values)}",
        f"Fields: {', '.join(fields)}",
        f"All validation flags passed: {'yes' if all_ok else 'no'}",
        "",
        "Note: this macOS OpenMPI setup required `mpirun --mca btl self,tcp` to avoid a shared-memory transport crash in `MPI_Win_create`. The RMA timings therefore reflect TCP/self transport on one laptop, not a low-latency cluster fabric.",
        "",
    ]

    for n in n_values:
        lines.extend([f"## {n}^3 Median Total Runtime", ""])
        lines.append("| field | comm | ranks | total_s | speedup_vs_1_rank | scalar_halo_s | vertex_exchange_s | bytes_moved | comm_ops | triangles |")
        lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for item in [s for s in summaries if s["nx"] == n]:
            lines.append(
                "| {field} | {comm} | {ranks} | {total} | {speedup} | {halo} | {vertex} | {bytes} | {ops} | {tris} |".format(
                    field=item["field"],
                    comm=item["comm"],
                    ranks=item["ranks"],
                    total=fmt(item["total_median"]),
                    speedup=fmt(item["speedup_vs_1_rank"]),
                    halo=fmt(item["scalar_halo_median"]),
                    vertex=fmt(item["vertex_exchange_median"]),
                    bytes=item["bytes_moved"],
                    ops=item["comm_ops"],
                    tris=item["triangles"],
                )
            )
        lines.append("")

    lines.extend(["## RMA Versus Isend", ""])
    lines.append("| nx | field | ranks | rma_total / isend_total |")
    lines.append("| ---: | --- | ---: | ---: |")
    for item in summaries:
        if item["comm"] == "rma":
            lines.append(f"| {item['nx']} | {item['field']} | {item['ranks']} | {fmt(item['rma_over_isend_total'])} |")
    lines.append("")
    lines.append("Interpretation: values above 1.0 mean RMA was slower than the nonblocking packed exchange for that case.")
    lines.append("")

    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description="Aggregate dc_mpi scaling CSV files.")
    parser.add_argument("metrics", nargs="+", type=pathlib.Path)
    parser.add_argument("--summary-csv", type=pathlib.Path, default=pathlib.Path("output/metrics/scaling_summary.csv"))
    parser.add_argument("--markdown", type=pathlib.Path, default=pathlib.Path("output/metrics/evaluation_summary.md"))
    args = parser.parse_args()

    rows = load_rows(args.metrics)
    summaries = aggregate(rows)
    write_summary_csv(args.summary_csv, summaries)
    write_markdown(args.markdown, summaries, args.metrics)
    print(f"wrote {args.summary_csv}")
    print(f"wrote {args.markdown}")


if __name__ == "__main__":
    main()
