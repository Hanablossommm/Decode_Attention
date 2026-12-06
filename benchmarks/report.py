"""Make figures from benchmark CSV, Nsight Systems SQLite, and Nsight Compute CSV."""
import argparse
import csv
import json
import sqlite3
from html import escape
from pathlib import Path

METRICS = (
    ("dram__throughput.avg.pct_of_peak_sustained_elapsed", "DRAM throughput"),
    ("sm__throughput.avg.pct_of_peak_sustained_elapsed", "SM throughput"),
    ("sm__warps_active.avg.pct_of_peak_sustained_active", "Achieved occupancy"),
)


def metadata_caption(root, name):
    path = root / f"{name}.json"
    if not path.exists():
        return ""
    data = json.loads(path.read_text(encoding="utf-8"))
    env, args = data["environment"], data["arguments"]
    fields = [str(env["gpu"]),
              f'{args["dtype"]} · Hq/Hkv={args["heads"]}/{args["kv_heads"]} · '
              f'D={args["dim"]} · page={args["page"]}']
    if data.get("recorded_utc"):
        fields.insert(1, f'{data["recorded_utc"][:10]} UTC')
    if name != "benchmark":
        fields.append(f'B={args["batches"][0]} · L={args["lengths"][0]} · '
                      f'{args["profile_iters"]} eager calls/backend')
    return " · ".join(fields)


def benchmark_table(root, rows):
    columns = (("batch", "Batch"), ("context", "KV tokens"), ("backend", "Backend"),
               ("p50_us", "p50 (µs)"), ("p95_us", "p95 (µs)"),
               ("effective_gbps", "Effective GB/s"),
               ("effective_util_pct", "Effective / peak (%)"), ("status", "Status"))
    header = "".join(f'<th scope="col">{label}</th>' for _, label in columns)
    body = []
    for row in rows:
        cells = []
        for key, _ in columns:
            value = row.get(key) or "—"
            if key in {"p50_us", "p95_us", "effective_gbps", "effective_util_pct"} and value != "—":
                value = f"{float(value):,.2f}"
            if key == "status" and row.get("error"):
                value = row["error"]
            cells.append(f"<td>{escape(value)}</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    caption = escape(metadata_caption(root, "benchmark"))
    peak = escape(rows[0]["peak_gbps"])
    (root / "benchmark.html").write_text(f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Single-token decode benchmark</title>
<style>
body {{ margin: 2rem auto; max-width: 75rem; padding: 0 1rem; font: 16px system-ui; color: #182422; }}
table {{ width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; }}
td, th {{ text-align: left; border-bottom: 1px solid #ccd6d3; padding: .55em .7em; }}
th {{ color: #fff; background: #19594f; }}
td:nth-child(n+4):nth-child(-n+7) {{ text-align: right; }}
</style>
<h1>Single-token decode benchmark</h1>
<p>{caption}</p>
<p>CUDA Graph latency per call. Effective bandwidth uses logical Q/K/V/O bytes and p50.
Utilization is relative to the supplied board peak of {peak} GB/s.</p>
<p><a href="benchmark.csv">CSV</a> · <a href="benchmark.json">Run metadata</a></p>
<table><thead><tr>{header}</tr></thead><tbody>{''.join(body)}</tbody></table>
</html>
""", encoding="utf-8")


def benchmark_figure(root, plt):
    with (root / "benchmark.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("Benchmark contains no rows")
    benchmark_table(root, rows)
    if not any(row["status"] == "ok" for row in rows):
        raise ValueError("Benchmark contains no successful measurements")
    groups = sorted({(int(row["batch"]), row["dtype"], row["heads"], row["kv_heads"],
                      row["dim"], row["page"]) for row in rows})
    names = sorted({row["backend"] for row in rows})
    fig, axes = plt.subplots(len(groups), 3, squeeze=False, figsize=(13, len(groups) * 3))
    fields = (("p50_us", "p50 latency (µs)"), ("effective_gbps", "Effective GB/s"),
              ("effective_util_pct", "Effective bandwidth / peak (%)"))
    for group, row_axes in zip(groups, axes):
        matching = [row for row in rows if
                    (int(row["batch"]), row["dtype"], row["heads"], row["kv_heads"],
                     row["dim"], row["page"]) == group and row["status"] == "ok"]
        for axis, (column, ylabel) in zip(row_axes, fields):
            for name in names:
                series = sorted((int(row["context"]), float(row[column]))
                                for row in matching if row["backend"] == name)
                if series:
                    axis.plot(*zip(*series), marker="o", label=name)
            axis.set(xlabel="KV tokens", ylabel=ylabel, xscale="log",
                     title=f"B={group[0]}  {group[1]}  H={group[2]}/{group[3]}  D={group[4]}")
            axis.grid(alpha=0.25)
            if axis.lines:
                axis.legend(fontsize="small")
    failures = sum(row["status"] != "ok" for row in rows)
    fig.suptitle(f"Single-token decode benchmark · {failures} failed rows\n"
                 + metadata_caption(root, "benchmark"))
    fig.tight_layout()
    fig.savefig(root / "benchmark.svg")
    plt.close(fig)


def timeline_rows(database):
    with sqlite3.connect(database.as_uri() + "?mode=ro", uri=True) as connection:
        ranges = connection.execute("""
            SELECT n.start, n.end, COALESCE(n.text, s.value)
            FROM NVTX_EVENTS n LEFT JOIN StringIds s ON s.id = n.textId
            WHERE n.end > n.start AND COALESCE(n.text, s.value) LIKE 'decode/%'
            ORDER BY n.start
        """).fetchall()
        kernels = connection.execute("""
            SELECT k.start, k.end, s.value
            FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id = k.shortName
            ORDER BY k.start
        """).fetchall()
    if not ranges or not kernels:
        raise ValueError("Nsight Systems trace has no decode NVTX ranges or CUDA kernels")
    return ranges, kernels


def systems_figure(root, plt):
    ranges, kernels = timeline_rows((root / "systems.sqlite").resolve())
    fig, axes = plt.subplots(len(ranges), 1, squeeze=False, sharex=True,
                             figsize=(12, 2.5 * len(ranges)))
    fig.suptitle("Nsight Systems · CUDA kernel timeline\n" + metadata_caption(root, "systems"))
    for axis, (begin, end, label) in zip(axes[:, 0], ranges):
        axis.broken_barh([(0, (end - begin) / 1000)], (1.1, 0.45), facecolors="#a4c6e7")
        selected = [kernel for kernel in kernels if begin <= kernel[0] <= kernel[1] <= end]
        if not selected:
            raise ValueError(f"No CUDA kernels found inside {label}")
        for start, stop, name in selected:
            axis.broken_barh([((start - begin) / 1000, (stop - start) / 1000)],
                             (0.15, 0.55), facecolors="#1c7465")
        first_names = list(dict.fromkeys(kernel[2] for kernel in selected))
        caption = ", ".join(name.split("<")[0] for name in first_names)[:120]
        kernel_us = sum(stop - start for start, stop, _ in selected) / 1000
        axis.set(title=f"{label} · {len(selected)} launches · {kernel_us:.2f} µs summed CUDA time\n{caption}",
                 yticks=[0.42, 1.32],
                 yticklabels=["CUDA", "NVTX"], ylim=(0, 1.8))
    axes[-1, 0].set_xlabel("µs since each NVTX range start")
    fig.tight_layout()
    fig.savefig(root / "systems-timeline.svg")
    plt.close(fig)


def compute_rows(file):
    with file.open(newline="") as stream:
        records = list(csv.reader(stream))
    metric_names = {name for name, _ in METRICS}
    header_index = next((i for i, row in enumerate(records)
                         if "Kernel Name" in row and
                         ("Metric Name" in row or metric_names.intersection(row))), None)
    if header_index is None:
        raise ValueError("Nsight Compute CSV has no supported metric header")
    header = records[header_index]
    values = {}
    for raw in records[header_index + 1:]:
        if len(raw) != len(header):
            continue
        row = dict(zip(header, raw))
        kernel = row["Kernel Name"]
        if not kernel or kernel == "Kernel Name":
            continue
        for metric in metric_names:
            value = row.get("Metric Value") if row.get("Metric Name") == metric else row.get(metric)
            if value:
                try:
                    number = float(value.replace(",", "").strip().rstrip("%"))
                except ValueError:
                    continue
                values[(row.get("ID", "?"), kernel, metric)] = number
    if not values:
        raise ValueError("Nsight Compute CSV contained no numeric metrics")
    return values


def compute_figure(root, plt):
    values = compute_rows(root / "compute.csv")
    launches = list(dict.fromkeys((launch, kernel) for launch, kernel, _ in values))
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    fig.suptitle("Nsight Compute · Triton kernel hardware counters\n" + metadata_caption(root, "compute"))
    labels = [f"{launch} {kernel.split('<')[0].split('(')[0]}" for launch, kernel in launches]
    for i, (axis, (metric, title)) in enumerate(zip(axes, METRICS)):
        data = [(j, values[(*key, metric)]) for j, key in enumerate(launches)
                if (*key, metric) in values]
        if data:
            axis.barh(*zip(*data), color="#1c7465")
        else:
            axis.text(0.5, 0.5, "Unavailable", transform=axis.transAxes, ha="center")
        axis.set(title=title, xlabel="%", yticks=range(len(labels)),
                 yticklabels=labels if i == 0 else [""] * len(labels), xlim=(0, 105))
        axis.invert_yaxis()
    fig.tight_layout()
    fig.savefig(root / "compute-metrics.svg")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("benchmark", "systems", "compute"))
    parser.add_argument("--out", type=Path, default=Path("results/generated"))
    args = parser.parse_args()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    {"benchmark": benchmark_figure, "systems": systems_figure, "compute": compute_figure}[
        args.kind](args.out, plt)


if __name__ == "__main__":
    main()
