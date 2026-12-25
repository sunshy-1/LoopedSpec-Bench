"""Build both tables directly from the current evaluation."""

import csv
from dataclasses import dataclass
from html import escape
from io import StringIO
from itertools import groupby
from statistics import fmean, geometric_mean


@dataclass(frozen=True)
class Row:
    model: str
    batch: int
    temperature: int
    method: str
    values: tuple


def make_rows(model, batch, temperature, measurements):
    groups = list(measurements.values())
    methods = list(groups[0])
    if "AR" not in methods or any(group.keys() != groups[0].keys() for group in groups):
        raise ValueError("Incomplete method comparison")
    for method in methods:
        values = tuple(group[method].result(group["AR"]) for group in groups)
        speeds, lengths = zip(*values)
        mean = (geometric_mean(speeds), fmean(lengths))
        yield Row(model, batch, temperature, method, (*values, mean))


def csv_table(rows, columns):
    stream = StringIO(newline="")
    writer = csv.writer(stream)
    header = ["Model", "Batch Size", "Temperature", "Method"]
    for name in columns:
        header.extend(
            [
                f"{name} Speedup",
                "Mean Acceptance Length" if name == "Mean" else f"{name} Mean Acceptance Length",
            ]
        )
    writer.writerow(header)
    for row in rows:
        metrics = [f"{value:.2f}" for pair in row.values for value in pair]
        writer.writerow([row.model, row.batch, row.temperature, row.method, *metrics])
    return stream.getvalue()


TITLES = {1: "Single-Request Decoding", 2: "Continuous Batching"}
STYLE = """
*{box-sizing:border-box}
body{background:#f5f7fa;color:#192c40;font:15px/1.45 system-ui,sans-serif;margin:0}
main{max-width:1220px;margin:auto;padding:32px 20px}
header,nav{display:flex;align-items:center;flex-wrap:wrap;gap:14px}
header{justify-content:space-between;border-bottom:1px solid #cbd5df;padding-bottom:14px}
h1,h2{font:700 29px/1.25 Georgia,serif;margin:0}
h2{font-size:23px;scroll-margin-top:20px;margin:34px 0 12px}
nav a{color:#135486;text-decoration:underline;text-underline-offset:3px}
p{color:#43556b;margin:12px 0 20px}
section{background:white;border:1px solid #dce3e9;border-radius:9px;margin-bottom:22px;overflow:auto}
h3{font-size:16px;margin:14px 15px}
table{width:100%;border-collapse:separate;border-spacing:0;font-variant-numeric:tabular-nums;white-space:nowrap}
th,td{padding:7px 10px;text-align:right;border-bottom:1px solid #e5eaf0}
thead th{text-align:center;background:#edf3f8;font-size:13px}
tbody th,thead th[rowspan]{text-align:left}
tbody th{position:sticky;left:0;background:white}
td:nth-child(odd){color:#426989}
tbody tr:last-child>*{border-bottom:none}
td:nth-last-child(-n+2),thead th[colspan]:last-child{border-left:1px solid #c4d0db}
td:last-child{border-left:0}
tbody tr:hover>*{background:#f4f8fb}
.best,.second{padding:1px 4px;border-radius:2px;color:#192c40}
.best{background:#fbe1df;font-weight:bold}
.second{background:#e1f2e5;text-decoration:underline;text-underline-offset:2px}
@media print{section{break-inside:avoid;overflow:visible}main{padding:0}body{background:white}table{font-size:10px}th,td{padding:3px}nav{display:none}}
"""


def panel(rows, columns):
    first = rows[0]
    policy = "Greedy Decoding" if first.temperature == 0 else "Sampling-Based Decoding"
    heading = f"{escape(first.model)} &nbsp;·&nbsp; B = {first.batch} &nbsp;·&nbsp; {policy} (T = {first.temperature})"
    parts = [f"<section><h3>{heading}</h3><table><thead><tr><th rowspan='2'>Method</th>"]
    parts += [f"<th colspan='2'>{escape(name)}</th>" for name in columns]
    parts += ["</tr><tr>", "<th>Speedup</th><th>Length</th>" * len(columns), "</tr></thead><tbody>"]
    ranks = [
        sorted({round(row.values[i][0], 2) for row in rows}, reverse=True)[:2]
        for i in range(len(columns))
    ]
    for row in rows:
        parts.append(f"<tr><th scope='row'>{escape(row.method)}</th>")
        for (speed, length), leaders in zip(row.values, ranks, strict=True):
            text = f"{speed:.2f}×"
            if len(rows) > 1 and round(speed, 2) in leaders:
                rank = ("best", "second")[leaders.index(round(speed, 2))]
                text = f'<span class="{rank}">{text}</span>'
            parts.append(f"<td>{text}</td><td>{length:.2f}</td>")
        parts.append("</tr>")
    return "".join(parts) + "</tbody></table></section>"


def html_report(tables, columns, completed, total):
    header = "LoopedSpec-Bench"
    status = "Complete" if completed == total else f"In progress · {completed} of {total} measurements"
    parts = [
        '<!doctype html><html lang="en"><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f"<title>{header}</title><style>{STYLE}</style><main><header><h1>{header}</h1><nav>",
    ]
    for number, rows in tables.items():
        if rows:
            parts.append(
                f'<a href="#table{number}">Table {number}</a><a href="table{number}.csv">CSV {number}</a>'
            )
    parts.append(
        f"</nav></header><p>{status} &nbsp;·&nbsp; Speedup over AR and mean acceptance length in tokens. "
        '<span class="best">Best</span> and <span class="second">second-best</span> speedups are highlighted.</p>'
    )
    for number, rows in tables.items():
        if not rows:
            continue
        parts.append(f'<h2 id="table{number}">Table {number}. {TITLES[number]}</h2>')
        for _, group in groupby(rows, key=lambda row: (row.batch, row.temperature, row.model)):
            parts.append(panel(list(group), columns))
    return "\n".join(parts) + "</main></html>\n"


def write_tables(root, tasks, tables, number, completed, total):
    columns = [*tasks, "Mean"]
    outputs = {
        f"table{number}.csv": csv_table(tables[number], columns),
        "tables.html": html_report(tables, columns, completed, total),
    }
    for filename, content in outputs.items():
        path = root / filename
        tmp = path.with_suffix(".tmp")
        tmp.write_text(content, encoding="utf-8", newline="")
        tmp.replace(path)
