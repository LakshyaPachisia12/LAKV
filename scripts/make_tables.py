"""Build the paper's tables and figures from the result files. Nothing is typed by hand.

  python scripts/make_tables.py                      # reads results/matrix and results/grids, writes results/paper
  python scripts/make_tables.py --n_boot 10000       # slower, tighter bootstrap

Reads
  results/matrix/<cell>/<arm>.jsonl   one row per question: arm, qid, params, correct, hit_limit_agent0/1/2
  results/grids/<name>.jsonl          one row per grid point: params, question_ids, correct (list)

Writes to results/paper/
  table_<layout>_<view>.tex           one main table per layout and limit-hit view (wrong / excluded)
  c1_dose_*.png/.pdf, c2_need_*.png/.pdf
  all_results.csv                     every number behind the tables and figures

All statistics come from harness/stats.py (exact McNemar, bootstrap CIs, Holm, cluster bootstrap).
A question that could not be scored (correct is null) is left out everywhere.
"""
import argparse
import csv
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from harness.clusters import clusters_for  # noqa: E402
from harness.stats import (bootstrap_accuracy_ci, cluster_bootstrap_accuracy_ci,  # noqa: E402
                           compare_arms, holm_adjust)

VIEWS = ("wrong", "excluded")
VIEW_TITLES = {"wrong": "limit hits counted as wrong", "excluded": "limit hits excluded"}
LAYOUT_ORDER = ("chain", "fanin", "delegation")
ARM_ORDER = ("real", "real@text", "none", "wrong", "wrong@text", "zeroed", "random")
LIMIT_KEYS = ("hit_limit_agent0", "hit_limit_agent1", "hit_limit_agent2")
CSV_COLUMNS = ["source", "table", "cell", "model", "dataset", "variant", "arm", "setting", "view", "n", "accuracy",
               "ci_low", "ci_high", "cluster_ci_low", "cluster_ci_high", "limit_hits", "n_pairs", "real_only",
               "arm_only", "diff_vs_real", "diff_ci_low", "diff_ci_high", "p_exact", "p_holm", "holm_family"]


# ── reading ─────────────────────────────────────────────────────────────────────────────────────────────────────

def read_jsonl(path):
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_cells(matrix_dir):
    """{cell_id: {arm: [rows]}} from results/matrix. The arm name is read from the rows, not from the file name."""
    cells = {}
    for path in sorted(glob.glob(os.path.join(matrix_dir, "*", "*.jsonl"))):
        rows = read_jsonl(path)
        if not rows:
            continue
        cell_id = os.path.basename(os.path.dirname(path))
        cells.setdefault(cell_id, {})[rows[0]["arm"]] = rows
    return cells


def cell_info(cell_id, arm_rows):
    """Layout, model, dataset and a variant tag (thinking, content-matched) of a cell, from its rows' params."""
    first_rows = next(iter(arm_rows.values()))
    params = first_rows[0]["params"]
    tags = []
    if params.get("thinking"):
        tags.append("thinking")
    if params.get("content_matched"):
        tags.append("content-matched")
    if cell_id.startswith("b5_"):
        tags.append("B5 isolation")
    return {"cell": cell_id, "layout": params["layout"], "model": params["model"].split("/")[-1],
            "dataset": params["dataset"], "variant": ", ".join(tags)}


def hit_any_limit(row):
    return any(row.get(key) for key in LIMIT_KEYS)


def scored_outcomes(rows):
    """(outcomes {qid: 0/1}, timeouts {qid}) over the questions that could be scored."""
    outcomes = {}
    timeouts = set()
    for row in rows:
        if row["correct"] is None:
            continue
        outcomes[row["qid"]] = int(row["correct"])
        if hit_any_limit(row):
            timeouts.add(row["qid"])
    return outcomes, timeouts


def view_outcomes(outcomes, timeouts, view):
    """The arm's own outcomes under one view: limit hits scored 0 ('wrong'), or left out ('excluded')."""
    if view == "wrong":
        return {q: (0 if q in timeouts else v) for q, v in outcomes.items()}
    if view == "excluded":
        return {q: v for q, v in outcomes.items() if q not in timeouts}
    raise ValueError(f"unknown view {view!r}")


# ── one cell's records ──────────────────────────────────────────────────────────────────────────────────────────

def order_arms(arms):
    known = [arm for arm in ARM_ORDER if arm in arms]
    return known + sorted(arm for arm in arms if arm not in ARM_ORDER)


def cell_records(cell_id, arm_rows, n_boot):
    """One record per arm and view: accuracy with CIs, and the paired comparison against real."""
    info = cell_info(cell_id, arm_rows)
    all_rows = [row for rows in arm_rows.values() for row in rows]
    clusters = clusters_for(info["dataset"], all_rows)
    parsed = {arm: scored_outcomes(rows) for arm, rows in arm_rows.items()}
    records = []
    for view in VIEWS:
        for arm in order_arms(parsed):
            outcomes, timeouts = parsed[arm]
            own = view_outcomes(outcomes, timeouts, view)
            record = dict(info, source="matrix", table=info["layout"], arm=arm, setting="", view=view,
                          n=len(own), limit_hits=len(timeouts), holm_family="")
            record.update(accuracy_fields(own, clusters, n_boot))
            if arm != "real" and "real" in parsed:
                record.update(pair_fields(parsed["real"], parsed[arm], n_boot))
            records.append(record)
    return records


def accuracy_fields(outcomes, clusters, n_boot):
    """Accuracy in points with its plain CI, and the cluster CI when the dataset has clusters."""
    if not outcomes:
        return {"accuracy": None}
    plain = bootstrap_accuracy_ci(outcomes, n_boot=n_boot)
    fields = {"accuracy": plain["value"], "ci_low": plain["low"], "ci_high": plain["high"]}
    if clusters:
        clustered = cluster_bootstrap_accuracy_ci(outcomes, clusters, n_boot=n_boot)
        fields["cluster_ci_low"] = clustered["low"]
        fields["cluster_ci_high"] = clustered["high"]
    return fields


def pair_fields_for_view(comparison_view):
    return {"n_pairs": comparison_view["n"], "real_only": comparison_view["a_only"],
            "arm_only": comparison_view["b_only"], "p_exact": comparison_view["p_exact_mcnemar"]}


def pair_fields(real, arm, n_boot):
    """Both views of the paired comparison with real, from harness.stats.compare_arms. Keys are per view."""
    comparison = compare_arms(real[0], arm[0], timeouts_a=real[1], timeouts_b=arm[1], n_boot=n_boot)
    return {"_pair": {view: dict(pair_fields_for_view(comparison[key]), **diff_fields(comparison[key]))
                      for view, key in (("wrong", "as_wrong"), ("excluded", "excluded"))}}


def diff_fields(comparison_view):
    ci = comparison_view.get("ci")
    if ci is None:
        return {}
    return {"diff_vs_real": -ci["diff"], "diff_ci_low": -ci["high"], "diff_ci_high": -ci["low"]}


def unpack_pairs(records):
    """Move each record's per-view pair fields (key _pair) into the record of that view."""
    for record in records:
        pair = record.pop("_pair", None)
        if pair:
            record.update(pair[record["view"]])
    return records


# ── Holm across a table ─────────────────────────────────────────────────────────────────────────────────────────

def family_name(layout, view):
    return f"{layout}/{view}"


def apply_holm(records):
    """Fill p_holm and holm_family. One family per (layout, view): every arm-vs-real comparison in that table."""
    families = {}
    for record in records:
        if record["source"] == "matrix" and record.get("p_exact") is not None:
            families.setdefault((record["layout"], record["view"]), []).append(record)
    for (layout, view), members in families.items():
        adjusted = holm_adjust([member["p_exact"] for member in members])
        for member, p_holm in zip(members, adjusted):
            member["p_holm"] = p_holm
            member["holm_family"] = f"{family_name(layout, view)} ({len(members)} comparisons)"
    return records


# ── LaTeX ───────────────────────────────────────────────────────────────────────────────────────────────────────

def latex_escape(text):
    for old, new in (("\\", "\\textbackslash{}"), ("_", "\\_"), ("&", "\\&"), ("%", "\\%"), ("#", "\\#"),
                     ("@", "\\texttt{@}")):
        text = text.replace(old, new)
    return text


def format_p(p):
    if p is None:
        return ""
    if p < 0.001:
        return "$<$0.001"   # math "<": the text-mode sign prints wrongly in some fonts
    return f"{p:.3f}"


def entry_text(record):
    """The LaTeX of one table cell: accuracy [CI] on the first line, discordant counts and Holm p under it."""
    if record is None or record.get("accuracy") is None:
        return "--"
    first = f"{record['accuracy']:.1f} [{record['ci_low']:.1f}, {record['ci_high']:.1f}]"
    lines = [first]
    if record.get("cluster_ci_low") is not None:
        lines.append(f"\\scriptsize cluster [{record['cluster_ci_low']:.1f}, {record['cluster_ci_high']:.1f}]")
    if record.get("p_exact") is not None:
        lines.append(f"\\scriptsize {record['real_only']}/{record['arm_only']}, "
                     f"$p_H$ {format_p(record.get('p_holm'))}")
    return "\\shortstack{" + " \\\\ ".join(lines) + "}"


def row_label(record):
    label = f"{record['model']}, {record['dataset']}"
    if record["variant"]:
        label += f" ({record['variant']})"
    return latex_escape(label)


def table_caption(layout, view, family_size, has_clusters):
    text = (f"{layout}: accuracy (\\%) with 95\\% bootstrap CI, {VIEW_TITLES[view]}. Under each arm other than real: "
            "discordant counts real-right/arm-right on the questions both arms have, and the Holm-adjusted exact "
            f"McNemar $p_H$ against real. Holm family: the {family_size} arm-vs-real comparisons of this table "
            f"({layout} layout, {VIEW_TITLES[view]}).")
    if view == "excluded":
        text += (" Accuracy is over an arm's own questions without a limit hit; the McNemar test uses the "
                 "questions where neither arm hit a limit.")
    if has_clusters:
        text += (" Long-context rows also show a cluster CI (articles resampled). Their p-values assume independent "
                 "questions, and questions on one article are not, so read them with that caveat.")
    return text


def build_table_tex(layout, view, records):
    """One booktabs table. Rows are cells, columns are arms. Returns the LaTeX text."""
    members = [r for r in records if r["layout"] == layout and r["view"] == view and r["source"] == "matrix"]
    cells = []
    for record in members:
        if record["cell"] not in cells:
            cells.append(record["cell"])
    arms = order_arms({r["arm"] for r in members})
    lookup = {(r["cell"], r["arm"]): r for r in members}
    family_size = sum(1 for r in members if r.get("p_exact") is not None)
    has_clusters = any(r.get("cluster_ci_low") is not None for r in members)

    lines = ["\\begin{table}[t]", "\\centering", "\\small",
             "\\begin{tabular}{l" + "c" * len(arms) + "}", "\\toprule",
             "Model, dataset & " + " & ".join(latex_escape(arm) for arm in arms) + " \\\\", "\\midrule"]
    for cell in cells:
        first = next(r for r in members if r["cell"] == cell)
        entries = [entry_text(lookup.get((cell, arm))) for arm in arms]
        lines.append(row_label(first) + " & " + " & ".join(entries) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}",
              "\\caption{" + table_caption(layout, view, family_size, has_clusters) + "}",
              f"\\label{{tab:{layout}-{view}}}", "\\end{table}", ""]
    return "\n".join(lines)


def write_tables(records, out_dir):
    """Write one .tex per layout and view that has records. Returns the paths."""
    paths = []
    layouts = sorted({r["layout"] for r in records if r["source"] == "matrix"},
                     key=lambda name: LAYOUT_ORDER.index(name) if name in LAYOUT_ORDER else len(LAYOUT_ORDER))
    for layout in layouts:
        for view in VIEWS:
            path = os.path.join(out_dir, f"table_{layout}_{view}.tex")
            with open(path, "w") as f:
                f.write(build_table_tex(layout, view, records))
            paths.append(path)
    return paths


# ── grids: C1 dose and C2 need ──────────────────────────────────────────────────────────────────────────────────

def load_grids(grids_dir):
    """{grid name: [rows]} from results/grids (the smoke files are skipped)."""
    grids = {}
    for path in sorted(glob.glob(os.path.join(grids_dir, "*.jsonl"))):
        name = os.path.basename(path)[:-len(".jsonl")]
        if name.endswith(".smoke"):
            continue
        grids[name] = read_jsonl(path)
    return grids


def grid_point_outcomes(rows_of_one_point):
    """{qid: mean score over seeds} for the rows of one grid point (decoding is greedy, so usually one seed)."""
    sums = {}
    counts = {}
    for row in rows_of_one_point:
        for qid, score in zip(row["question_ids"], row["correct"]):
            if score is None:
                continue
            sums[qid] = sums.get(qid, 0.0) + score
            counts[qid] = counts.get(qid, 0) + 1
    return {qid: sums[qid] / counts[qid] for qid in sums}


def grid_points(rows, x_name, series_name):
    """[{x, series, outcomes}] grouped by the value of the x and series parameters."""
    groups = {}
    for row in rows:
        params = row["params"]
        key = (params.get(x_name), str(params.get(series_name)))
        groups.setdefault(key, []).append(row)
    return [{"x": key[0], "series": key[1], "outcomes": grid_point_outcomes(group)} for key, group in groups.items()]


def x_sort_key(value):
    """Numbers first in order, then words in order of their text."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return (0, value, "")
    return (1, 0, str(value))


def grid_records(name, rows, x_name, series_name, n_boot):
    """Records for the CSV: one per grid point."""
    records = []
    for point in grid_points(rows, x_name, series_name):
        outcomes = point["outcomes"]
        record = {"source": "grid", "table": name, "cell": name, "model": "", "dataset": "", "variant": "",
                  "arm": point["series"] if series_name == "arm" else "", "view": "scored only",
                  "setting": f"{x_name}={point['x']}, {series_name}={point['series']}", "n": len(outcomes),
                  "limit_hits": "", "holm_family": ""}
        record.update(accuracy_fields(outcomes, None, n_boot))
        record["_x"] = point["x"]
        record["_series"] = point["series"]
        records.append(record)
    return records


def plot_grid_lines(records, x_name, series_name, title, out_base):
    """Accuracy against x, one line per series, with the bootstrap CI as a band. Saves .png and .pdf."""
    xs = sorted({r["_x"] for r in records}, key=x_sort_key)
    positions = {x: i for i, x in enumerate(xs)}
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for series in sorted({r["_series"] for r in records}):
        points = sorted((r for r in records if r["_series"] == series and r.get("accuracy") is not None),
                        key=lambda r: positions[r["_x"]])
        if not points:
            continue
        where = [positions[r["_x"]] for r in points]
        ax.plot(where, [r["accuracy"] for r in points], marker="o", label=f"{series_name}={series}")
        ax.fill_between(where, [r["ci_low"] for r in points], [r["ci_high"] for r in points], alpha=0.2)
    ax.set_xticks(list(positions.values()))
    ax.set_xticklabels([str(x) for x in xs])
    ax.set_xlabel(x_name)
    ax.set_ylabel("accuracy (%)")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    paths = [out_base + ".png", out_base + ".pdf"]
    for path in paths:
        fig.savefig(path, dpi=200)
    plt.close(fig)
    return paths


GRID_KINDS = (("c1_dose", "frac_zeroed", "mask_damaged", "C1: accuracy against the fraction of the cache zeroed"),
              ("c2_need", "hidden_gold", "arm", "C2: accuracy against the gold passages hidden from the receiver"))


def grid_kind_of(name):
    """(x name, series name, title) for a grid file name, or None if it is not a C1 or C2 grid."""
    for prefix, x_name, series_name, title in GRID_KINDS:
        if name.startswith(prefix):
            return x_name, series_name, title
    return None


def make_grid_outputs(grids, out_dir, n_boot):
    """Plots and CSV records for every C1 and C2 grid. Returns (records, paths)."""
    records = []
    paths = []
    for name, rows in grids.items():
        kind = grid_kind_of(name)
        if kind is None or not rows:
            continue
        x_name, series_name, title = kind
        found = grid_records(name, rows, x_name, series_name, n_boot)
        records += found
        paths += plot_grid_lines(found, x_name, series_name, f"{title} ({name})", os.path.join(out_dir, name))
    return records, paths


# ── CSV and main ────────────────────────────────────────────────────────────────────────────────────────────────

def write_csv(records, path):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for record in records:
            writer.writerow({key: ("" if value is None else value) for key, value in record.items()})


def build_matrix_records(cells, n_boot):
    records = []
    for cell_id in sorted(cells):
        records += unpack_pairs(cell_records(cell_id, cells[cell_id], n_boot))
    return apply_holm(records)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--matrix_dir", default="results/matrix")
    parser.add_argument("--grids_dir", default="results/grids")
    parser.add_argument("--out", default="results/paper")
    parser.add_argument("--n_boot", type=int, default=2000, help="bootstrap resamples (default 2000)")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    cells = load_cells(args.matrix_dir)
    grids = load_grids(args.grids_dir)
    if not cells and not grids:
        raise SystemExit(f"no results in {args.matrix_dir} or {args.grids_dir}")

    records = build_matrix_records(cells, args.n_boot)
    written = write_tables(records, args.out)
    grid_recs, figure_paths = make_grid_outputs(grids, args.out, args.n_boot)
    write_csv(records + grid_recs, os.path.join(args.out, "all_results.csv"))

    print(f"{len(cells)} cells, {len(grids)} grid files")
    for path in written + figure_paths + [os.path.join(args.out, "all_results.csv")]:
        print("wrote", path)


if __name__ == "__main__":
    main()
