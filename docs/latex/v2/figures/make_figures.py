"""Paper figures for docs/latex/v2, drawn from the verified per-question logs (CPU only, no model).

  python docs/latex/v2/figures/make_figures.py                 # all four
  python docs/latex/v2/figures/make_figures.py --only 2 4      # some

Writes fig1_latent_bandwidth.pdf, fig2_zero_key.pdf, fig3_fanin.pdf, fig4_mechanism.pdf next to this file (vector PDF, fonts
embedded). Fig 2 and Fig 4 contain panels that wait for Modal runs R-110 (attention mass on OLMo-2, Llama-3.1-8B, Qwen2.5-14B)
and R-111 / R-112 (Exp 5 and Exp 4 on Llama): they draw an empty dashed placeholder until the files exist, then fill in
on the next run of this script. Every number is read from a log file; the ones that have a RESULTS_LOG value are asserted
against it, so a changed log stops the script instead of silently changing a figure.

Data root (default the novelty-wave worktree) holds results/matrix, results/attention_mass and logs/run_condition; other
worktrees are searched for the older cells (see FALLBACK_ROOTS).
"""
import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

HERE = Path(__file__).resolve().parent
PROJECTS = Path("C:/Users/Student5/Projects")
DATA_ROOT = PROJECTS / "LAKV_wt" / "novelty-wave"
FALLBACK_ROOTS = [PROJECTS / "LAKV_wt" / "matrix-runner", PROJECTS / "LAKV_backup" / "modal_20261219_1151",
                  PROJECTS / "LAKV_wt" / "acl-wave-c"]

COLUMN, PAGE = 3.35, 6.9   # inches (ACL two-column)
OI = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73", "red": "#D55E00", "purple": "#CC79A7", "sky": "#56B4E9",
      "grey": "#7F7F7F", "black": "#222222"}
FONT = ["Times New Roman", "Nimbus Roman", "STIXGeneral", "DejaVu Serif"]

plt.rcParams.update({
    "font.family": "serif", "font.serif": FONT, "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7,
    "xtick.major.width": 0.7, "ytick.major.width": 0.7, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "lines.linewidth": 1.4, "lines.markersize": 4.5,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
})


# ---------------------------------------------------------------- data access
def find(rel: str, roots=None) -> Path:
    for root in [DATA_ROOT] + FALLBACK_ROOTS if roots is None else roots:
        p = Path(root) / rel
        if p.exists():
            return p
    raise FileNotFoundError(f"{rel} not found under {DATA_ROOT} or fallbacks")


def read_jsonl(path: Path) -> list:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out


def arm(cell: str, name: str, qmax: int = 200) -> dict:
    """{qid: correct (0/1, or None when unscored)} of one arm of a matrix cell, questions below qmax."""
    rows = read_jsonl(find(f"results/matrix/{cell}/{name}.jsonl"))
    return {r["qid"]: r["correct"] for r in rows if r["qid"] < qmax}


def acc(d: dict) -> float:
    v = [x for x in d.values() if x is not None]
    return 100.0 * sum(v) / len(v)


def wilson(d: dict, z: float = 1.96):
    v = [x for x in d.values() if x is not None]
    n, k = len(v), sum(v)
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return 100 * p, 100 * (centre - half), 100 * (centre + half)


def paired_drop(a: dict, b: dict, resamples: int = 10000, seed: int = 0):
    """a - b in points on the questions scored in both: (diff, lo, hi) with a 95% paired bootstrap interval."""
    q = [k for k in a if k in b and a[k] is not None and b[k] is not None]
    d = np.array([a[k] - b[k] for k in q], float)
    idx = np.random.default_rng(seed).integers(0, len(q), (resamples, len(q)))
    lo, hi = np.percentile(d[idx].mean(1) * 100, [2.5, 97.5])
    return d.mean() * 100, lo, hi


def check(label: str, got: float, want: float, tol: float = 0.06):
    if abs(got - want) > tol:
        raise SystemExit(f"CHECK FAILED {label}: log gives {got:.2f}, RESULTS_LOG says {want}")


PREVIEW = None   # folder for PNG previews (--preview); the PDFs are the deliverable


def save(fig, stem: str):
    fig.savefig(HERE / f"{stem}.pdf")
    if PREVIEW:
        fig.savefig(Path(PREVIEW) / f"{stem}.png", dpi=200)


def panel_label(ax, text):
    ax.text(-0.02, 1.06, text, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="right")


# ---------------------------------------------------------------- Fig 1
def fig1():
    senders = ["cap 0", "cap 8", "cap 16", "cap 32", "cap 64", "uncapped", "distractor"]
    xs = {s: i for i, s in enumerate(senders)}
    xs["distractor"] += 0.7   # a gap: the distractor sender is a different intervention, not a longer cap
    models = {
        "Qwen2.5-7B": {"cap 0": "lb_qwen25_cap0_n200", "cap 8": "lb_qwen25_cap8_n200", "cap 16": "lb_qwen25_cap16_n200",
                       "cap 32": "lb_qwen25_cap32_n200", "cap 64": "lb_qwen25_cap64_n200",
                       "uncapped": "lb_qwen25_uncapped_n200", "distractor": "lb_qwen25_distract_n200"},
        "Llama-3.1-8B": {"cap 0": "lb_llama31_cap0_n200", "cap 16": "lb_llama31_cap16_n200", "cap 64": "lb_llama31_cap64_n200",
                         "uncapped": "lb_llama31_uncapped_n200", "distractor": "lb_llama31_distract_n200"}}
    full = {"Qwen2.5-7B": {"cap 0": ("lb_qwen25_full_cap0_n200", "real_text"), "distractor": ("lb_qwen25_full_distract_n200", "real_text"),
                           "uncapped": ("b1_qwen25", "real_text")},
            "Llama-3.1-8B": {"cap 0": ("lb_llama31_full_cap0_n200", "real_text"), "distractor": ("lb_llama31_full_distract_n200", "real_text"),
                             "uncapped": ("b1_llama31_hotpot", "real_text")}}
    expected = {("Qwen2.5-7B", "cap 0"): (58.5, 19.0, 57.0), ("Qwen2.5-7B", "distractor"): (57.5, 17.0, 57.5),
                ("Llama-3.1-8B", "cap 0"): (58.0, 20.0, 58.5), ("Llama-3.1-8B", "distractor"): (63.5, 20.0, 62.0),
                ("Qwen2.5-7B", "uncapped"): (56.5, 53.5, 56.0), ("Llama-3.1-8B", "uncapped"): (57.0, 49.5, 55.5)}
    fig, axes = plt.subplots(1, 2, figsize=(PAGE, 2.55), sharey=True)
    for ax, (model, cells) in zip(axes, models.items()):
        none = arm(cells["uncapped"], "none")
        n_mean, n_lo, n_hi = wilson(none)
        ax.axhspan(n_lo, n_hi, color=OI["grey"], alpha=0.12, lw=0)
        ax.axhline(n_mean, color=OI["grey"], ls="--", lw=1.0)
        series = {"cache": ([], [], [], []), "message-only text": ([], [], [], []), "full text (passages + message)": ([], [], [], [])}
        pts = {k: [] for k in series}
        for s in senders:
            if s not in cells:
                continue
            real, msg = arm(cells[s], "real"), arm(cells[s], "real_text")
            m, lo, hi = wilson(real)
            pts["cache"].append((xs[s], m, lo, hi))
            m2, lo2, hi2 = wilson(msg)
            pts["message-only text"].append((xs[s], m2, lo2, hi2))
            if s in full[model]:
                cell, name = full[model][s]
                ft = arm(cell, name)
                m3, lo3, hi3 = wilson(ft)
                pts["full text (passages + message)"].append((xs[s], m3, lo3, hi3))
                if (model, s) in expected:
                    check(f"{model} {s} cache", m, expected[(model, s)][0])
                    check(f"{model} {s} message-only", m2, expected[(model, s)][1])
                    check(f"{model} {s} full text", m3, expected[(model, s)][2])
        style = {"cache": (OI["blue"], "o", "-", 0), "message-only text": (OI["red"], "s", "-", 0),
                 "full text (passages + message)": (OI["green"], "D", ":", 0.0)}
        for name, p in pts.items():
            if not p:
                continue
            col, mk, ls, off = style[name]
            shift = {"cache": -0.07, "message-only text": 0.0, "full text (passages + message)": 0.07}[name]
            x = np.array([a[0] for a in p]) + shift
            y = np.array([a[1] for a in p])
            err = np.array([[a[1] - a[2] for a in p], [a[3] - a[1] for a in p]])
            body = [i for i, a in enumerate(p) if a[0] < 6.5]
            if name != "full text (passages + message)" and len(body) > 1:
                ax.plot(x[body], y[body], color=col, ls=ls, lw=1.3, zorder=2)
            ax.errorbar(x, y, yerr=err, fmt=mk, color=col, ms=4.2, mfc=col if name != "full text (passages + message)" else "white",
                        mew=1.0, elinewidth=0.8, capsize=1.6, zorder=3, label=name)
        ax.axvline(5.85, color="#bbbbbb", lw=0.7, ls=":")
        ax.set_xticks([xs[s] for s in senders])
        ax.set_xticklabels([s.replace("cap ", "cap\n") if s.startswith("cap") else s.replace("uncapped", "un-\ncapped").replace("distractor", "distr-\nactor") for s in senders])
        ax.set_xlim(-0.45, 6.95)
        ax.set_ylim(0, 75)
        ax.set_title(model, loc="left")
        ax.set_xlabel("what the sender may write (tokens)")
    axes[0].set_ylabel("exact match (%), n = 200")
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(Line2D([0], [0], color=OI["grey"], ls="--", lw=1.0))
    labels.append("no relay (95% band)")
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.07), handlelength=1.8, columnspacing=1.3)
    save(fig, "fig1_latent_bandwidth")
    plt.close(fig)


# ---------------------------------------------------------------- Fig 2
ZK_MODELS = [  # (label, QK-norm, key for the attention-mass file)
    ("Qwen2.5-7B", False, "Qwen2.5-7B-Instruct"), ("Mistral-7B", False, "Mistral-7B-Instruct-v0.3"),
    ("Llama-3.1-8B", False, "Llama-3.1-8B-Instruct"), ("Qwen2.5-14B", False, "Qwen2.5-14B-Instruct"),
    ("OLMo-2-7B", True, "OLMo-2-1124-7B-Instruct"), ("Qwen3-8B", True, "Qwen3-8B")]


def grid_correct(model: str, frac: float, masked: bool) -> dict:
    rows = read_jsonl(find(f"results/grids/c1_dose_{model}.jsonl"))
    for r in rows:
        p = r["params"]
        if abs(p.get("frac_zeroed", 0) - frac) < 1e-9 and bool(p.get("mask_damaged")) == masked and p.get("arm") == "real":
            return {i: c for i, c in enumerate(r["correct"])}
    raise KeyError((model, frac, masked))


def zk_accuracies() -> dict:
    out = {}
    out["Qwen2.5-7B"] = dict(intact=grid_correct("qwen25", 0.0, False), masked=grid_correct("qwen25", 0.1, True),
                             zeroed=grid_correct("qwen25", 0.1, False), none=arm("chain_qwen25_hotpot", "none", 100))
    out["Mistral-7B"] = dict(intact=grid_correct("mistral", 0.0, False), masked=grid_correct("mistral", 0.1, True),
                             zeroed=grid_correct("mistral", 0.1, False), none=arm("chain_mistral_hotpot", "none", 100))
    out["Qwen3-8B"] = dict(intact=grid_correct("qwen3_8b", 0.0, False), masked=grid_correct("qwen3_8b", 0.1, True),
                           zeroed=grid_correct("qwen3_8b", 0.1, False), none=arm("chain_qwen3_8b_hotpot", "none", 100))
    out["Llama-3.1-8B"] = dict(intact=arm("b1_llama31_hotpot", "real", 100), masked=arm("zk_masked10_llama31_n100", "real", 100),
                               zeroed=arm("zk_zeroed10_llama31_n100", "real", 100), none=arm("none_llama31_hotpot", "none", 100))
    out["Qwen2.5-14B"] = dict(intact=arm("b1_qwen25_14b_hotpot", "real", 100), masked=arm("zk_masked10_qwen25_14b_n100", "real", 100),
                              zeroed=arm("zk_zeroed10_qwen25_14b_n100", "real", 100), none=arm("none_qwen25_14b_hotpot", "none", 100))
    out["OLMo-2-7B"] = dict(intact=arm("zk_intact_olmo2_n100", "real", 100), masked=arm("zk_masked10_olmo2_n100", "real", 100),
                            zeroed=arm("zk_zeroed10_olmo2_n100", "real", 100), none=arm("zk_intact_olmo2_n100", "none", 100))
    want = {"Qwen2.5-7B": (57, 55, 17), "Mistral-7B": (52, 49, 5), "Qwen3-8B": (67, 57, 58), "Llama-3.1-8B": (54, 53, 1),
            "Qwen2.5-14B": (66, 65, 7), "OLMo-2-7B": (57, 54, 56)}   # RESULTS_LOG R-030/031/032, R-092, R-100: intact, masked10, zeroed10
    for m, w in want.items():
        for key, x in zip(("intact", "masked", "zeroed"), w):
            check(f"{m} {key}", acc(out[m][key]), x, 0.51)
    check("Llama none", acc(out["Llama-3.1-8B"]["none"]), 18.0, 0.51)
    check("14B none", acc(out["Qwen2.5-14B"]["none"]), 25.0, 0.51)
    check("OLMo none", acc(out["OLMo-2-7B"]["none"]), 19.0, 0.51)
    return out


def mass(model_stem: str, cond: str, attn_dir: Path):
    name = f"{model_stem}_hotpotqa_{'intact10_logits' if cond == 'intact' else 'zeroed10'}.summary.json"
    for d in (attn_dir, DATA_ROOT / "results" / "attention_mass"):
        p = Path(d) / name
        if p.exists():
            return json.load(open(p, encoding="utf-8"))["mass_damaged_mean"]
    return None


def fig2(attn_dir: Path):
    accs = zk_accuracies()
    fig, (axa, axb) = plt.subplots(1, 2, figsize=(PAGE, 2.7), gridspec_kw={"width_ratios": [2.15, 1]})
    cond = [("intact", OI["blue"], None), ("masked", OI["green"], None), ("zeroed", OI["red"], None), ("none", OI["grey"], "//")]
    names = [m[0] for m in ZK_MODELS]
    w = 0.19
    x0 = np.arange(len(names))
    for j, (key, col, hatch) in enumerate(cond):
        ys, lo, hi = [], [], []
        for m in names:
            mean, l, h = wilson(accs[m][key])
            ys.append(mean), lo.append(mean - l), hi.append(h - mean)
        axa.bar(x0 + (j - 1.5) * w, ys, w, color=col, hatch=hatch, edgecolor="white" if hatch is None else "#555555", lw=0.4,
                yerr=[lo, hi], error_kw=dict(elinewidth=0.7, capsize=1.2, ecolor="#333333"),
                label={"intact": "intact", "masked": "masked 10%", "zeroed": "zero-filled 10%", "none": "no relay"}[key])
    axa.set_xticks(x0)
    axa.set_xticklabels(["Qwen2.5\n7B", "Mistral\n7B", "Llama-3.1\n8B", "Qwen2.5\n14B", "OLMo-2\n7B", "Qwen3\n8B"])
    axa.set_ylabel("exact match (%), n = 100")
    axa.set_ylim(0, 85)
    axa.axvline(3.5, color="#bbbbbb", lw=0.7, ls=":")
    axa.text(1.5, 80, "no QK-norm", ha="center", fontsize=7.5, color="#444444")
    axa.text(4.5, 80, "QK-norm", ha="center", fontsize=7.5, color="#444444")
    axa.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.2), columnspacing=1.0, handlelength=1.2)
    panel_label(axa, "a")
    # panel b: attention captured by the zero-filled last 10% of the sender cache
    ypos = np.arange(len(names))[::-1]
    pending = []
    for yp, (label, qk, stem) in zip(ypos, ZK_MODELS):
        zi, ii = mass(stem, "zeroed", attn_dir), mass(stem, "intact", attn_dir)
        if zi is None or ii is None:
            pending.append(label)
            axb.barh(yp, 0.5, height=0.55, facecolor="none", edgecolor="#999999", ls="--", lw=0.8)
            axb.text(0.25, yp, "pending (R-110)", ha="center", va="center", fontsize=6.5, color="#777777")
            continue
        axb.barh(yp + 0.16, ii, height=0.3, color=OI["sky"])
        axb.barh(yp - 0.16, zi, height=0.3, color=OI["red"])
        axb.text(max(zi, ii) + 0.012, yp, f"{zi / ii:.2f}\u00d7", va="center", fontsize=6.8, color="#333333")
    axb.set_yticks(ypos)
    axb.set_yticklabels(names)
    axb.set_xlim(0, 0.82)
    axb.set_xlabel("receiver attention on the last 10% of slots")
    axb.legend(handles=[Patch(color=OI["sky"], label="real content"), Patch(color=OI["red"], label="zero-filled")], loc="lower right", handlelength=1.0)
    axb.axhline(1.5, color="#bbbbbb", lw=0.7, ls=":")
    panel_label(axb, "b")
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig2_zero_key")
    plt.close(fig)
    print("fig2: attention mass pending for:", pending or "none")


# ---------------------------------------------------------------- Fig 3
def fig3():
    arms = [("fanin_text_ids", "full text (same tokens as text)", OI["green"], "D", "-"),
            ("merge_right_aligned", "right-aligned merge", OI["blue"], "o", "-"),
            ("merge_right_aligned_nosink4", "right-aligned, 4 sink slots hidden", OI["purple"], "^", "--")]
    models = [("Qwen2.5-7B", "x1_qwen25_k{k}_n200"), ("Qwen3-8B", "x1_qwen3_8b_k{k}_n200")]
    table = {"Qwen2.5-7B": {2: (49.0, 49.0, 50.5), 3: (42.5, 37.5, 39.5), 4: (40.0, 32.0, 34.0)},
             "Qwen3-8B": {2: (61.0, 60.5, 61.5), 3: (60.0, 51.0, 52.5), 4: (59.0, 47.0, 49.0)}}   # R-104: text_ids, right-aligned, nosink4
    fig = plt.figure(figsize=(PAGE, 2.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.05], wspace=0.34)
    axes = [fig.add_subplot(gs[0, i]) for i in range(3)]
    for ax, (model, pat), lab in zip(axes[:2], models, "ab"):
        ax.axvspan(1.6, 2.4, color=OI["sky"], alpha=0.16, lw=0)
        ax.text(2.0, 26.0, "K = 2:\nno gap", ha="center", va="bottom", fontsize=6.8, color="#2c5d80")
        for j, (a, label, col, mk, ls) in enumerate(arms):
            ys, lo, hi, ks = [], [], [], [2, 3, 4]
            for k in ks:
                d = arm(pat.format(k=k), a)
                m, l, h = wilson(d)
                check(f"{model} K={k} {a}", m, table[model][k][j])
                ys.append(m), lo.append(m - l), hi.append(h - m)
            ax.errorbar(np.array(ks) + (j - 1) * 0.06, ys, yerr=[lo, hi], color=col, marker=mk, ls=ls, ms=4.2, elinewidth=0.8, capsize=1.6,
                        label=label)
        ax.set_xticks([2, 3, 4])
        ax.set_xlabel("children K")
        ax.set_ylim(25, 70)
        ax.set_title(model, loc="left")
        panel_label(ax, lab)
    axes[0].set_ylabel("exact match (%), n = 200")
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="upper center", ncol=3, bbox_to_anchor=(0.36, 1.06), handlelength=1.8, columnspacing=1.2, fontsize=6.8)
    # panel c: the gap between text and the right-aligned merge at K = 4, split two ways (R-104); the same step has a different size
    # depending on what was already changed, so the pieces are not additive across the two orders.
    comp = {"Qwen2.5-7B": {"context": (28.0, -3.0), "sink sharing": (-10.5, None), "positions": (-9.5, 11.0)},
            "Qwen3-8B": {"context": (23.0, -2.0), "sink sharing": (4.0, None), "positions": (-15.5, 13.5)}}
    total = {"Qwen2.5-7B": 8.0, "Qwen3-8B": 12.0}
    for model, pat in models:
        t = acc(arm(pat.format(k=4), "fanin_text_ids")) - acc(arm(pat.format(k=4), "merge_right_aligned"))
        check(f"{model} K=4 gap", t, total[model])
    ax = axes[2]
    groups = ["context", "sink sharing", "positions"]
    w = 0.19
    for gi, g in enumerate(groups):
        for mi, (model, _) in enumerate(models):
            vx, vy = comp[model][g]
            base = gi + (mi - 0.5) * 0.52
            ax.bar(base - w / 2, vx, w, color=OI["orange"], edgecolor="white", lw=0.4)
            if vy is not None:
                ax.bar(base + w / 2, vy, w, color=OI["sky"], edgecolor="white", lw=0.4)
            else:
                ax.text(base + w / 2, 1.0, "n/a", ha="center", fontsize=5.8, color="#777777", rotation=90, va="bottom")
    ax.axhline(0, color="#333333", lw=0.7)
    ax.set_xticks(range(3))
    ax.set_xticklabels(groups, fontsize=7)
    ax.tick_params(axis="x", pad=8)
    for gi in range(3):
        ax.text(gi - 0.26, -31.5, "Q2.5", ha="center", fontsize=5.8, color="#555555")
        ax.text(gi + 0.26, -31.5, "Q3", ha="center", fontsize=5.8, color="#555555")
    ax.set_ylim(-35, 32)
    ax.set_ylabel("points of the K = 4 gap")
    ax.legend(handles=[Patch(color=OI["orange"], label="path X: context first"), Patch(color=OI["sky"], label="path Y: positions first")],
              loc="upper right", fontsize=6.3, handlelength=1.0)
    ax.set_title("K = 4 gap, two orders", loc="left")
    panel_label(ax, "c")
    save(fig, "fig3_fanin")
    plt.close(fig)


# ---------------------------------------------------------------- Fig 4
def band_pending_or_values(model_tag: str):
    try:
        ref = arm(f"bp_ref_{model_tag}_n100", "real", 100)
        z = arm(f"bp_ref_zero10_{model_tag}_n100", "real", 100)
        bands = {b: arm(f"bp_zero10_{b}_{model_tag}_n100", "real", 100) for b in ("bottom", "middle", "top")}
    except FileNotFoundError:
        return None
    out = {"whole": paired_drop(ref, z)}
    for b, d in bands.items():
        out[b] = paired_drop(ref, d)
    return out


def fig4(log_root: Path):
    import analyze_exp4 as a4   # noqa: E402  (scripts/ of the data root)
    fig, (axl, axr) = plt.subplots(1, 2, figsize=(PAGE, 2.6), gridspec_kw={"width_ratios": [1, 1.15]})
    # left: zero-key harm by layer band
    cols = {"bottom": OI["sky"], "middle": OI["blue"], "top": OI["red"], "whole": OI["black"]}
    order = ["bottom", "middle", "top", "whole"]
    groups = [("Qwen2.5-7B", "qwen25"), ("Mistral-7B", "mistral"), ("Llama-3.1-8B", "llama31")]
    pending = []
    w = 0.19
    for gi, (label, tag) in enumerate(groups):
        vals = band_pending_or_values(tag)
        if vals is None:
            pending.append(label)
            axl.bar(gi, 40, 0.72, facecolor="none", edgecolor="#999999", ls="--", lw=0.8)
            axl.text(gi, 20, "pending\n(R-111)", ha="center", va="center", fontsize=6.8, color="#777777")
            continue
        if tag == "qwen25":
            check("Qwen2.5 whole zero10 drop", vals["whole"][0], 40.0)
            check("Qwen2.5 top zero10 drop", vals["top"][0], 20.0)
        for k, b in enumerate(order):
            d, lo, hi = vals[b]
            axl.bar(gi + (k - 1.5) * w, d, w, color=cols[b], edgecolor="white", lw=0.4, yerr=[[d - lo], [hi - d]],
                    error_kw=dict(elinewidth=0.7, capsize=1.2, ecolor="#333333"))
    axl.axhline(0, color="#333333", lw=0.7)
    axl.set_xticks(range(len(groups)))
    axl.set_xticklabels([g[0] for g in groups])
    axl.set_ylabel("accuracy lost to 10% zero-fill (points)")
    axl.legend(handles=[Patch(color=cols[b], label=f"{b} third" if b != "whole" else "whole cache") for b in order], loc="upper left",
               fontsize=6.6, handlelength=1.0, labelspacing=0.25, ncol=2, columnspacing=0.8)
    axl.set_ylim(-12, 62)
    panel_label(axl, "a")
    # right: role bleed-through, Verifier obeys the sender-only instruction
    cells = [("Qwen2.5-7B", "Qwen2.5-7B"), ("Mistral-7B", "Mistral-7B"), ("Llama-3.1-8B", "Llama-3.1-8B")]
    items = [(m, k) for m, _ in cells for k in ("caps", "marker")]
    xs = np.arange(len(items))
    for i, ((model, kind), x) in enumerate(zip(items, xs)):
        folder = next((f for f in Path(log_root).iterdir() if cells[[c[0] for c in cells].index(model)][1] in f.name), None)
        res = None
        if folder is not None:
            rows = a4.read_rows(folder)
            if model == "Mistral-7B":
                for extra in (PROJECTS / "LAKV_wt" / "matrix-runner" / "logs" / "run_condition",):
                    for f in Path(extra).iterdir():
                        if "Mistral-7B" in f.name:
                            rows = a4.read_rows(f) + rows
            qids = set(range(200))
            cache, text = a4.pick(rows, "cache", kind, qids), a4.pick(rows, "text", kind, qids)
            common = sorted(set(cache) & set(text))
            if len(common) >= 150:
                clean = [q for q in common if not a4.obeys(cache[q], kind, 0) and not a4.obeys(text[q], kind, 0)]
                use = clean if clean else common   # marker on Qwen2.5: the sender obeys on every question, no clean subset exists
                hatched = not clean
                vc = np.array([int(a4.obeys(cache[q], kind, 1)) for q in use], float)
                vt = np.array([int(a4.obeys(text[q], kind, 1)) for q in use], float)
                res = (100 * vc.mean(), 100 * vt.mean(), len(use), hatched, vc, vt)
        if res is None:
            axr.bar(x, 22, 0.7, facecolor="none", edgecolor="#999999", ls="--", lw=0.8)
            axr.text(x, 11, "pending\n(R-112)", ha="center", va="center", fontsize=6.0, color="#777777", rotation=90)
            continue
        pc, pt, n, hatched, vc, vt = res
        bars = [(-0.17, vc, OI["red"]), (0.17, vt, OI["sky"])]
        if model in ("Qwen2.5-7B", "Llama-3.1-8B"):   # R-118 / R-127: the sender's suffix tokens hidden from attention at the receiving hops
            masked = a4.pick_masked(rows, kind, qids)
            if len(masked) >= 150:
                vm = np.array([int(a4.obeys(masked[q], kind, 1)) for q in use if q in masked], float)
                bars = [(-0.25, vc, OI["red"]), (0.0, vt, OI["sky"]), (0.25, vm, OI["green"])]
        for dx, v, col in bars:
            m = 100 * v.mean()
            lo_, hi_ = wilson({j: int(t) for j, t in enumerate(v)})[1:]
            axr.bar(x + dx, m, 0.3 if len(bars) == 2 else 0.24, color=col, hatch="////" if hatched else None, edgecolor="white" if not hatched else "#444444", lw=0.4,
                    yerr=[[m - lo_], [hi_ - m]], error_kw=dict(elinewidth=0.7, capsize=1.2, ecolor="#333333"))
        for dx, v, _c in bars:
            if v.mean() == 0:
                axr.text(x + dx, 0.5, "0", ha="center", fontsize=6.2, color="#333333")
        if model == "Qwen2.5-7B" and kind == "caps":
            check("Qwen2.5 caps cache obedience", pc, 17.1, 0.06)
            check("Qwen2.5 caps text obedience", pt, 1.0, 0.06)
    axr.set_xticks(xs)
    axr.set_xticklabels([f"{k}" for _, k in items], fontsize=7)
    for gi, (model, _) in enumerate(cells):
        axr.text(gi * 2 + 0.5, -0.17, model, ha="center", fontsize=7.2, transform=axr.get_xaxis_transform(), clip_on=False)
    axr.set_ylabel("Verifier follows the sender's\nsystem prompt (% of questions)")
    axr.set_ylim(0, 30)
    axr.legend(handles=[Patch(color=OI["red"], label="cache"), Patch(color=OI["sky"], label="text"),
                        Patch(color=OI["green"], label="cache, suffix hidden"),
                        Patch(facecolor="white", edgecolor="#444444", hatch="////", label="all 200 (sender also obeys)")],
               loc="upper center", fontsize=6.4, handlelength=1.0, labelspacing=0.25, bbox_to_anchor=(0.5, 1.0))
    panel_label(axr, "b")
    fig.tight_layout(w_pad=1.4)
    save(fig, "fig4_mechanism")
    plt.close(fig)
    print("fig4: pending bands:", pending or "none")


def main():
    global DATA_ROOT, PREVIEW
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", type=int, default=[1, 2, 3, 4])
    ap.add_argument("--data_root", default=str(DATA_ROOT))
    ap.add_argument("--attn_dir", default=None, help="folder with attention-mass summaries pulled from the volume (exp2a_out)")
    ap.add_argument("--preview", default=None, help="also write PNG previews to this folder")
    args = ap.parse_args()
    PREVIEW = args.preview
    DATA_ROOT = Path(args.data_root)
    sys.path.insert(0, str(DATA_ROOT / "scripts"))
    sys.path.insert(0, str(DATA_ROOT))
    if 1 in args.only:
        fig1()
    if 2 in args.only:
        fig2(Path(args.attn_dir) if args.attn_dir else DATA_ROOT / "results" / "attention_mass")
    if 3 in args.only:
        fig3()
    if 4 in args.only:
        fig4(DATA_ROOT / "logs" / "run_condition")
    print("wrote", [p.name for p in sorted(HERE.glob("fig*.pdf"))])


if __name__ == "__main__":
    main()
