"""Figures + summary numbers for the Square (state) reproduction and the Q-filter ablation.

usage:
  .venv-jax/bin/python tools/analysis/square_state_report.py main     OUT_DIR
  .venv-jax/bin/python tools/analysis/square_state_report.py ablation OUT_DIR

Reads eval.csv / train.log of every run, writes PNG figures and summary.json into OUT_DIR,
and prints markdown tables.
"""
import json
import os
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MAIN = "exps/reproduce/square_state"
ABL = "exps/reproduce/square_state_qfilter"
SEEDS = [1, 2, 3]
# Colour follows the entity in every figure (method = black, baselines gray / green, random-teacher
# variants blue / orange), thick lines, no markers, legends under the panels.
COLOR = {"ibrl_hard": "#8e44ad", "ibrl_soft": "#1a1a1a", "ibrl": "#1a1a1a", "rlpd": "#8c8c8c", "rft": "#1aa772",
         "ibrl_rand50": "#2f7ed8", "ibrl_rand_matched": "#e8663a"}
PAPER_300K = {"ibrl": 0.95, "rlpd": 0.27, "rft": 0.04}  # read off paper Fig. 4, Square (state)
PAPER_BC = 0.57
TEXT, GRID = "#1a1a1a", "#e6e6e6"
SMOOTH = 3          # trailing window (evaluations) per seed, figures only; tables use raw evals
DDOF = 1            # sample SD over seeds, figures and tables
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "axes.linewidth": 1.4})


def matched_p():
    txt = open("scripts/sweeps/square_state_qfilter.yaml").read()
    vals = re.findall(r"random_bc_prob:\s*([\d.]+)", txt)
    return float(vals[-1])


def label(m, n):
    return {"ibrl": "IBRL (soft Q filter, β=10)", "rlpd": "RLPD", "rft": "RFT",
            "ibrl_rand50": "IBRL, random 50% teacher",
            "ibrl_rand_matched": f"IBRL, random {matched_p() * 100:.1f}% teacher (matched)"}[m] + f" (n={n})"


def read_eval(run_dir, fname="eval.csv"):
    """eval.csv -> (steps, success) of the RL phase (RFT logs its pretraining evals first)."""
    rows = [l.strip().split(",") for l in open(os.path.join(run_dir, fname)).read().splitlines()[1:]]
    steps = np.array([int(float(r[0])) for r in rows])
    succ = np.array([float(r[1]) for r in rows])
    start = 0
    for i in range(1, len(steps)):
        if steps[i] <= steps[i - 1]:
            start = i  # restart of the step counter = RL phase begins
    return steps[start:], succ[start:]


def read_ratio(run_dir):
    out = {"actor/bc_train": {}, "actor/bootstrap_bc": {}}
    for line in open(os.path.join(run_dir, "train.log")):
        m = re.match(r"^(\d+): (actor/bc_train|actor/bootstrap_bc)\s*:\s*([-\d.e]+)", line)
        if m:
            out[m.group(2)][int(m.group(1))] = float(m.group(3))
    return out


def collect(root, method, fname="eval.csv"):
    runs = {}
    for s in SEEDS:
        d = os.path.join(root, method, f"seed{s}")
        if os.path.exists(os.path.join(d, fname)):
            runs[s] = read_eval(d, fname)
    if not runs:
        return None
    n = min(len(v[0]) for v in runs.values())
    steps = list(runs.values())[0][0][:n]
    mat = np.stack([v[1][:n] for v in runs.values()])
    return {"steps": steps, "mat": mat, "seeds": sorted(runs)}


def style(ax, xmax=500, ylabel=True):
    ax.set_facecolor("white")
    ax.grid(True, color=GRID, linewidth=1.0)
    ax.set_axisbelow(True)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    ax.tick_params(colors=TEXT, labelsize=13, width=1.2, length=5)
    ax.set_xlim(0, xmax)
    ax.set_ylim(-0.03, 1.05)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_xlabel("Environment training interactions (thousands)", color=TEXT, fontsize=14)
    if ylabel:
        ax.set_ylabel("Success rate (50 eval episodes)", color=TEXT, fontsize=14)


def smooth(mat, k=SMOOTH):
    """trailing mean over the last k evaluations of each seed (fewer at the start)."""
    c = np.cumsum(np.pad(mat, ((0, 0), (1, 0))), axis=1)
    idx = np.arange(1, mat.shape[1] + 1)
    lo = np.maximum(idx - k, 0)
    return (c[:, idx] - c[:, lo]) / (idx - lo)


def plot_curves(ax, data, methods):
    for m in methods:
        d = data.get(m)
        if d is None:
            continue
        x = d["steps"] / 1000
        sm = smooth(d["mat"])
        mu, sd = sm.mean(0), sm.std(0, ddof=DDOF)
        ax.fill_between(x, np.clip(mu - sd, 0, 1), np.clip(mu + sd, 0, 1), color=COLOR[m], alpha=0.15, linewidth=0)
        ax.plot(x, mu, color=COLOR[m], linewidth=2.8, label=label(m, len(d["seeds"])), solid_capstyle="round")


def ref_lines(ax, bc, paper_bc=False):
    ax.axhline(bc, color="#555555", linestyle=(0, (1, 1.6)), linewidth=2, label=f"BC teacher alone ({bc * 100:.0f}%)")
    if paper_bc:
        ax.axhline(PAPER_BC, color="#aaaaaa", linestyle=(0, (4, 3)), linewidth=1.6,
                   label=f"Paper BC (≈{PAPER_BC * 100:.0f}%)")


def legend_below(ax, ncol=2):
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=ncol, frameon=False, fontsize=12,
              handlelength=2.4, columnspacing=1.6)


EVAL_NOTE = ("IBRL and random-teacher variants are evaluated with their teacher/learner selection on "
             "(as in the IBRL paper); RLPD and RFT are learner only.")


def at(d, step, window=1):
    """mean/std over seeds of the success at `step` (mean of `window` evals ending there)."""
    idx = np.where(d["steps"] <= step)[0]
    if len(idx) == 0 or d["steps"][idx[-1]] != step:
        return None
    i = idx[-1]
    v = d["mat"][:, max(0, i - window + 1): i + 1].mean(1)
    return float(v.mean()), float(v.std(ddof=DDOF))


def fmt(x):
    return "–" if x is None else f"{x[0]:.2f} ± {x[1]:.2f}"


def bc_score():
    p = os.path.join(MAIN, "prereq/bc_state/final_eval.yaml")
    txt = open(p).read()
    return float(re.search(r"final_eval_100:\s*([\d.]+)", txt).group(1))


def ratio_summary(root, method):
    acts, boots, curves = [], [], []
    for s in SEEDS:
        d = os.path.join(root, method, f"seed{s}")
        if not os.path.exists(os.path.join(d, "train.log")):
            continue
        r = read_ratio(d)
        a = r["actor/bc_train"]
        acts += list(a.values())
        boots += list(r["actor/bootstrap_bc"].values())
        curves.append((np.array(sorted(a)), np.array([a[k] for k in sorted(a)]),
                       np.array([r["actor/bootstrap_bc"][k] for k in sorted(r["actor/bootstrap_bc"])])))
    return {"act_mean": float(np.mean(acts)), "boot_mean": float(np.mean(boots)), "curves": curves}


def main_report(out):
    os.makedirs(out, exist_ok=True)
    data = {m: collect(MAIN, m) for m in ["ibrl", "rlpd", "rft"]}
    bc = bc_score()

    fig, ax = plt.subplots(figsize=(8.4, 7.0), dpi=200)
    style(ax)
    plot_curves(ax, data, ["rlpd", "rft", "ibrl"])
    ref_lines(ax, bc, paper_bc=True)
    ax.axvline(300, color="#999999", linestyle=":", linewidth=1.2)
    ax.text(294, 0.72, "paper x-axis ends (300k)", color="#666666", fontsize=11, va="top", ha="right")
    for m, v in PAPER_300K.items():
        ax.scatter([300], [v], marker="*", s=260, color=COLOR[m], edgecolor="white", linewidth=1.2, zorder=5)
    ax.scatter([], [], marker="*", s=200, color="#999999", label="Paper value @300k (Fig. 4)")
    legend_below(ax)
    fig.suptitle(f"IBRL reproduction | Square (state) | Mean ± sample SD | Trailing {SMOOTH} evaluations per seed",
                 fontsize=14, color=TEXT)
    fig.text(0.5, 0.005, "IBRL is evaluated with its Q-filter selection on (the teacher can act, as in the IBRL paper);\n"
             "RLPD and RFT are learner only.", ha="center", va="bottom", fontsize=10, color="#666666")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(os.path.join(out, "square_state_curves.png"), bbox_inches="tight")
    plt.close(fig)

    # Q-filter usage
    rs = ratio_summary(MAIN, "ibrl")
    fig, ax = plt.subplots(figsize=(9.0, 4.4), dpi=200)
    style(ax)
    xs = rs["curves"][0][0]
    n = min(len(c[0]) for c in rs["curves"])
    act = np.stack([c[1][:n] for c in rs["curves"]]).mean(0)
    boot = np.stack([c[2][:n] for c in rs["curves"]]).mean(0)
    ax.plot(xs[:n] / 1000, act, color=COLOR["ibrl"], linewidth=2.8, label="Acting: P(choose teacher action)")
    ax.plot(xs[:n] / 1000, boot, color=COLOR["ibrl"], linewidth=2.8, linestyle=(0, (3, 2)),
            label="TD bootstrap: P(choose teacher action)")
    ax.axhline(0.5, color="#999999", linestyle=":", linewidth=1.4, label="0.5 (coin flip)")
    ax.set_ylabel("Fraction of teacher actions", color=TEXT, fontsize=14)
    legend_below(ax, ncol=3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, frameon=False, fontsize=11)
    fig.suptitle("IBRL soft Q filter (β=10) | Square (state) | Mean of 3 seeds", fontsize=14, color=TEXT)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "ibrl_qfilter_bc_ratio.png"), bbox_inches="tight")
    plt.close(fig)

    summary = {"bc_final_eval_100": bc, "qfilter_act_bc_ratio": rs["act_mean"],
               "qfilter_bootstrap_bc_ratio": rs["boot_mean"], "methods": {}}
    print("| method | 100k | 200k | 300k (paper) | 400k | 500k | last 5 evals |")
    print("|---|---|---|---|---|---|---|")
    for m in ["ibrl", "rlpd", "rft"]:
        d = data[m]
        last = d["steps"][-1]
        row = {k: at(d, k * 1000) for k in [100, 200, 300, 400, 500]}
        row["last5"] = at(d, last, 5)
        summary["methods"][m] = {str(k): v for k, v in row.items()} | {"last_step": int(last)}
        print(f"| {m} | {fmt(row[100])} | {fmt(row[200])} | {fmt(row[300])} ({PAPER_300K[m]}) | "
              f"{fmt(row[400])} | {fmt(row[500])} | {fmt(row['last5'])} |")
    print(f"BC final (100 ep) {bc:.2f} | paper ~{PAPER_BC}")
    print(f"Q filter: acting BC ratio {rs['act_mean']:.3f}, bootstrap BC ratio {rs['boot_mean']:.3f}")
    json.dump(summary, open(os.path.join(out, "summary_main.json"), "w"), indent=1)


def ablation_report(out):
    os.makedirs(out, exist_ok=True)
    data = {m: collect(MAIN, m) for m in ["ibrl", "rlpd", "rft"]}
    for m in ["ibrl_rand50", "ibrl_rand_matched"]:
        data[m] = collect(ABL, m)
    methods = ["ibrl", "ibrl_rand50", "ibrl_rand_matched", "rlpd", "rft"]
    bc = bc_score()

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15.5, 8.0), dpi=200, sharey=True)
    style(a1)
    style(a2, ylabel=False)
    a2.tick_params(labelleft=False)
    plot_curves(a1, data, ["rlpd", "rft", "ibrl", "ibrl_rand50"])
    ref_lines(a1, bc)
    a1.set_title("(a) Baselines and IBRL", fontsize=16, color=TEXT, pad=12)
    plot_curves(a2, data, ["ibrl", "ibrl_rand50", "ibrl_rand_matched"])
    ref_lines(a2, bc)
    a2.set_title("(b) Q filter vs random teacher choice", fontsize=16, color=TEXT, pad=12)
    legend_below(a1)
    legend_below(a2)
    fig.suptitle(f"Q-filter ablation | Square (state) | Mean ± sample SD | Trailing {SMOOTH} evaluations per seed",
                 fontsize=17, color=TEXT)
    fig.subplots_adjust(left=0.055, right=0.985, top=0.855, bottom=0.27, wspace=0.07)
    fig.text(0.5, 0.012, EVAL_NOTE, ha="center", va="bottom", fontsize=11, color="#666666")
    fig.savefig(os.path.join(out, "qfilter_ablation_curves.png"), bbox_inches="tight")
    plt.close(fig)

    # performance drop vs IBRL at checkpoints + area under the curve
    ref = data["ibrl"]
    print("| method | 100k | 200k | 300k | 400k | 500k | AUC (mean success over evals) | drop vs IBRL @500k |")
    print("|---|---|---|---|---|---|---|---|")
    summary = {}
    for m in methods:
        d = data[m]
        if d is None:
            continue
        n = min(len(d["steps"]), len(ref["steps"]))
        auc = d["mat"][:, :n].mean(1)
        row = {k: at(d, k * 1000) for k in [100, 200, 300, 400, 500]}
        drop = None
        if row[500] and at(ref, 500000):
            drop = at(ref, 500000)[0] - row[500][0]
        summary[m] = {str(k): v for k, v in row.items()} | {"auc": [float(auc.mean()), float(auc.std(ddof=DDOF))], "drop500": drop}
        print(f"| {m} | {fmt(row[100])} | {fmt(row[200])} | {fmt(row[300])} | {fmt(row[400])} | {fmt(row[500])} | "
              f"{auc.mean():.3f} ± {auc.std(ddof=DDOF):.3f} | {'–' if drop is None else f'{drop:+.2f}'} |")
    json.dump(summary, open(os.path.join(out, "summary_ablation.json"), "w"), indent=1)


TEACHER = "exps/reproduce/square_state_teacher"


def teacher_report(out):
    """Partial (stopped) strong-teacher sweep: hard vs soft Q filter vs random 50%, with learner-only eval."""
    os.makedirs(out, exist_ok=True)
    root = os.path.join(TEACHER, "strong")
    methods = ["ibrl_hard", "ibrl_soft", "ibrl_rand50"]
    names = {"ibrl_hard": "IBRL, hard Q filter (argmax)", "ibrl_soft": "IBRL, soft Q filter (β=10)",
             "ibrl_rand50": "IBRL, random 50% teacher"}
    mix = {m: collect(root, m) for m in methods}
    lrn = {m: collect(root, m, "eval_learner.csv") for m in methods}
    bc = bc_score()
    end = min(d["steps"][-1] for d in list(mix.values()) + list(lrn.values())) / 1000

    fig, axes = plt.subplots(1, 3, figsize=(20, 7.4), dpi=200)
    for ax, data, title in [(axes[0], mix, "(a) Evaluated with teacher selection on"),
                            (axes[1], lrn, "(b) Learner only (RL actor alone)")]:
        style(ax, xmax=end, ylabel=ax is axes[0])
        for m in methods:
            d = data[m]
            x = d["steps"] / 1000
            sm = smooth(d["mat"])
            mu, sd = sm.mean(0), sm.std(0, ddof=DDOF)
            ax.fill_between(x, np.clip(mu - sd, 0, 1), np.clip(mu + sd, 0, 1), color=COLOR[m], alpha=0.15, linewidth=0)
            ax.plot(x, mu, color=COLOR[m], linewidth=2.8, label=f"{names[m]} (n={len(d['seeds'])})")
        ref_lines(ax, bc)
        ax.set_title(title, fontsize=16, color=TEXT, pad=12)
    axes[1].tick_params(labelleft=True)

    ax = axes[2]
    style(ax, xmax=end, ylabel=False)
    for m in methods:
        curves = []
        for s in SEEDS:
            d = os.path.join(root, m, f"seed{s}")
            if os.path.exists(os.path.join(d, "train.log")):
                r = read_ratio(d)["actor/bc_train"]
                curves.append((np.array(sorted(r)), np.array([r[k] for k in sorted(r)])))
        n = min(len(c[0]) for c in curves)
        mat = np.stack([c[1][:n] for c in curves])
        x = curves[0][0][:n] / 1000
        mu, sd = mat.mean(0), mat.std(0, ddof=DDOF)
        ax.fill_between(x, np.clip(mu - sd, 0, 1), np.clip(mu + sd, 0, 1), color=COLOR[m], alpha=0.15, linewidth=0)
        ax.plot(x, mu, color=COLOR[m], linewidth=2.8, label=f"{names[m]} (n={len(curves)})")
    ax.set_ylabel("Fraction of executed teacher actions", color=TEXT, fontsize=14)
    ax.set_title("(c) How often the teacher acts (training)", fontsize=16, color=TEXT, pad=12)
    for a in axes:
        legend_below(a, ncol=1)
    fig.suptitle(f"Strong teacher (BC {bc * 100:.0f}%) | Square (state) | Mean ± sample SD over 2 seeds | "
                 f"Trailing {SMOOTH} evals | runs stopped at ~{end:.0f}k/500k", fontsize=16, color=TEXT)
    fig.subplots_adjust(left=0.045, right=0.99, top=0.85, bottom=0.27, wspace=0.16)
    fig.savefig(os.path.join(out, "teacher_strong_partial.png"), bbox_inches="tight")
    plt.close(fig)

    # table: last-5-eval mean at the common end, both eval modes, + teacher fraction
    print(f"| method | with teacher, last 5 evals ≤{end:.0f}k | learner only, last 5 evals | gap | 100k (with / learner) | 200k (with / learner) | 300k (with / learner) | teacher fraction (mean over training) |")
    print("|---|---|---|---|---|---|---|---|")
    summ = {}
    for m in methods:
        a, b = mix[m], lrn[m]
        ia = np.where(a["steps"] <= end * 1000)[0][-1]
        ib = np.where(b["steps"] <= end * 1000)[0][-1]
        va = a["mat"][:, ia - 4: ia + 1].mean(1)
        vb = b["mat"][:, ib - 4: ib + 1].mean(1)
        cps = []
        for k in [100, 200, 300]:
            x, y = at(a, k * 1000), at(b, k * 1000)
            cps.append(f"{x[0]:.2f} / {y[0]:.2f}")
        fr = []
        for s in SEEDS:
            d = os.path.join(root, m, f"seed{s}")
            if os.path.exists(os.path.join(d, "train.log")):
                fr += list(read_ratio(d)["actor/bc_train"].values())
        summ[m] = {"with": [float(va.mean()), float(va.std(ddof=DDOF))], "learner": [float(vb.mean()), float(vb.std(ddof=DDOF))],
                   "frac": float(np.mean(fr)), "per_seed_with": va.tolist(), "per_seed_learner": vb.tolist()}
        print(f"| {m} | {va.mean():.2f} ± {va.std(ddof=DDOF):.2f} | {vb.mean():.2f} ± {vb.std(ddof=DDOF):.2f} | "
              f"{va.mean() - vb.mean():+.2f} | {' | '.join(cps)} | {np.mean(fr):.3f} |")
    json.dump(summ, open(os.path.join(out, "summary_teacher_strong_partial.json"), "w"), indent=1)


if __name__ == "__main__":
    {"main": main_report, "ablation": ablation_report, "teacher": teacher_report}[sys.argv[1]](sys.argv[2])
