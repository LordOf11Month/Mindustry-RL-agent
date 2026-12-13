"""Figures and LaTeX tables of the optimization paper (paper/). Reads only result files, except
the graphical abstract, which replays one tuned-rule game (0.5 s) to draw a finished map.

    python paper/code/paper_figures.py            # everything
    python paper/code/paper_figures.py tables     # only paper/generated/*.tex
"""
import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FIG = ROOT / "paper" / "figures"
GEN = ROOT / "paper" / "generated"
RES = ROOT / "results"
TEST = range(48, 64)


def rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def per_map(path, col="value"):
    return {int(r["map"]): float(r[col]) for r in rows(path) if r["map"].isdigit()}


def bound_milp():
    """Best (lowest) MILP bound per map over all runs that exist."""
    b = per_map(RES / "bounds.csv", "milp_bound")
    long = RES / "paper" / "bound_long.csv"
    if long.exists():
        for m, v in per_map(long, "milp_bound").items():
            b[m] = min(b[m], v)
    return b


def level2():
    """name -> (per-map dict on test maps, seconds per game or None, short note)."""
    ev = RES / "eval.csv"
    T = RES / "tuned"
    out = {
        "Random valid action": (per_map(ev, "random"), None),
        "Greedy (nearest region)": (per_map(ev, "greedy"), None),
        "DQN (reinforcement learning)": (per_map(ev, "dqn_learned"), None),
        "Value-per-copper rule": (per_map(ev, "cost_ratio"), None),
        "Tuned rule": (per_map(T / "test_moderule.csv"), 0.4),
        "Policy network alone": (per_map(T / "test_modenet.csv"), None),
        "Look-ahead on tuned rule": (per_map(T / "lookahead_test.csv"), None),
        "Network + look-ahead, depth 1": (per_map(T / "test_modesearchdepth1.csv"), None),
        "Network + look-ahead, depth 2": (per_map(T / "test_modesearchdepth2beam2.csv"), None),
    }
    for name, f in (("Policy network alone", "test_modenet.csv"),
                    ("Network + look-ahead, depth 1", "test_modesearchdepth1.csv"),
                    ("Network + look-ahead, depth 2", "test_modesearchdepth2beam2.csv")):
        out[name] = (out[name][0], float(np.mean([float(r["seconds"]) for r in rows(T / f)])))
    return out


def tex_level2():
    L = level2()
    lp = per_map(RES / "bounds.csv", "lp_bound")
    mb = bound_milp()
    lines = [r"\begin{tabular}{lrrr}", r"\toprule",
             r"Method & Mean value & \% of MILP bound & s/game \\", r"\midrule"]
    for name, (d, sec) in L.items():
        v = np.array([d[m] for m in TEST])
        pct = np.mean([d[m] / mb[m] for m in TEST]) * 100
        s = "--" if sec is None else (f"{sec:.1f}" if sec < 10 else f"{sec:.0f}")
        lines.append(f"{name} & {v.mean() / 1000:.1f}k & {pct:.1f} & {s} \\\\")
    lines += [r"\midrule",
              f"MILP upper bound (one action/step) & {np.mean([mb[m] for m in TEST]) / 1000:.1f}k & 100.0 & -- \\\\",
              f"LP upper bound & {np.mean([lp[m] for m in TEST]) / 1000:.1f}k & "
              f"{np.mean([lp[m] / mb[m] for m in TEST]) * 100:.1f} & -- \\\\",
              r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def tex_quality():
    q = rows(RES / "opt" / "quality.csv")
    ref = np.array([float(r["cpsat_rate"]) for r in q])
    lines = [r"\begin{tabular}{lrrr}", r"\toprule",
             r"Method & Rate / CP-SAT & Equal to CP-SAT & Median time \\", r"\midrule"]
    t = np.array([float(r["cpsat_s"]) for r in q])
    lines.append(f"CP-SAT (10 s, 4 threads) & 1.000 & 100\\% & {np.median(t):.2f} s \\\\")
    for m, name in (("sa", "Simulated annealing"), ("greedy", "Greedy tree growth"), ("lagrangian", "Straight belts (Lagrangian)")):
        r_ = np.array([float(r[f"{m}_rate"]) for r in q]) / ref
        t = np.array([float(r[f"{m}_s"]) for r in q])
        lines.append(f"{name} & {r_.mean():.3f} & {(r_ >= 1 - 1e-9).mean() * 100:.0f}\\% & "
                     f"{np.median(t) * 1000:.0f} ms \\\\" if np.median(t) >= 0.01 else
                     f"{name} & {r_.mean():.3f} & {(r_ >= 1 - 1e-9).mean() * 100:.0f}\\% & "
                     f"{np.median(t) * 1000:.1f} ms \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def key(r):
    return tuple(int(float(r[k])) for k in ("map", "region", "budget_cu", "budget_gr"))


def instance_keys():
    """The instances of results/opt/quality.csv (budgets where some drill can be connected)."""
    return {key(r): float(r["cpsat_rate"]) for r in rows(RES / "opt" / "quality.csv")}


def tex_formulation():
    f = RES / "paper" / "formulation.csv"
    if not f.exists():
        return r"\textit{(formulation experiment not finished)}"
    keys = instance_keys()
    q = [r for r in rows(f) if key(r) in keys]
    lines = [r"\begin{tabular}{lrrrr}", r"\toprule",
             r"Tree constraint & Proven & Mean time & Wins & Bound gap \\", r"\midrule"]
    for conn, name in (("depth", "Depth labels (MTZ)"), ("flow", "Single-commodity flow")):
        other = "flow" if conn == "depth" else "depth"
        st = np.array([r[f"{conn}_status"] == "OPTIMAL" for r in q])
        t = np.array([float(r[f"{conn}_s"]) for r in q])
        rate = np.array([float(r[f"{conn}_rate"]) for r in q])
        orate = np.array([float(r[f"{other}_rate"]) for r in q])
        bnd = np.array([float(r[f"{conn}_bound"]) for r in q])
        gap = np.where(rate > 0, bnd / np.maximum(rate, 1e-9) - 1, 0)
        lines.append(f"{name} & {st.mean() * 100:.1f}\\% & {t.mean():.2f} s & {(rate > orate + 1e-9).sum()} & "
                     f"{gap[~st].mean() * 100 if (~st).any() else 0:.0f}\\% \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def numbers():
    """Single numbers quoted in the text, as \\newcommand macros."""
    q = rows(RES / "opt" / "quality.csv")
    ref = np.array([float(r["cpsat_rate"]) for r in q])
    st = np.array([r["cpsat_status"] for r in q])
    bnd = np.array([float(r["cpsat_bound"]) for r in q])
    lp = np.array([float(r["lp_bound"]) for r in q])
    proven = (st == "OPTIMAL") | (ref >= bnd - 3e-5)  # bound adds at most budget/(20000*1000)
    cands = np.array([float(r["candidates"]) for r in q])
    N = {"NInst": len(q), "NRegions": len({(r["map"], r["region"]) for r in q}),
         "ProvenPct": f"{proven.mean() * 100:.1f}",
         "LPGapMean": f"{(lp / ref - 1).mean() * 100:.0f}", "LPGapMedian": f"{np.median(lp / ref - 1) * 100:.0f}",
         "UnprovenGap": f"{(bnd[~proven] / ref[~proven] - 1).mean() * 100:.0f}",
         "CandMin": int(cands.min()), "CandMed": f"{np.median(cands):g}", "CandMax": int(cands.max())}
    sa = RES / "paper" / "sa_seeds.csv"
    if sa.exists():
        ik = instance_keys()
        s = [r for r in rows(sa) if key(r) in ik]
        x = np.array([ik[key(r)] for r in s])
        keys = [k for k in s[0] if k.startswith("sa")]
        means = [np.mean([float(r[k]) for r in s] / x) for k in keys]
        best = np.mean(np.array([max(float(r[k]) for k in keys) for r in s]) / x)
        N.update({"SASeeds": len(keys), "SAMean": f"{np.mean(means):.3f}", "SAStd": f"{np.std(means):.3f}",
                  "SABestOf": f"{best:.3f}"})
    tl = RES / "paper" / "timelimit.csv"
    if tl.exists():
        t = rows(tl)
        N.update({"TLN": len(t), "TLProven": sum(r["status_60s"] == "OPTIMAL" for r in t),
                  "TLRateProven": sum(float(r["bound_60s"]) <= float(r["rate_60s"]) + 3e-5 for r in t),
                  "TLGapTen": f"{np.mean([float(r['bound_10s']) / float(r['rate_10s']) - 1 for r in t if float(r['rate_10s']) > 0]) * 100:.0f}",
                  "TLMaxImp": f"{max(float(r['rate_60s']) / float(r['rate_10s']) - 1 for r in t if float(r['rate_10s']) > 0) * 100:.1f}",
                  "TLImproved": sum(float(r["rate_60s"]) > float(r["rate_10s"]) + 1e-9 for r in t),
                  "TLGap": f"{np.mean([float(r['bound_60s']) / float(r['rate_60s']) - 1 for r in t if float(r['rate_60s']) > 0]) * 100:.0f}"})
    mb = bound_milp()
    tuned = json.loads((RES / "tuned_rule.json").read_text())["best"]
    N.update({"MILPBound": f"{np.mean([mb[m] for m in TEST]) / 1000:.1f}k",
              **{"P" + {"a": "a", "k": "k", "c0": "cz", "up": "up", "cu_bonus": "cu", "presses": "presses"}[k]: v
                 for k, v in tuned.items()}})
    return "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in N.items())


def make_tables():
    GEN.mkdir(parents=True, exist_ok=True)
    (GEN / "tab_level2.tex").write_text(tex_level2() + "\n")
    (GEN / "tab_quality.tex").write_text(tex_quality() + "\n")
    (GEN / "tab_formulation.tex").write_text(tex_formulation() + "\n")
    (GEN / "numbers.tex").write_text(numbers() + "\n")
    print("wrote", *sorted(p.name for p in GEN.iterdir()))


def fig_level2():
    L = level2()
    mb = bound_milp()
    show = [("Value-per-copper rule", "C7"), ("Tuned rule", "C0"), ("Look-ahead on tuned rule", "C2"),
            ("Network + look-ahead, depth 2", "C3")]
    order = sorted(TEST, key=lambda m: mb[m])
    x = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(7.0, 3.0))
    w = 0.2
    for i, (name, c) in enumerate(show):
        d = L[name][0]
        ax.bar(x + (i - 1.5) * w, [d[m] / 1000 for m in order], w, color=c, label=name)
    ax.plot(x, [mb[m] / 1000 for m in order], "k_", ms=14, mew=2, label="MILP upper bound")
    ax.set_xticks(x)
    ax.set_xticklabels([str(m) for m in order], fontsize=7)
    ax.set_xlabel("held-out map (sorted by bound)")
    ax.set_ylabel("weighted items (thousands)")
    ax.legend(fontsize=7, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "level2_maps.pdf")
    plt.close(fig)


def fig_graphical_abstract():
    from mdplan import constants as C, packing, routing
    from mdplan.baselines import run_episode
    from mdplan.env import MindustryEnv
    from mdplan.mapgen import generate_map
    from mdplan.regions import extract_regions
    from mdplan.tuned_rule import make_rule
    from mdplan.viz import draw_layout, map_image

    fig = plt.figure(figsize=(15, 4.8))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.0, 0.7, 1.25, 1.2], wspace=0.65)

    # 1. generated map after a 30-minute plan
    params = json.loads((RES / "tuned_rule.json").read_text())["best"]
    env = MindustryEnv([48], rule_params=params)
    run_episode(env, make_rule(params), map_seed=48, seed=0)
    ax = fig.add_subplot(gs[0])
    ax.imshow(map_image(env.md.gmap, env.world), interpolation="nearest")
    ax.set_title("1. Generated 48x48 map after a 30-min plan\n(red drills, black belts, green presses, core)", fontsize=10)
    ax.set_xticks([]), ax.set_yticks([])

    # 2. one region solved exactly
    g = generate_map(101)
    regs, _ = extract_regions(g)
    dist = routing.bfs_dist(g.buildable(), routing.core_ports(g))
    res = g.resource()
    r = max(regs, key=lambda r: r.size * (r.item == C.COPPER))
    p = packing.build_problem(g, r, dist, res=res).with_budget(200, 0)
    lay = packing.solve_cpsat(p, time_limit=10, workers=4)
    ax = fig.add_subplot(gs[1])
    draw_layout(ax, p, lay, res)
    ax.set_title(f"2. Level 1: 0-1 ILP per region\n(drills + conveyor tree, CP-SAT)\n"
                 f"{lay.rate:.2f} items/s for {lay.total_cu} Cu", fontsize=10)

    # 3. text box with the two problems
    ax = fig.add_subplot(gs[2])
    ax.axis("off")
    txt = ("Level 1: layout of one region\n"
           r" max $\sum_p \rho_p x_p$  (0-1 ILP)" "\n"
           " s.t. set packing, drill-belt\n"
           "  adjacency, belt tree (MTZ),\n"
           "  belt capacity, Cu/graphite budget\n"
           " -> CP-SAT exact; greedy, SA,\n    straight-belt heuristics\n\n"
           "Level 2: build order, 60 x 30 s\n"
           " which region/layout/press when,\n"
           "  spending limited by income\n"
           " -> relaxed MILP: upper bound\n"
           " -> rules, look-ahead,\n"
           "    network + look-ahead")
    ax.text(0.0, 0.5, txt, fontsize=8.3, va="center", family="monospace",
            bbox=dict(boxstyle="round", fc="#f3f3f3", ec="0.6"))
    ax.set_title("3. Two coupled optimization problems", fontsize=10)

    # 4. results
    L = level2()
    mb = bound_milp()
    ax = fig.add_subplot(gs[3])
    names = [("Value/Cu rule", "Value-per-copper rule"), ("Tuned rule", "Tuned rule"),
             ("Look-ahead", "Look-ahead on tuned rule"), ("Net + look-ahead", "Network + look-ahead, depth 2")]
    vals = [np.mean([L[k][0][m] for m in TEST]) / 1000 for _, k in names]
    bars = ax.barh([n for n, _ in names], vals, color=["C7", "C0", "C2", "C3"])
    b = np.mean([mb[m] for m in TEST]) / 1000
    ax.axvline(b, c="k", ls="--")
    ax.text(b - 1, -0.65, f"upper bound {b:.1f}k ", fontsize=8.5, va="bottom", ha="right")
    pct = [np.mean([L[k][0][m] / mb[m] for m in TEST]) * 100 for _, k in names]  # as in the table
    for bar, v, pc in zip(bars, vals, pct):
        ax.text(v - 1.5, bar.get_y() + bar.get_height() / 2, f"{v:.1f}k ({pc:.0f}%)", va="center",
                ha="right", fontsize=8.5, color="white", weight="bold")
    ax.set_xlim(0, b * 1.12)
    ax.set_ylim(3.6, -0.9)
    ax.set_xlabel("mean weighted items on 16 held-out maps (k)")
    ax.set_title("4. Result: plans vs. proven upper bound", fontsize=10)
    fig.suptitle("Factory layout and build-order optimization in a Mindustry-like game", fontsize=13, y=1.02)
    fig.savefig(FIG / "graphical_abstract.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIG / "graphical_abstract.pdf", bbox_inches="tight")
    plt.close(fig)


def copy_opt_figures():
    for name in ("quality.png", "budget.png", "layouts.png"):
        shutil.copy(RES / "opt" / name, FIG / name)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    make_tables()
    if what == "all":
        copy_opt_figures()
        fig_level2()
        fig_graphical_abstract()
        print("figures in", FIG)
