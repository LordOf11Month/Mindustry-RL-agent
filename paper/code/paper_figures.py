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
    """One landscape image, 2.6:1 (the usual 13 x 5 cm graphical-abstract shape), readable small:
    the game -> layout of one ore field (integer program) -> build order measured against a bound."""
    from matplotlib.patches import FancyArrowPatch
    from mdplan import constants as C, packing, routing
    from mdplan.baselines import run_episode
    from mdplan.env import MindustryEnv
    from mdplan.mapgen import generate_map
    from mdplan.regions import extract_regions
    from mdplan.tuned_rule import make_rule
    from mdplan.viz import draw_layout, map_image

    q = rows(RES / "opt" / "quality.csv")
    ref = np.array([float(r["cpsat_rate"]) for r in q])
    bnd = np.array([float(r["cpsat_bound"]) for r in q])
    proven = np.mean(np.array([r["cpsat_status"] == "OPTIMAL" for r in q]) | (ref >= bnd - 3e-5)) * 100

    fig = plt.figure(figsize=(7.8, 3.0))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 0.82, 1.35], wspace=0.30,
                          left=0.01, right=0.985, top=0.80, bottom=0.17)
    tkw = dict(fontsize=8.5, weight="bold", loc="left")
    skw = dict(fontsize=6.6, va="top", ha="left", color="0.25")

    # 1. the game: a generated map after a 30-minute plan
    params = json.loads((RES / "tuned_rule.json").read_text())["best"]
    env = MindustryEnv([48], rule_params=params)
    run_episode(env, make_rule(params), map_seed=48, seed=0)
    ax = fig.add_subplot(gs[0])
    ax.imshow(map_image(env.md.gmap, env.world), interpolation="nearest")
    ax.set_xticks([]), ax.set_yticks([])
    ax.set_title("1  The game", **tkw)
    ax.text(0, -0.04, "Place drills on ore, connect them with\nbelts to the core, and decide what to\n"
            "build when. 30 min, start: 200 copper.\nRed: drills, black: belts, green: presses.", transform=ax.transAxes, **skw)

    # 2. layout of one ore field, solved exactly
    g = generate_map(101)
    regs, _ = extract_regions(g)
    dist = routing.bfs_dist(g.buildable(), routing.core_ports(g))
    res = g.resource()
    r = max(regs, key=lambda r: r.size * (r.item == C.COPPER))
    p = packing.build_problem(g, r, dist, res=res).with_budget(200, 0)
    lay = packing.solve_cpsat(p, time_limit=10, workers=4)
    ax = fig.add_subplot(gs[1])
    draw_layout(ax, p, lay, res)
    ax.set_xticks([]), ax.set_yticks([])
    ax.set_title("2  Where to build", **tkw)
    ax.text(0, -0.04, f"Red: drills, \u2192: belts, \u2605: core.\nInteger program (no overlap, one\n"
            f"belt tree, budget): CP-SAT proves\nthe optimum in {proven:.0f}% (median 0.2 s).",
            transform=ax.transAxes, **skw)

    # 3. build order: planners against the proven upper bound
    L = level2()
    mb = bound_milp()
    ax = fig.add_subplot(gs[2])
    names = [("Value-per-copper rule", "Value-per-copper rule"), ("Tuned rule", "Tuned rule"),
             ("Look-ahead", "Look-ahead on tuned rule"), ("Network + look-ahead", "Network + look-ahead, depth 2")]
    pct = [np.mean([L[k][0][m] / mb[m] for m in TEST]) * 100 for _, k in names]  # as in the paper's table
    y = np.arange(len(names))
    bars = ax.barh(y, pct, color=["0.6", "C0", "C2", "C3"], height=0.5)
    for yi, (n, _), pc in zip(y, names, pct):
        ax.text(1, yi - 0.33, n, fontsize=7.2, va="bottom", ha="left")
        ax.text(pc - 2, yi, f"{pc:.0f}%", va="center", ha="right", fontsize=8, color="white", weight="bold")
    ax.axvline(100, c="k", ls="--", lw=1.2)
    ax.text(98.5, -0.62, "upper bound", fontsize=6.8, ha="right", va="top", color="0.1")
    ax.set_xlim(0, 104)
    ax.set_ylim(3.45, -0.75)
    ax.set_yticks([])
    ax.tick_params(axis="x", labelsize=6.5)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("score, % of the upper bound on 16 unseen maps\n"
                  "(bound from a relaxed model; no plan can beat it)", fontsize=6.6)
    for s_ in ("top", "right", "left"):
        ax.spines[s_].set_visible(False)
    ax.set_title("3  What to build when", **tkw)

    # arrows between the steps
    for x in (0.337, 0.592):
        fig.add_artist(FancyArrowPatch((x, 0.52), (x + 0.03, 0.52), transform=fig.transFigure,
                                       arrowstyle="-|>", mutation_scale=12, lw=1.6, color="0.3"))
    fig.suptitle("Factory building as two linked optimization problems (Mindustry)",
                 fontsize=10.5, weight="bold", y=0.975)
    fig.savefig(FIG / "graphical_abstract.png", dpi=340)
    fig.savefig(FIG / "graphical_abstract.pdf")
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
