"""Figures for the deep-learning part: training curves and the tile-embedding map (PCA).

    python scripts/plot_dl.py --runs feature=results/dqn_feature learned=results/dqn_learned
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from mdplan import constants as C  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="name=run_dir ...")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    runs = dict(spec.split("=") for spec in a.runs)
    fig, ax = plt.subplots(figsize=(5, 3.4))
    for name, d in runs.items():
        with open(Path(d) / "curve.csv") as f:
            rows = list(csv.DictReader(f))
        ax.plot([int(r["step"]) for r in rows], [float(r["val_value"]) for r in rows], marker="o", ms=3, label=name)
    ax.set_xlabel("environment steps")
    ax.set_ylabel("validation value (greedy policy)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(Path(a.out) / "dqn_curves.png", dpi=160)

    import torch
    from sklearn.decomposition import PCA
    from mdplan.dqn import load_agent
    emb_runs = {n: d for n, d in runs.items() if (Path(d) / "best.pt").exists()}
    fig, axes = plt.subplots(1, len(emb_runs), figsize=(4.6 * len(emb_runs), 4.2), squeeze=False)
    for ax, (name, d) in zip(axes[0], emb_runs.items()):
        agent = load_agent(Path(d) / "best.pt", device="cpu")
        with torch.no_grad():
            tab = agent.net.enc.table().numpy()
        xy = PCA(2).fit_transform(tab)
        for i, (layer, tname) in enumerate(C.VOCAB):
            ax.scatter(*xy[i], c={"floor": "C2", "ore": "C1", "block": "C7"}[layer], s=30)
            ax.annotate(tname, xy[i], fontsize=6, xytext=(3, 3), textcoords="offset points")
        ax.set_title(f"tile embeddings ({name}), PCA", fontsize=9)
    fig.tight_layout()
    fig.savefig(Path(a.out) / "embeddings.png", dpi=160)
    print("wrote", Path(a.out) / "dqn_curves.png", "and", Path(a.out) / "embeddings.png")
