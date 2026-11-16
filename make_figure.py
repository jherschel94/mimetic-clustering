import os
import sys

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import baselines as BL
import datasets as DS
from mimetic_clustering import MimeticClusteringSearch
from run_experiments import BMS, MC, blurring_mean_shift

plt.rcParams.update({"font.family": "sans-serif", "font.size": 8})
CMAP = plt.get_cmap("tab20")
SHORT = {
    "Ward (Silhouette)": "Ward",
    BMS: "Blurring MS",
    "HDBSCAN": "HDBSCAN",
    "K-Means (Elbow)": "k-means",
    "Spectral (Eigengap)": "Spectral",
    "Mean Shift": "Mean Shift",
    "Affinity Propagation": "Aff. Prop.",
    "Density Peaks": "Dens. Peaks",
}


def colours(labels):
    u = {l: i for i, l in enumerate(sorted(np.unique(labels)))}
    return [CMAP(u[l] % 20) if l >= 0 else (0.75, 0.75, 0.75, 1) for l in labels]


def pick_datasets(bench_dir, data, n_par=2, n_worst=2):
    sp = pd.read_csv(os.path.join(bench_dir, "strength_profile.csv"))
    sp = sp[sp.dataset.isin([d for d, (_, X, _) in data.items() if X.shape[1] == 2])]
    sp["margin"] = sp.mc_mean - sp.best_baseline_mean
    best = [d for d in ["spiral", "pathbased"] if d in sp.dataset.values]
    worst = [d for d in sp.sort_values("margin").dataset if d not in best][:n_worst]
    cand = sp[~sp.dataset.isin(best + worst) & (sp.best_baseline_mean < 0.999)]
    par = list(cand.assign(gap=cand.margin.abs()).sort_values(["gap", "dataset"]).dataset.head(n_par))
    return best + par + worst


def main():
    ap = argparse.ArgumentParser(description="Fig. 1 of the Mimetic Clustering paper.")
    ap.add_argument("--results", default=os.path.join(HERE, "results"))
    ap.add_argument("--datasets", nargs="*")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cap", type=int, default=1000)
    a = ap.parse_args()
    out = os.path.join(a.results, "figures")
    os.makedirs(out, exist_ok=True)
    data, _ = DS.load_benchmark("fraenti")
    names = a.datasets or pick_datasets(os.path.join(a.results, "benchmark_fraenti"), data)
    names = [d for d in names if d in data and data[d][1].shape[1] == 2]
    order = list(SHORT)

    columns = {}
    for name in names:
        _, X, y = data[name]
        Xs, ys = DS.prepare(X, y, a.seed, a.cap)
        mc = MimeticClusteringSearch(random_state=a.seed).fit(Xs)
        labels = {m: np.asarray(f()) for m, f in BL.established_methods(Xs, a.seed).items()}
        labels[BMS] = np.asarray(blurring_mean_shift(Xs, a.seed))
        aris = {m: adjusted_rand_score(ys, labels[m]) for m in order}
        mc_ari = adjusted_rand_score(ys, mc.labels_)
        top = max(list(aris.values()) + [mc_ari])
        star = lambda v: " *" if v >= top - 1e-9 else ""
        cols = [
            ("Ground truth", ys, f"k = {len(np.unique(ys))}"),
            (MC, mc.labels_, f"ARI {mc_ari:.2f}{star(mc_ari)} (k = {mc.n_clusters_})"),
        ]
        cols += [
            (SHORT[m], labels[m], f"ARI {aris[m]:.2f}{star(aris[m])} (k = {len(np.unique(labels[m]))})") for m in order
        ]
        columns[name] = (Xs, cols)

    n_rows = 2 + len(order)
    fig, ax = plt.subplots(n_rows, len(names), figsize=(1.9 * len(names), 1.75 * n_rows), squeeze=False)
    for i, name in enumerate(names):
        Xs, cols = columns[name]
        for j, (label, lab, text) in enumerate(cols):
            axis = ax[j, i]
            axis.scatter(Xs[:, 0], Xs[:, 1], c=colours(lab), s=4, linewidths=0)
            axis.set_title(f"{name}\n{text}" if j == 0 else text, fontsize=8)
            axis.set_xticks([])
            axis.set_yticks([])
            axis.set_aspect("equal", adjustable="datalim")
            if i == 0:
                axis.set_ylabel(label, fontsize=8)
    fig.tight_layout()
    for ext, kw in (("pdf", {}), ("png", {"dpi": 300})):
        fig.savefig(os.path.join(out, f"results_2d_all.{ext}"), bbox_inches="tight", **kw)
    print(f"Figure: {os.path.join(out, 'results_2d_all.pdf')} ({', '.join(names)})")


if __name__ == "__main__":
    main()
