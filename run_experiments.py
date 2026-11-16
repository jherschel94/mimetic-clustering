import os
import sys

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import glob
import json
import subprocess
import time
import warnings

import networkx as nx
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.stats import friedmanchisquare, wilcoxon
from sklearn.cluster import HDBSCAN
from sklearn.metrics import adjusted_rand_score

try:
    from threadpoolctl import threadpool_limits

    threadpool_limits(1)
except Exception:
    pass
warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import baselines as BL
import datasets as DS
from mimetic_clustering import MimeticClustering, MimeticClusteringSearch, dbcv_score, minmax_scale

MC = "Mimetic Clustering"
MC_FIXED = "MC (no parameter selection)"
HDB_SEARCH = "HDBSCAN (DBCV search)"
BMS = "Blurring Mean Shift"
EXTRA = [MC_FIXED, HDB_SEARCH, BMS]
HDB_GRID = [dict(mcs=f, ms=s) for f in (0.01, 0.02, 0.05) for s in (3, 5, 10)]
CELLS = {
    "MC (imitation + scapegoating)": (True, True),
    "imitation only": (True, False),
    "scapegoating only": (False, True),
    "neither (static radius graph, same range)": (False, False),
}
FULL, IMIT, SCAPE, NONE = list(CELLS)
REF = "agent-free radius graph (wide range)"
SCALING_DATASETS = ["s1", "s2", "s3", "s4", "a1", "a2", "a3", "unbalance"]
BENCHMARKS = ["fraenti", "mirror"]
STAGES = ["benchmark", "ablation", "bms", "pca", "scaling"]
HEAVY = ("g2-16-", "g2-128-", "dim", "unbalance", "a1", "a2", "a3", "s3", "s4")
PCA_CONTROL_D = 50
TIE = 0.01
NEMENYI_Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def ari(y, labels):
    return float(adjusted_rand_score(y, labels))


def write_atomic(df, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path + ".tmp", index=False)
    os.replace(path + ".tmp", path)


def timed(fn):
    t = time.time()
    try:
        out, err = fn(), ""
    except Exception as e:
        out, err = None, repr(e)[:150]
    return out, time.time() - t, err


def result(method, y, labels, t, err=""):
    labels = np.zeros(len(y), dtype=int) if labels is None else np.asarray(labels)
    return dict(method=method, ari=ari(y, labels), k=len(np.unique(labels)), time_s=t, error=err)


def compare_diff(d, name):
    return dict(
        comparison=name,
        n=len(d),
        mean_diff=float(d.mean()),
        median_diff=float(d.median()),
        wins=int((d > TIE).sum()),
        ties=int((d.abs() <= TIE).sum()),
        losses=int((d < -TIE).sum()),
    )


def compare(a, b, name):
    return compare_diff(a - b, name)


def holm(p):
    p = np.asarray(p, float)
    adj, run = np.empty_like(p), 0.0
    for i, j in enumerate(np.argsort(p)):
        run = max(run, min(1.0, (len(p) - i) * p[j]))
        adj[j] = run
    return adj


def run_mc(X, y, seed):
    est, t, err = timed(lambda: MimeticClusteringSearch(random_state=seed).fit(X))
    if est is None:
        return [result(MC, y, None, t, err), result(MC_FIXED, y, None, t, err)], []
    best_ari = max(ari(y, r["labels"]) for r in est.results_)
    rows, diag = [result(MC, y, est.labels_, t)], []
    for i, r in enumerate(est.results_):
        a = ari(y, r["labels"])
        is_default = r["params"] == dict(neighbor_frac=0.01, min_cluster_frac=0.01)
        diag.append(
            dict(
                method=MC,
                config=i,
                p1=r["params"]["neighbor_frac"],
                p2=r["params"]["min_cluster_frac"],
                dbcv=r["dbcv"],
                k=r["n_clusters"],
                ari=a,
                selected_step=r["selected_step"],
                n_steps=r["n_steps"],
                r0_adapted=bool(r["r0_adapted"]),
                chosen=i == est.best_index_,
                is_default=is_default,
                best_ari_in_grid=best_ari,
            )
        )
        if is_default:
            rows.append(result(MC_FIXED, y, r["labels"], r["time_s"]))
    return rows, diag


def run_hdbscan_search(X, y):
    t0, diag, best = time.time(), [], None
    for i, g in enumerate(HDB_GRID):
        try:
            labels = HDBSCAN(min_cluster_size=max(5, round(g["mcs"] * len(X))), min_samples=g["ms"]).fit_predict(X)
        except Exception:
            labels = np.zeros(len(X), dtype=int)
        s = dbcv_score(X, labels)
        diag.append(
            dict(
                method=HDB_SEARCH,
                config=i,
                p1=g["mcs"],
                p2=g["ms"],
                dbcv=s,
                k=len(np.unique(labels)),
                ari=ari(y, labels),
            )
        )
        if best is None or s > best[0]:
            best = (s, i, labels)
    for d in diag:
        d["chosen"] = d["config"] == best[1]
        d["best_ari_in_grid"] = max(x["ari"] for x in diag)
    return [result(HDB_SEARCH, y, best[2], time.time() - t0)], diag


def run_baselines(X, y, seed):
    rows = []
    for name, fn in BL.established_methods(X, seed).items():
        labels, t, err = timed(fn)
        rows.append(result(name, y, labels, t, err))
    return rows


def blurring_mean_shift(X, seed, max_iter=100, factors=(0.5, 1.0, 2.0), max_eval=40):
    from scipy.sparse.csgraph import connected_components
    from sklearn.neighbors import NearestNeighbors

    X = np.asarray(X, dtype=float)
    n = len(X)
    m = int(np.clip(np.ceil(0.01 * n), 5, n - 1))
    tau = max(5, int(np.ceil(0.01 * n)))
    d = NearestNeighbors(n_neighbors=m + 1).fit(X).kneighbors(X)[0]
    r0, lower = float(np.median(d[:, m])), 0.5 * float(np.median(d[:, 1]))

    def large(Z, r):
        _, comp = connected_components(cdist(Z, Z) <= r, directed=False)
        ids, cnt = np.unique(comp, return_counts=True)
        return comp, ids[cnt >= tau]

    while len(large(X, r0)[1]) < 2 and r0 * 0.8 >= lower:
        r0 *= 0.8

    def labelling(comp, big):
        lab = -np.ones(n, dtype=int)
        for i, c in enumerate(big):
            lab[comp == c] = i
        if (lab < 0).any():
            known = np.where(lab >= 0)[0]
            near = known[np.argmin(cdist(X[lab < 0], X[known]), axis=1)]
            lab[lab < 0] = lab[near]
        return lab

    best = (-np.inf, np.zeros(n, dtype=int))
    for f in factors:
        s2 = 2 * (f * r0) ** 2
        Z, seen, cands = X.copy(), set(), []
        for _ in range(max_iter + 1):
            comp, big = large(Z, r0)
            if len(big) >= 2 and len(big) not in seen:
                seen.add(len(big))
                cands.append(labelling(comp, big))
            if len(np.unique(comp)) == 1:
                break
            W = np.exp(-cdist(Z, Z, "sqeuclidean") / s2)
            Zn = W @ Z / W.sum(1, keepdims=True)
            moved = np.linalg.norm(Zn - Z, axis=1).max()
            Z = Zn
            if moved < 1e-6:
                break
        if len(cands) > max_eval:
            cands = [cands[i] for i in np.linspace(0, len(cands) - 1, max_eval).astype(int)]
        for lab in cands:
            sc = dbcv_score(X, lab)
            if sc > best[0]:
                best = (sc, lab)
    return best[1]


def radius_graph_reference(X, seed=0, n_radii=60):
    X = minmax_scale(X)
    d, _ = cKDTree(X).query(X, k=2)
    pos = d[:, 1][d[:, 1] > 0]
    lo = np.percentile(pos, 50) if len(pos) else 0.001
    D = cdist(X[:200], X[:200])
    hi = max(np.percentile(D[D > 0], 25) if (D > 0).any() else 10 * lo, 1.5 * lo)
    tree, snaps = cKDTree(X), []
    for r in np.geomspace(lo, hi, n_radii):
        G = nx.Graph()
        G.add_nodes_from(range(len(X)))
        G.add_edges_from(tree.query_pairs(r, output_type="ndarray"))
        snaps.append([list(c) for c in nx.connected_components(G)])
    return MimeticClustering(random_state=seed)._select(X, snaps)[1]


def load(bench, name):
    data, _ = DS.load_benchmark(bench)
    return data[name]


def meta(suite, name, seed, Xs, ys, **kw):
    return dict(suite=suite, dataset=name, seed=seed, n=len(Xs), d=Xs.shape[1], k_true=len(np.unique(ys)), **kw)


def task_benchmark(out, bench, name, seed, cap):
    suite, X, y = load(bench, name)
    Xs, ys = DS.prepare(X, y, seed, cap)
    rows, diag = run_mc(Xs, ys, seed)
    hrows, hdiag = run_hdbscan_search(Xs, ys)
    rows += hrows + run_baselines(Xs, ys, seed)
    m = meta(suite, name, seed, Xs, ys, cap=cap)
    write_atomic(
        pd.DataFrame([{**m, **r} for r in rows]), os.path.join(out, f"benchmark_{bench}", "runs", f"{name}__{seed}.csv")
    )
    write_atomic(
        pd.DataFrame([{**m, **d} for d in diag + hdiag]),
        os.path.join(out, f"benchmark_{bench}", "diag", f"{name}__{seed}.csv"),
    )


def task_bms(out, bench, name, seeds, cap):
    suite, X, y = load(bench, name)
    rows = []
    for seed in range(seeds):
        Xs, ys = DS.prepare(X, y, seed, cap)
        labels, t, err = timed(lambda: blurring_mean_shift(Xs, seed))
        rows.append({**meta(suite, name, seed, Xs, ys, cap=cap), **result(BMS, ys, labels, t, err)})
    write_atomic(pd.DataFrame(rows), os.path.join(out, f"benchmark_{bench}", "runs_bms", f"{name}.csv"))


def task_ablation(out, bench, name, seed, cap):
    suite, X, y = load(bench, name)
    Xs, ys = DS.prepare(X, y, seed, cap)
    rows = []
    for v, (im, sc) in CELLS.items():
        est, t, err = timed(lambda: MimeticClustering(random_state=seed, imitation=im, scapegoat=sc).fit(Xs))
        r = result(v, ys, None if est is None else est.labels_, t, err)
        r["selected_step"] = -1 if est is None else est.selected_step_
        rows.append(r)
    labels, t, err = timed(lambda: radius_graph_reference(Xs, seed))
    rows.append({**result(REF, ys, labels, t, err), "selected_step": -1})
    m = meta(suite, name, seed, Xs, ys, cap=cap)
    write_atomic(
        pd.DataFrame([{**m, "variant": r.pop("method"), **r} for r in rows]),
        os.path.join(out, f"ablation_{bench}", "runs", f"{name}__{seed}.csv"),
    )


def task_pca(out, bench, name, seed, cap):
    DS.MAX_D = PCA_CONTROL_D
    suite, X, y = load(bench, name)
    Xs, ys = DS.prepare(X, y, seed, cap)
    rows, _ = run_mc(Xs, ys, seed)
    rows += run_baselines(Xs, ys, seed)
    m = meta(suite, name, seed, Xs, ys, cap=cap, d_orig=X.shape[1])
    write_atomic(
        pd.DataFrame([{**m, **r} for r in rows]),
        os.path.join(out, f"pca{PCA_CONTROL_D}_{bench}", "runs", f"{name}__{seed}.csv"),
    )


def task_scaling(out, name, n, seed):
    suite, X, y = load("fraenti", name)
    Xs, ys = DS.prepare(X, y, seed, n)
    rows, _ = run_mc(Xs, ys, seed)
    rows += run_baselines(Xs, ys, seed)
    m = meta(suite, name, seed, Xs, ys, n_target=n)
    write_atomic(
        pd.DataFrame([{**m, **r} for r in rows]), os.path.join(out, "scaling", "runs", f"{name}__{n}__{seed}.csv")
    )


def task_list(a):
    tasks = []
    for stage in a.stages:
        if stage == "scaling":
            if "fraenti" in a.benchmarks:
                for n in [x for x in SCALING_DATASETS if not a.datasets or x in a.datasets]:
                    for size in a.n_list:
                        for s in range(a.scaling_seeds):
                            tasks.append(
                                (
                                    ["scaling", "fraenti", n, str(s), str(size)],
                                    os.path.join(a.out, "scaling", "runs", f"{n}__{size}__{s}.csv"),
                                )
                            )
            continue
        for b in a.benchmarks:
            data, _ = DS.load_benchmark(b)
            names = sorted(
                (n for n in data if not a.datasets or n in a.datasets), key=lambda n: not n.startswith(HEAVY)
            )
            if stage == "bms":
                tasks += [
                    (["bms", b, n, str(a.seeds)], os.path.join(a.out, f"benchmark_{b}", "runs_bms", f"{n}.csv"))
                    for n in names
                ]
            elif stage == "pca":
                names = [n for n in names if data[n][1].shape[1] > DS.MAX_D]
                tasks += [
                    (["pca", b, n, str(s)], os.path.join(a.out, f"pca{PCA_CONTROL_D}_{b}", "runs", f"{n}__{s}.csv"))
                    for n in names
                    for s in range(a.seeds)
                ]
            else:
                tasks += [
                    ([stage, b, n, str(s)], os.path.join(a.out, f"{stage}_{b}", "runs", f"{n}__{s}.csv"))
                    for n in names
                    for s in range(a.seeds)
                ]
    return tasks


def run_tasks(a, tasks):
    todo = [t for t in tasks if not os.path.exists(t[1])]
    log(f"{len(tasks)} tasks, {len(tasks) - len(todo)} already done, {len(todo)} to run with {a.jobs} parallel jobs")
    logdir = os.path.join(a.out, "logs")
    os.makedirs(logdir, exist_ok=True)
    queue, running, failed, finished, t0, attempts = list(todo), {}, [], 0, time.time(), {}
    while queue or running:
        while queue and len(running) < a.jobs:
            args, path = queue.pop(0)
            attempts[tuple(args)] = attempts.get(tuple(args), 0) + 1
            lf = open(os.path.join(logdir, "__".join(args) + ".log"), "w")
            cmd = [sys.executable, os.path.abspath(__file__), "--out", a.out, "--cap", str(a.cap), "--task", *args]
            running[subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)] = (args, path, lf, time.time())
        time.sleep(0.5)
        for p in list(running):
            if p.poll() is None:
                continue
            args, path, lf, ts = running.pop(p)
            lf.close()
            if p.returncode == 0 and os.path.exists(path):
                finished += 1
                el = time.time() - t0
                eta = el / finished * (len(todo) - finished - len(failed))
                log(
                    f"[{finished}/{len(todo)}] {' '.join(args[:4])}  {time.time() - ts:.0f}s   elapsed {el / 3600:.1f} h, remaining ~{eta / 3600:.1f} h"
                )
            elif attempts[tuple(args)] < 2:
                log(f"{' '.join(args)} failed (exit {p.returncode}), retrying")
                queue.append((args, path))
            else:
                failed.append(args)
                log(f"{' '.join(args)} failed twice, skipped (see {logdir})")
    if failed:
        log(f"{len(failed)} tasks failed; run the same command again to retry them")


def collect(folder):
    files = sorted(glob.glob(os.path.join(folder, "*.csv")))
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True) if files else pd.DataFrame()


def block(title, df, index=True):
    return f"{title}\n```\n{df.round(4).to_string(index=index)}\n```\n"


def analyse_benchmark(a, b, md):
    out = os.path.join(a.out, f"benchmark_{b}")
    df = collect(os.path.join(out, "runs"))
    if not len(df):
        return
    bms = collect(os.path.join(out, "runs_bms"))
    if len(bms):
        df = pd.concat([df, bms[bms.dataset.isin(set(df.dataset))]], ignore_index=True)
    df.to_csv(os.path.join(out, "per_run.csv"), index=False)
    W = df.groupby(["dataset", "method"]).ari.mean().unstack()
    W.to_csv(os.path.join(out, "dataset_means.csv"))
    main = [m for m in W.columns if m not in EXTRA]
    M = W[main].dropna()
    R = M.rank(axis=1, ascending=False)
    ranks = pd.DataFrame(
        {"mean_rank": R.mean(), "mean_ari": M.mean(), "median_ari": M.median(), "n_best": (R == 1).sum()}
    ).sort_values("mean_rank")
    ranks.to_csv(os.path.join(out, "ranks.csv"))

    rows = []
    for fam, ms in (("main", [m for m in main if m != MC]), ("additional", [m for m in EXTRA if m in W])):
        ps = []
        for m in ms:
            d = (W[MC] - W[m]).dropna()
            ps.append(1.0 if np.allclose(d, 0) else float(wilcoxon(d).pvalue))
            rows.append({"family": fam, **compare_diff(d, f"MC vs {m}"), "p": ps[-1]})
        for r, adj in zip(rows[len(rows) - len(ms) :], holm(ps) if ps else []):
            r["p_holm"] = adj
    C = pd.DataFrame(rows)
    C.to_csv(os.path.join(out, "comparisons.csv"), index=False)

    fr = friedmanchisquare(*[M[c] for c in M.columns])
    k, N = M.shape[1], M.shape[0]
    cd = NEMENYI_Q05.get(k, np.nan) * np.sqrt(k * (k + 1) / (6 * N))

    comps = [m for m in main if m != MC]
    prof = []
    for ds, g in df[df.method.isin(main)].groupby("dataset"):
        P = g.pivot(index="seed", columns="method", values="ari")
        best = P[comps].max(axis=1)
        prof.append(
            dict(
                dataset=ds,
                seeds=len(P),
                mc_mean=P[MC].mean(),
                best_baseline_mean=best.mean(),
                seeds_mc_better=int((P[MC] > best + TIE).sum()),
                seeds_mc_worse=int((P[MC] < best - TIE).sum()),
            )
        )
    S = pd.DataFrame(prof).sort_values("seeds_mc_better", ascending=False)
    S.to_csv(os.path.join(out, "strength_profile.csv"), index=False)

    V = df.groupby(["method", "dataset"]).ari.std().groupby("method").mean().sort_values()
    V.rename("mean_std_over_seeds").to_csv(os.path.join(out, "variability.csv"))
    times = df.groupby("method").time_s.median().rename("median_time_s")

    lines = []
    dg = collect(os.path.join(out, "diag"))
    if len(dg):
        for meth, g in dg.groupby("method"):
            ch = g[g.chosen]
            hit = (ch.ari >= ch.best_ari_in_grid - TIE).mean()
            oracle = g.groupby(["dataset", "seed"]).best_ari_in_grid.first().groupby("dataset").mean().mean()
            lines.append(
                f"- {meth}: DBCV choice within {TIE} ARI of the best grid configuration in {hit:.0%} of runs; "
                f"mean ARI chosen {ch.groupby('dataset').ari.mean().mean():.3f}, best in hindsight {oracle:.3f}"
            )
        st = dg[(dg.method == MC) & dg.chosen].selected_step
        lines.append(
            f"- selected snapshot of MC: step 0 in {(st == 0).mean():.0%}, step 1 in {(st == 1).mean():.0%}, "
            f"later in {(st > 1).mean():.0%} of runs"
        )
        per_ds = dg[(dg.method == MC) & dg.chosen].groupby("dataset").selected_step.apply(lambda s: (s > 1).mean())
        lines.append(
            "- datasets with later steps in most runs: "
            + ", ".join(per_ds[per_ds > 0.5].sort_values(ascending=False).index)
        )

    md.append(f"\n## Benchmark {b}: {W.shape[0]} datasets, {df.seed.nunique()} seeds\n")
    md.append(block("Main ranking (MC and the seven established methods):", ranks))
    md.append(
        block("MC vs every method (Wilcoxon signed-rank over dataset means, Holm within family):", C, index=False)
    )
    md.append(
        f"Friedman test ({k} methods, {N} datasets): chi2 = {fr.statistic:.2f}, p = {fr.pvalue:.2g}; "
        f"Nemenyi critical difference (alpha 0.05) = {cd:.2f}\n\n"
    )
    md.append(
        block(
            "Datasets on which MC beats the best established method in at least 8 seeds:",
            S[S.seeds_mc_better >= 8],
            index=False,
        )
    )
    md.append(
        block("Mean ARI and median runtime per method:", pd.DataFrame({"mean_ari": W.mean(), "median_time_s": times}))
    )
    md.append(block("Mean standard deviation of the ARI across seeds:", V.to_frame()))
    md.append("Parameter selection and snapshots:\n" + "\n".join(lines) + "\n")
    analyse_bms(b, W, md)
    analyse_pca(a, b, df, md)


def analyse_bms(b, W, md):
    if BMS not in W:
        return
    d = (W[MC] - W[BMS]).dropna().sort_values()
    groups = {"overlap subset": d.index.str.match(DS.OVERLAP)} if b == "fraenti" else {}
    text = "".join(f"- {g}: MC minus BMS = {d[mask].mean():+.3f}\n" for g, mask in groups.items())
    md.append(block(f"MC minus blurring mean shift per dataset ({b}):", d.to_frame("diff")) + text)


def analyse_pca(a, b, df, md):
    pc = collect(os.path.join(a.out, f"pca{PCA_CONTROL_D}_{b}", "runs"))
    if not len(pc):
        return
    names = sorted(set(pc.dataset))
    meths = [m for m in pc.method.unique() if m in set(df.method)]
    A = df[df.dataset.isin(names) & df.method.isin(meths)].groupby(["dataset", "method"]).ari.mean().unstack()
    B = pc[pc.method.isin(meths)].groupby(["dataset", "method"]).ari.mean().unstack()
    main = [m for m in meths if m not in EXTRA]
    T = pd.DataFrame(
        {
            "ARI, PCA 20": A.mean(),
            f"ARI, PCA {PCA_CONTROL_D}": B.mean(),
            "rank, PCA 20": A[main].rank(axis=1, ascending=False).mean(),
            f"rank, PCA {PCA_CONTROL_D}": B[main].rank(axis=1, ascending=False).mean(),
        }
    )
    T.to_csv(os.path.join(a.out, f"pca{PCA_CONTROL_D}_{b}", "pca_control.csv"))
    md.append(block(f"PCA control ({len(names)} datasets with more than 20 features):", T))


def analyse_ablation(a, b, md):
    out = os.path.join(a.out, f"ablation_{b}")
    df = collect(os.path.join(out, "runs"))
    if not len(df):
        return
    df.to_csv(os.path.join(out, "per_run.csv"), index=False)
    W = df.groupby(["dataset", "variant"]).ari.mean().unstack().dropna()
    W.to_csv(os.path.join(out, "dataset_means.csv"))
    subsets = [("all", W)]
    ov = W[W.index.str.match(DS.OVERLAP)]
    if len(ov) >= 5:
        subsets.append(("overlap", ov))
    rows = []
    for label, S in subsets:
        for r in [
            compare(S[FULL], S[SCAPE], "imitation effect (scapegoating on)"),
            compare(S[IMIT], S[NONE], "imitation effect (scapegoating off)"),
            compare(S[FULL], S[IMIT], "scapegoating effect (imitation on)"),
            compare(S[SCAPE], S[NONE], "scapegoating effect (imitation off)"),
            compare_diff(S[FULL] - S[IMIT] - (S[SCAPE] - S[NONE]), "interaction"),
            compare(S[FULL], S[NONE], "MC vs static radius graph, same range"),
            compare(S[FULL], S[REF], "MC vs agent-free radius graph, wide range"),
        ]:
            rows.append({"subset": label, **r})
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(out, "effects.csv"), index=False)
    st = df[df.variant == FULL].selected_step
    md.append(f"\n## Ablation {b}\n")
    md.append(block("Effects (mean ARI difference, W/T/L over datasets):", T, index=False))
    md.append(
        f"Selected step of MC (fixed fractions): step 0 in {(st == 0).mean():.0%}, step 1 in {(st == 1).mean():.0%}, later in {(st > 1).mean():.0%} of runs\n"
    )


def analyse_scaling(a, md):
    out = os.path.join(a.out, "scaling")
    d = collect(os.path.join(out, "runs"))
    if not len(d):
        return
    d.to_csv(os.path.join(out, "per_run.csv"), index=False)
    d = d[d.k > 0]
    slopes = []
    for m, g in d.groupby("method"):
        if g.n_target.nunique() > 1:
            slopes.append(
                dict(
                    method=m,
                    slope_k=np.polyfit(np.log(g.n_target), np.log(g.k / g.k_true), 1)[0],
                    slope_runtime=np.polyfit(np.log(g.n_target), np.log(g.time_s.clip(lower=1e-4)), 1)[0],
                )
            )
    Sl = pd.DataFrame(slopes).set_index("method")
    Sl.to_csv(os.path.join(out, "scaling_slopes.csv"))
    Rt = d.groupby(["method", "n_target"]).time_s.median().unstack()
    Rt.to_csv(os.path.join(out, "median_runtime.csv"))
    md.append("\n## Scaling\n")
    md.append(block("Log-log slopes against n (0 = independent of n):", Sl))
    md.append(block("Median runtime per run in seconds:", Rt))


def analyse(a):
    md = [f"# Results ({time.strftime('%Y-%m-%d %H:%M')})\n"]
    for b in a.benchmarks:
        analyse_benchmark(a, b, md)
        analyse_ablation(a, b, md)
    analyse_scaling(a, md)
    with open(os.path.join(a.out, "SUMMARY.md"), "w") as f:
        f.write("\n".join(md))
    log(f"Summary: {os.path.join(a.out, 'SUMMARY.md')}")


def main():
    ap = argparse.ArgumentParser(description="Experiments of the Mimetic Clustering paper.")
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    ap.add_argument("--jobs", type=int, default=max(1, min(8, (os.cpu_count() or 2) // 2)))
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--scaling-seeds", type=int, default=5)
    ap.add_argument("--cap", type=int, default=1000)
    ap.add_argument("--stages", nargs="*", default=STAGES, choices=STAGES)
    ap.add_argument("--benchmarks", nargs="*", default=BENCHMARKS, choices=BENCHMARKS)
    ap.add_argument("--datasets", nargs="*")
    ap.add_argument("--quick", action="store_true", help="smoke test: 1 seed, 4 datasets, n <= 400")
    ap.add_argument("--analyse-only", action="store_true")
    ap.add_argument("--task", nargs="+", help=argparse.SUPPRESS)
    a = ap.parse_args()
    a.n_list = [250, 500, 1000, 2000]

    if a.task:
        kind, bench, name, seed = a.task[:4]
        if kind == "benchmark":
            task_benchmark(a.out, bench, name, int(seed), a.cap)
        elif kind == "ablation":
            task_ablation(a.out, bench, name, int(seed), a.cap)
        elif kind == "bms":
            task_bms(a.out, bench, name, int(seed), a.cap)
        elif kind == "pca":
            task_pca(a.out, bench, name, int(seed), a.cap)
        elif kind == "scaling":
            task_scaling(a.out, name, int(a.task[4]), int(seed))
        return

    if a.quick:
        a.seeds, a.scaling_seeds, a.cap, a.n_list = 1, 1, 400, [250, 400]
        a.datasets = a.datasets or ["spiral", "flame", "s1", "atom"]
        a.out = a.out.rstrip("/") + "_quick"
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "run_config.json"), "w") as f:
        json.dump(
            {k: v for k, v in vars(a).items() if k != "task"}
            | {"python": sys.version.split()[0], "started": time.strftime("%Y-%m-%d %H:%M:%S")},
            f,
            indent=2,
        )
    if not a.analyse_only:
        run_tasks(a, task_list(a))
    analyse(a)


if __name__ == "__main__":
    main()
