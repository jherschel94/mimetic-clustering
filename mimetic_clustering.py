import time

import numpy as np
import networkx as nx
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from sklearn.neighbors import NearestNeighbors

__all__ = ["MimeticClustering", "MimeticClusteringSearch", "minmax_scale", "dbcv_score"]


def minmax_scale(X):
    X = np.asarray(X, dtype=float)
    return (X - X.min(axis=0)) / (X.max(axis=0) - X.min(axis=0) + 1e-8)


def dbcv_score(X, labels):
    from hdbscan.validity import validity_index

    if len(np.unique(labels)) < 2:
        return -1.0
    try:
        v = float(validity_index(np.asarray(X, dtype=np.float64), np.asarray(labels)))
        return v if np.isfinite(v) else -1.0
    except Exception:
        return -1.0


class MimeticClustering:
    def __init__(
        self,
        neighbor_frac=0.01,
        min_cluster_frac=0.01,
        imitation=True,
        scapegoat=True,
        adaptive_r0=True,
        beta=1.0,
        cap=1.5,
        growth=0.01,
        redistribution=0.1,
        singleton_grace=2,
        max_steps=200,
        patience=15,
        max_eval=40,
        random_state=0,
    ):
        self.neighbor_frac = neighbor_frac
        self.min_cluster_frac = min_cluster_frac
        self.imitation = imitation
        self.scapegoat = scapegoat
        self.adaptive_r0 = adaptive_r0
        self.beta = beta
        self.cap = cap
        self.growth = growth
        self.redistribution = redistribution
        self.singleton_grace = singleton_grace
        self.max_steps = max_steps
        self.patience = patience
        self.max_eval = max_eval
        self.random_state = random_state

    def _initial_parameters(self, X):
        n = len(X)
        m = int(np.clip(np.ceil(self.neighbor_frac * n), 5, n - 1))
        k_alpha = max(2, min(15, n))
        d, _ = NearestNeighbors(n_neighbors=min(max(m, k_alpha) + 1, n)).fit(X).kneighbors(X)
        radius = float(np.median(d[:, m]))
        span = float(np.mean(d[:, min(k_alpha, d.shape[1]) - 1]))
        alpha = float(np.clip(np.mean(d[:, 1]) / span, 0.01, 1.0)) if span > 0 else 0.08
        self._knn_1 = float(np.median(d[:, 1]))
        return radius, alpha

    def _n_large(self, X, r):
        n = len(X)
        thr = max(5, int(np.ceil(self.min_cluster_frac * n)))
        G = self._radius_graph(X, np.full(n, r), list(range(n)))
        return sum(len(c) >= thr for c in nx.connected_components(G))

    def _adapt_r0(self, X, r0):
        r, lower = r0, 0.5 * self._knn_1
        while self._n_large(X, r) < 2 and r * 0.8 >= lower:
            r *= 0.8
        return r

    @staticmethod
    def _radius_graph(centers, radii, active):
        act = np.asarray(active)
        G = nx.Graph()
        G.add_nodes_from(active)
        if len(act) < 2:
            return G
        pts, r = centers[act], radii[act]
        pairs = cKDTree(pts).query_pairs(r=2 * r.max(), output_type="ndarray")
        if len(pairs):
            dist = np.linalg.norm(pts[pairs[:, 0]] - pts[pairs[:, 1]], axis=1)
            ok = pairs[dist <= np.maximum(r[pairs[:, 0]], r[pairs[:, 1]])]
            G.add_edges_from((act[a], act[b]) for a, b in ok)
        return G

    @staticmethod
    def _density(nodes, centers):
        if len(nodes) == 1:
            return np.zeros(1)
        D = cdist(centers[nodes], centers[nodes])
        np.fill_diagonal(D, np.inf)
        return (1.0 / (1.0 + D)).sum(axis=1)

    @staticmethod
    def _pick(nodes, scores, centers, mode, rng):
        nodes = np.asarray(nodes)
        best = scores.max() if mode == "max" else scores.min()
        cand = nodes[np.isclose(scores, best, rtol=1e-9, atol=1e-12)]
        if len(cand) == 1:
            return int(cand[0])
        pts = centers[cand]
        dist = np.linalg.norm(pts - pts.mean(axis=0), axis=1)
        target = dist.max() if mode == "min" else dist.min()
        rem = cand[np.isclose(dist, target, rtol=1e-9, atol=1e-12)]
        return int(rem[0]) if len(rem) == 1 else int(rem[rng.integers(len(rem))])

    def _trajectory(self, X):
        rng = np.random.default_rng(self.random_state)
        n, dim = X.shape
        r0, alpha = self._initial_parameters(X)
        self.r0_adapted_ = False
        if self.adaptive_r0:
            r_new = self._adapt_r0(X, r0)
            self.r0_adapted_, r0 = r_new < r0, r_new
        r_max = float(self.cap) * r0
        growth = float(self.growth)
        centers = X.copy()
        radii = np.full(n, r0)
        active = list(range(n))
        age = {i: 0 for i in range(n)}
        snapshots, last, stable = [], -1, 0
        for _ in range(self.max_steps):
            G = self._radius_graph(centers, radii, active)
            comps = [list(c) for c in nx.connected_components(G)]
            snapshots.append(comps)
            stable = stable + 1 if len(comps) == last else 0
            last = len(comps)
            if stable >= self.patience or len(active) <= 1:
                break
            models, scapegoats = [], []
            for c in comps:
                if len(c) == 1:
                    age[c[0]] += 1
                    if self.scapegoat and age[c[0]] >= self.singleton_grace:
                        scapegoats.append(c[0])
                    continue
                s = self._density(c, centers)
                models.append(self._pick(c, s, centers, "max", rng))
                if self.scapegoat:
                    scapegoats.append(self._pick(c, s, centers, "min", rng))
            if self.imitation and models:
                act = np.array(active)
                M = centers[models]
                D = cdist(centers[act], M)
                nearest, dist = D.argmin(axis=1), D.min(axis=1)
                with np.errstate(divide="ignore", invalid="ignore"):
                    unit = np.nan_to_num((M[nearest] - centers[act]) / dist[:, None])
                step = alpha * (1.0 - np.exp(-self.beta * dist))[:, None] * unit
                is_model = np.isin(act, models)
                centers[act[~is_model]] += step[~is_model]
            if not scapegoats:
                for a in active:
                    radii[a] = min(radii[a] * (1.0 + growth), r_max)
                continue
            volume = 0.0
            for s in scapegoats:
                volume += radii[s] ** dim
                active.remove(s)
                age.pop(s, None)
            if active:
                share = self.redistribution * volume / len(active)
                for a in active:
                    radii[a] = min((radii[a] ** dim + share) ** (1.0 / dim), r_max)
        self.radius_, self.alpha_ = r0, alpha
        return snapshots

    def _labels(self, X, comps):
        n = len(X)
        thr = max(5, int(np.ceil(self.min_cluster_frac * n)))
        lab = np.full(n, -1)
        large = [c for c in comps if len(c) >= thr]
        for i, c in enumerate(large):
            lab[c] = i
        if not large:
            return np.zeros(n, dtype=int), 0
        known, unknown = np.where(lab >= 0)[0], np.where(lab < 0)[0]
        if len(unknown):
            _, nn = cKDTree(X[known]).query(X[unknown])
            lab[unknown] = lab[known[nn]]
        return lab, len(large)

    def _select(self, X, snapshots):
        labs, ks = zip(*(self._labels(X, c) for c in snapshots))
        first = {}
        for t, k in enumerate(ks):
            if k >= 2:
                first.setdefault(k, t)
        cand = list(first.values())
        if not cand:
            return len(labs) - 1, labs[-1], -1.0
        if len(cand) > self.max_eval:
            cand = [cand[i] for i in np.linspace(0, len(cand) - 1, self.max_eval).astype(int)]
        scores = [dbcv_score(X, labs[t]) for t in cand]
        best = int(np.argmax(scores))
        return cand[best], labs[cand[best]], scores[best]

    def fit(self, X, y=None):
        X = minmax_scale(X)
        snapshots = self._trajectory(X)
        self.selected_step_, self.labels_, self.dbcv_ = self._select(X, snapshots)
        self.n_steps_ = len(snapshots)
        self.n_clusters_ = len(np.unique(self.labels_))
        return self

    def fit_predict(self, X, y=None):
        return self.fit(X).labels_


class MimeticClusteringSearch:
    DEFAULT_GRID = [
        dict(neighbor_frac=nf, min_cluster_frac=mf) for nf in (0.005, 0.01, 0.02) for mf in (0.005, 0.01, 0.02)
    ]

    def __init__(self, grid=None, random_state=0, **common):
        self.grid = grid
        self.random_state = random_state
        self.common = common

    def fit(self, X, y=None):
        grid = self.grid or self.DEFAULT_GRID
        Xs = minmax_scale(X)
        best, self.scores_, self.results_ = None, [], []
        for params in grid:
            t = time.time()
            mc = MimeticClustering(random_state=self.random_state, **{**self.common, **params}).fit(X)
            score = dbcv_score(Xs, mc.labels_)
            self.scores_.append(score)
            self.results_.append(
                dict(
                    params=dict(params),
                    dbcv=score,
                    labels=mc.labels_,
                    n_clusters=mc.n_clusters_,
                    selected_step=mc.selected_step_,
                    n_steps=mc.n_steps_,
                    r0_adapted=mc.r0_adapted_,
                    time_s=time.time() - t,
                )
            )
            if best is None or score > best[0]:
                best = (score, params, mc)
        self.dbcv_, self.best_params_, self.best_estimator_ = best
        self.best_index_ = int(np.argmax(self.scores_))
        self.labels_ = self.best_estimator_.labels_
        self.n_clusters_ = self.best_estimator_.n_clusters_
        return self

    def fit_predict(self, X, y=None):
        return self.fit(X).labels_
