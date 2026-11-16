import numpy as np
from scipy.linalg import eigh
from scipy.sparse.csgraph import laplacian
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import (
    KMeans,
    HDBSCAN,
    SpectralClustering,
    MeanShift,
    AffinityPropagation,
    AgglomerativeClustering,
    estimate_bandwidth,
)
from sklearn.metrics import silhouette_score
from sklearn.neighbors import kneighbors_graph

MAX_K = 40


def _elbow(x, y):
    x, y = (np.asarray(x, float), np.asarray(y, float))
    p1, v1 = (np.array([x[0], y[0]]), np.array([x[-1] - x[0], y[-1] - y[0]]))
    nv = np.linalg.norm(v1)
    d = [abs(v1[0] * (yy - y[0]) - v1[1] * (xx - x[0])) / nv if nv > 0 else 0 for xx, yy in zip(x, y)]
    return int(x[int(np.argmax(d))])


def kmeans_elbow(X, seed, max_k=MAX_K):
    ks = list(range(2, min(max_k, len(X) - 1) + 1))
    inert = [KMeans(k, random_state=42, n_init=10).fit(X).inertia_ for k in ks]
    return KMeans(_elbow(ks, inert), random_state=seed, n_init=10).fit_predict(X)


def spectral_eigengap(X, seed, max_k=MAX_K):
    A = kneighbors_graph(X, n_neighbors=max(1, min(15, len(X) - 1)), mode="connectivity", include_self=True)
    vals = eigh(laplacian(0.5 * (A + A.T), normed=True).toarray(), eigvals_only=True)[: min(max_k, len(X) - 1) + 1]
    k = max(2, int(np.argmax(np.diff(vals)) + 1))
    return SpectralClustering(k, affinity="nearest_neighbors", random_state=seed).fit_predict(X)


def ward_silhouette(X, seed=None, max_k=MAX_K):
    best, best_l = (-1.0, np.zeros(len(X), dtype=int))
    for k in range(2, min(max_k, len(X) - 1) + 1):
        l = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X)
        s = silhouette_score(X, l)
        if s > best:
            best, best_l = (s, l)
    return best_l


def density_peaks(X, k=None, max_k=MAX_K, dc_quantile=0.02):
    n = len(X)
    D = squareform(pdist(X))
    dc = np.quantile(D[np.triu_indices(n, 1)], dc_quantile)
    if dc <= 0:
        dc = D[D > 0].min() if (D > 0).any() else 1.0
    rho = np.exp(-((D / dc) ** 2)).sum(1) - 1.0 - np.arange(n) * 1e-12
    order = np.argsort(-rho)
    delta = np.empty(n)
    parent = np.full(n, -1)
    delta[order[0]] = D[order[0]].max()
    for i in range(1, n):
        p, higher = (order[i], order[:i])
        j = higher[np.argmin(D[p, higher])]
        delta[p], parent[p] = (D[p, j], j)
    g = (rho - rho.min()) / (np.ptp(rho) + 1e-12) * ((delta - delta.min()) / (np.ptp(delta) + 1e-12))
    g_order = np.argsort(-g)
    if k is None:
        top = g[g_order[: min(max_k, n)]]
        ratio = top[:-1] / np.maximum(top[1:], 1e-12)
        k = int(np.argmax(ratio[1:]) + 2) if len(ratio) > 1 else 2
    k = max(2, min(int(k), n - 1))
    centres = list(g_order[:k])
    if order[0] not in centres:
        centres[-1] = order[0]
    lab = np.full(n, -1)
    lab[centres] = np.arange(k)
    for p in order:
        if lab[p] < 0:
            lab[p] = lab[parent[p]]
    return lab


def affinity_propagation(X, seed):
    l = AffinityPropagation(damping=0.9, max_iter=500, random_state=seed).fit_predict(X)
    return l if (l >= 0).any() else np.zeros(len(X), dtype=int)


def established_methods(X, seed):
    return {
        "HDBSCAN": lambda: HDBSCAN(min_cluster_size=max(5, round(0.02 * len(X))), min_samples=3).fit_predict(X),
        "K-Means (Elbow)": lambda: kmeans_elbow(X, seed),
        "Spectral (Eigengap)": lambda: spectral_eigengap(X, seed),
        "Ward (Silhouette)": lambda: ward_silhouette(X),
        "Mean Shift": lambda: MeanShift(
            bandwidth=max(estimate_bandwidth(X, quantile=0.2, random_state=seed), 0.001)
        ).fit_predict(X),
        "Affinity Propagation": lambda: affinity_propagation(X, seed),
        "Density Peaks": lambda: density_peaks(X),
    }
