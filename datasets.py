import os, re, io, zipfile, urllib.request
import numpy as np, pandas as pd
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
MAX_D = 20
OVERLAP = "^(s[1-4]|g2-.*|overlap)$"
F_BASE = "https://cs.uef.fi/sipu/datasets/"
G2_D, G2_VAR = ([2, 16, 128], [20, 40, 60, 80, 100])
F_SPEC = {
    "basic": [
        (f"s{i}", "txt+zip", (f"s{i}.txt", "s-originals.zip", f"(^|[^a-z0-9])s{i}([^0-9]|$)"), (5000, 2, 15))
        for i in (1, 2, 3, 4)
    ]
    + [
        ("a1", "txt+zip", ("a1.txt", "a-gt-pa.zip", "(^|[^a-z0-9])a1([^0-9]|$)"), (3000, 2, 20)),
        ("a2", "txt+zip", ("a2.txt", "a-gt-pa.zip", "(^|[^a-z0-9])a2([^0-9]|$)"), (5250, 2, 35)),
        ("a3", "txt+zip", ("a3.txt", "a-gt-pa.zip", "(^|[^a-z0-9])a3([^0-9]|$)"), (7500, 2, 50)),
        ("unbalance", "txt+zip", ("unbalance.txt", "unbalance-gt-pa.zip", "unbalance"), (6500, 2, 8)),
    ],
    "dim": [
        (f"dim{d:03d}", "txt+pa", (f"dim{d:03d}.txt", f"dim{d:03d}.pa"), (1024, d, 16))
        for d in (32, 64, 128, 256, 512, 1024)
    ],
    "g2": [(f"g2-{D}-{v}", "g2", (D, v), (2048, D, 2)) for D in G2_D for v in G2_VAR],
    "shapes": [
        ("aggregation", "labelled", ("Aggregation.txt",), (788, 2, 7)),
        ("compound", "labelled", ("Compound.txt",), (399, 2, 6)),
        ("pathbased", "labelled", ("pathbased.txt",), (300, 2, 3)),
        ("spiral", "labelled", ("spiral.txt",), (312, 2, 3)),
        ("D31", "labelled", ("D31.txt",), (3100, 2, 31)),
        ("R15", "labelled", ("R15.txt",), (600, 2, 15)),
        ("jain", "labelled", ("jain.txt",), (373, 2, 2)),
        ("flame", "labelled", ("flame.txt",), (240, 2, 2)),
    ],
    "variations": [
        (n, "txt+pa", (f"{n}.txt", f"{n}.pa"), e)
        for n, e in [
            ("unbalance2", (6500, 2, 8)),
            ("asymmetric", (1000, 2, 5)),
            ("overlap", (1000, 2, 6)),
            ("skewed", (1000, 2, 6)),
        ]
    ],
    "uci": [
        ("iris", "uci", ("iris.data.txt", None, -1), (150, 4, 3)),
        ("glass", "uci", ("glass.data.txt", slice(1, -1), -1), (214, 9, None)),
        ("wdbc", "uci", ("wdbc.data.txt", slice(2, None), 1), (569, 30, 2)),
    ],
}
M_URL = "https://raw.githubusercontent.com/deric/clustering-benchmark/master/src/main/resources/datasets/{}/{}.arff"
M_SPEC = {
    "shapes": ("artificial", ["aggregation", "compound", "D31", "flame", "jain", "pathbased", "R15", "spiral"]),
    "s-sets": ("artificial", ["s-set1", "s-set2"]),
    "fcps": (
        "artificial",
        ["atom", "chainlink", "engytime", "hepta", "lsun", "target", "tetra", "twodiamonds", "wingnut"],
    ),
    "uci": ("real-world", ["iris", "wine", "wdbc", "glass", "ecoli", "yeast", "iono", "vehicle", "segment", "zoo"]),
}


def _fetch(url, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not os.path.exists(path):
        print(f"  downloading {os.path.basename(path)}", flush=True)
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (benchmark script)"})
        with urllib.request.urlopen(req, timeout=120) as r, open(path + ".part", "wb") as f:
            f.write(r.read())
        os.replace(path + ".part", path)
    return path


def _ffetch(fname):
    return _fetch(F_BASE + fname, os.path.join(DATA, "fraenti", fname))


def _read_points(text):
    rows = [l.replace(",", " ").split() for l in text.splitlines()]
    rows = [r for r in rows if r and all((re.fullmatch("[-+]?(\\d+\\.?\\d*|\\.\\d+)([eE][-+]?\\d+)?", v) for v in r))]
    if len({len(r) for r in rows}) != 1:
        raise ValueError("inconsistent number of columns")
    return np.array(rows, float)


def _read_pa(text, n):
    ints = [int(l) for l in text.splitlines() if re.fullmatch("\\s*-?\\d+\\s*", l)]
    if len(ints) < n:
        raise ValueError(f"partition file has {len(ints)} labels, data has {n} points")
    return np.unique(np.array(ints[-n:]), return_inverse=True)[1]


def _zip_member(zpath, pattern, ext=".pa"):
    z = zipfile.ZipFile(zpath)
    cand = [m for m in z.namelist() if m.lower().endswith(ext) and re.search(pattern, os.path.basename(m).lower())]
    if len(cand) != 1:
        raise ValueError(
            f"{os.path.basename(zpath)}: expected 1 member matching '{pattern}', found {cand or z.namelist()[:10]}"
        )
    return z.read(cand[0]).decode("latin-1")


_g2 = {}


def _g2_index():
    if not _g2:
        for key, zf in [("txt", "g2-txt.zip"), ("pa", "g2-gt-pa.zip")]:
            z = zipfile.ZipFile(_ffetch(zf))
            for m in z.namelist():
                mm = re.search("g2-(\\d+)-(\\d+)", os.path.basename(m).lower())
                if mm and (not m.endswith("/")) and m.lower().endswith(".txt" if key == "txt" else ".pa"):
                    _g2[key, int(mm.group(1)), int(mm.group(2))] = (zf, m)
    return _g2


def _load_fraenti(kind, args):
    rd = lambda f: open(_ffetch(f), encoding="latin-1").read()
    if kind == "txt+zip":
        X = _read_points(rd(args[0]))
        return (X, _read_pa(_zip_member(_ffetch(args[1]), args[2]), len(X)))
    if kind == "txt+pa":
        X = _read_points(rd(args[0]))
        return (X, _read_pa(rd(args[1]), len(X)))
    if kind == "labelled":
        A = _read_points(rd(args[0]))
        return (A[:, :-1], np.unique(A[:, -1], return_inverse=True)[1])
    if kind == "g2":
        idx = _g2_index()
        D, v = args
        if ("txt", D, v) not in idx or ("pa", D, v) not in idx:
            raise ValueError(f"G2 D={D} var={v} not found")
        zf, m = idx["txt", D, v]
        X = _read_points(zipfile.ZipFile(_ffetch(zf)).read(m).decode("latin-1"))
        zf, m = idx["pa", D, v]
        return (X, _read_pa(zipfile.ZipFile(_ffetch(zf)).read(m).decode("latin-1"), len(X)))
    if kind == "uci":
        fname, feat, lab = args
        rows = [l.strip().split(",") for l in open(_ffetch(fname), encoding="latin-1") if l.strip()]
        rows = [r for r in rows if "?" not in r]
        F = [r[feat] if isinstance(feat, slice) else r[:lab] + r[lab + 1 :] if lab != -1 else r[:-1] for r in rows]
        return (np.array(F, float), np.unique([r[lab] for r in rows], return_inverse=True)[1])
    raise ValueError(kind)


def _load_arff(path):
    attrs, data, in_data = ([], [], False)
    for line in open(path, encoding="latin-1"):
        s = line.strip()
        if not s or s.startswith("%"):
            continue
        if not in_data:
            if s.lower().startswith("@attribute"):
                m = re.match("@attribute\\s+('[^']*'|\\\"[^\\\"]*\\\"|\\S+)\\s+(.*)", s, re.I)
                attrs.append((m.group(1).strip("'\""), m.group(2).strip()))
            elif s.lower().startswith("@data"):
                in_data = True
        else:
            data.append([v.strip().strip("'\"") for v in (s.split(",") if "," in s else s.split())])
    names = [a[0].lower() for a in attrs]
    ci = names.index("class") if "class" in names else len(attrs) - 1
    rows = [r for r in data if len(r) == len(attrs) and "?" not in r]
    cols = []
    for j, (nm, typ) in enumerate(attrs):
        t = typ.lower()
        if j == ci or t == "string" or nm.lower() in ("id", "idnumber"):
            continue
        vals = [r[j] for r in rows]
        if t.startswith(("numeric", "real", "integer")):
            cols.append(np.array(vals, float))
        else:
            u = {v: i for i, v in enumerate(sorted(set(vals)))}
            cols.append(np.array([u[v] for v in vals], float))
    return (np.stack(cols, 1), np.unique([r[ci] for r in rows], return_inverse=True)[1])


def load_benchmark(name, suites=None):
    out, rep = ({}, [])
    if name == "fraenti":
        for s in suites or F_SPEC:
            for ds, kind, args, exp in F_SPEC[s]:
                try:
                    X, y = _load_fraenti(kind, args)
                    got = (len(X), X.shape[1], len(np.unique(y)))
                    ok = all((e is None or e == g for e, g in zip(exp, got)))
                    rep.append(
                        dict(
                            suite=s,
                            dataset=ds,
                            N=got[0],
                            D=got[1],
                            k=got[2],
                            status="ok" if ok else f"MISMATCH expected {exp}",
                        )
                    )
                    out[ds] = (s, X, y)
                except Exception as e:
                    rep.append(dict(suite=s, dataset=ds, status=f"FAILED: {e}"[:150]))
    elif name == "mirror":
        for s in suites or M_SPEC:
            folder, names = M_SPEC[s]
            for ds in names:
                try:
                    p = _fetch(M_URL.format(folder, ds), os.path.join(DATA, "mirror", f"{ds}.arff"))
                    X, y = _load_arff(p)
                    rep.append(dict(suite=s, dataset=ds, N=len(X), D=X.shape[1], k=len(np.unique(y)), status="ok"))
                    out[ds] = (s, X, y)
                except Exception as e:
                    rep.append(dict(suite=s, dataset=ds, status=f"FAILED: {e}"[:150]))
    else:
        raise ValueError(name)
    return (out, pd.DataFrame(rep))


def subsample_size(n_full, cap, frac=0.85):
    target = int(frac * n_full) if n_full <= cap else cap
    return max(2, min(max(10, target), n_full - 1))


def prepare(X, y, seed, cap):
    n = subsample_size(len(X), cap)
    try:
        Xs, _, ys, _ = train_test_split(X, y, train_size=n, random_state=seed, stratify=y)
    except ValueError:
        Xs, _, ys, _ = train_test_split(X, y, train_size=n, random_state=seed)
    scale = lambda A: (A - A.min(0)) / (A.max(0) - A.min(0) + 1e-08)
    Xs = scale(Xs)
    if Xs.shape[1] > MAX_D:
        Xs = scale(PCA(MAX_D, random_state=seed).fit_transform(Xs))
    return (Xs, ys)
