# Mimetic Clustering

Code for the paper *Mimetic Clustering* (J. Herschel, A. von Gladiss).

Mimetic Clustering (MC) is a multi-agent clustering algorithm on a radius graph: every connected
component designates its densest agent as a model, agents move toward their nearest model
(imitation), and the least dense agent of each component is removed while part of its volume
enlarges the radii of the others (scapegoating). The start radius adapts to the data, and the
partition along the trajectory as well as two parameters are selected by DBCV, so neither the
number of clusters nor dataset-specific parameters are required.

## Installation

```bash
python -m pip install -r requirements.txt
```

The benchmark datasets (Fränti benchmark and the FCPS/UCI mirror) are downloaded automatically
into `data/` on first use.

## Usage

```python
from mimetic_clustering import MimeticClusteringSearch

labels = MimeticClusteringSearch(random_state=0).fit_predict(X)
```

`MimeticClusteringSearch` is the configuration used in the paper (adaptive start radius and
DBCV-based selection of `neighbor_frac` and `min_cluster_frac`). `MimeticClustering` runs a
single parameter setting.

## Reproducing the paper

| File | Content |
| --- | --- |
| `mimetic_clustering.py` | the algorithm |
| `baselines.py` | the seven established methods |
| `datasets.py` | download, loading and preprocessing of the 73 datasets |
| `run_experiments.py` | all experiments and statistics |
| `make_figure.py` | Fig. 1 |

```bash
python run_experiments.py --quick
python run_experiments.py
python run_experiments.py --stages scaling --jobs 1 --out results_timing
python make_figure.py
```

1. `--quick` is a smoke test that runs in a few minutes.
2. The full run computes the benchmark (Table 1), the comparison with blurring mean shift and
   HDBSCAN with DBCV selection, the ablation (Table 2), the analysis of the parameter selection
   and the selected snapshots, the PCA control, and the scaling slopes. It runs several worker
   processes in parallel (`--jobs`, default up to 8) and takes several hours on a laptop. It can be
   interrupted and resumed with the same command.
3. The runtimes in the paper were measured sequentially in a separate run.
4. `make_figure.py` creates Fig. 1 from the results of step 2.

All results are written to `results/`; `results/SUMMARY.md` contains every number reported in
the paper. All seeds are fixed, so repeated runs give the same ARI values.
