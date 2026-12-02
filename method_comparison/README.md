# Method comparison: t-SNE vs UMAP vs GTM

Benchmark for the manuscript SI: how well do t-SNE (the method used in COMPASS), UMAP and GTM keep
fingerprint similarity on the 2D map? UMAP and GTM are not part of the COMPASS app; everything
specific to this comparison lives in this folder.

## How to run

Run all scripts from the COMPASS root with the `compass-py313` environment (needs `umap-learn` and
`ugtm` in addition to `requirements.txt`), as modules:

```
python -m method_comparison.train_umap          # 1. UMAP maps (optionally: folder names, e.g. DrugBank PFAS)
python -m method_comparison.train_gtm           # 2. GTM maps  (same)
python -m method_comparison.compare_methods     # 3. SI table of the metrics
python -m method_comparison.visualize_umap      # optional: figures
python -m method_comparison.visualize_gtm
python -m method_comparison.transform_umap      # optional: target data sets onto a reference map
python -m method_comparison.transform_gtm
```

Prerequisites: the t-SNE maps and fingerprints of COMPASS (`scripts/train_tSNE.py`), i.e.
`data/<Folder>/input_<file>.csv`, `fingerprints_<file>.csv` and `output_<file>.csv`.

Training skips data sets whose coordinates already exist; move the files away to retrain. Run
times: minutes for the small data sets, hours for COCONUT (UMAP). The first `compare_methods` run
computes the fingerprint side of the metrics per data set (~1 h for COCONUT) and saves it, later
runs take minutes.

## Settings

- **t-SNE**: `config/tsne_params.yaml` (COMPASS).
- **UMAP**: in `train_umap.py` (`umap.UMAP(...)`): Jaccard distance, 100 neighbours, min_dist 0,
  PCA initialisation, trained on unique fingerprints, random_state 42.
- **GTM**: in `train_gtm.py`: PCA (50 components), GTM fitted on k-means satellites (10 % of the
  compounds), all compounds projected; random_state 42.
- **Metrics**: `modules/visualizing.py` (`evaluate_chemical_space_metrics`, `METRIC_DESCRIPTIONS`):
  exact Tanimoto neighbours (Morgan r=2, 1024 bit) vs Euclidean map distance; one Tanimoto k-means
  clustering (k = sqrt(n), seed 42) for the cluster metrics.

## Files

| Folder | Content | In git |
|---|---|---|
| `data/umap/<Folder>/`, `data/gtm/<Folder>/` | `output_<file>_<method>.csv` (input data + map coordinates), `output_<target>_on_<reference>_<method>.csv` | no |
| `models/umap/`, `models/gtm/` | `<file>_trained_UMAP.zlib`, `<file>_trained_GTM.zlib` | no |
| `output/` | `chemical_space_metrics.csv` (SI table), `chemical_space_metrics_legend.csv`, `figures/` (PNG; HTML not in git) | yes |
| `archive/` | earlier exploration notebooks `compare_umap.ipynb`, `compare_gtm.ipynb` | no |
| `../data/<Folder>/metrics_reference_<file>.npz` | fingerprint side of the metrics (independent of the method) | no |
