"""
Precompute k-nearest-neighbour similarities for the datasets in config/datasets.py.

For every dataset X that appears in an allowed mapping, data/<X folder>/similarity_<X file>.parquet is
written, with one row per unique fingerprint (FP_HEX):

- 'self_1' .. 'self_10':       similarity of X chemicals to their nearest neighbours within X
                               (the chemical itself excluded; other chemicals with the same
                               fingerprint, e.g. isomers, count as neighbours with similarity 1)
- 'to_<Y>_1' .. 'to_<Y>_10':   similarity of X chemicals to their nearest neighbours in each dataset Y
                               that X is mapped with (as reference or as target); <Y> is Y's file name

Similarities are Tanimoto similarities of the map fingerprints (FP_HEX in output_<X>.csv), so they
do not depend on the t-SNE model. Re-run the script when a dataset or an allowed mapping changes;
existing similarity files are skipped unless OVERWRITE = True. The demo assets are built from data/
by scripts/build_demo_assets.py.
"""
import tempfile
import time
from pathlib import Path

import pandas as pd

from config.datasets import ALLOWED_MAPPINGS, DATASETS
from modules.modeling import (PROJECT_ROOT, SIMILARITY_MAX_K, create_fpsim2_engine,
                              knn_similarity_parallel, save_similarity)

# -----------------------------
# INPUT
# -----------------------------

datasets_to_run = sorted(DATASETS)  # folder names of the similarity files to write, e.g. ["PFAS"]
OVERWRITE = True

k = SIMILARITY_MAX_K  # number of nearest neighbours stored
n_workers = 8         # parallel processes

data_path = Path(PROJECT_ROOT, "data")

# mapping each pair of datasets with an allowed mapping
partners = {d: sorted({other for pair in ALLOWED_MAPPINGS if d in pair for other in pair} - {d})
            for d in DATASETS}

# -----------------------------
# SIMILARITY
# -----------------------------
# The search runs in parallel processes, which re-import this script (Windows)

if __name__ == "__main__":
    todo = []
    for dataset in datasets_to_run:
        path = data_path / dataset / f"similarity_{DATASETS[dataset]}.parquet"
        if not partners[dataset]:
            print(f"{dataset}: not in an allowed mapping, skipped")
        elif path.exists() and not OVERWRITE:
            print(f"{dataset}: {path.name} exists, skipped (set OVERWRITE = True to recompute)")
        else:
            todo.append((dataset, path))

    needed = sorted({d for dataset, _ in todo for d in [dataset] + partners[dataset]})
    fp_hex = {d: pd.read_csv(data_path / d / f"output_{DATASETS[d]}.csv", usecols=["FP_HEX"])["FP_HEX"]
              for d in needed}

    with tempfile.TemporaryDirectory(prefix="compass_similarity_", ignore_cleanup_errors=True) as tmp:
        db_files = {}
        for d in needed:
            db_files[d] = Path(tmp, f"fpsim2_{DATASETS[d]}.h5")
            create_fpsim2_engine(fp_hex[d], db_files[d])
            print(f"FPSim2 database {d}: {fp_hex[d].notna().sum()} chemicals, "
                  f"{fp_hex[d].nunique()} unique fingerprints")

        for dataset, path in todo:
            blocks = {}
            for other in [dataset] + partners[dataset]:
                start = time.time()
                block = "self" if other == dataset else f"to_{DATASETS[other]}"
                blocks[block] = knn_similarity_parallel(db_files[other], fp_hex[dataset], k,
                                                        exclude_self=(other == dataset),
                                                        n_workers=n_workers)
                print(f"{dataset} {block}: {len(blocks[block])} fingerprints, "
                      f"{time.time() - start:.0f} s")
            save_similarity(blocks, path)
            print(f"Saved {path} ({path.stat().st_size / 1e6:.1f} MB)")
