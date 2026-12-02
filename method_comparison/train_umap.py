"""Train UMAP reference maps for the method comparison (t-SNE vs UMAP vs GTM).

Run from the COMPASS root:  python -m method_comparison.train_umap [Folder ...]
Without arguments all data sets below are trained; with arguments only the given folders
(e.g. ``python -m method_comparison.train_umap DrugBank PFAS``).

Input:  data/<Folder>/fingerprints_<file>.csv, data/<Folder>/input_<file>.csv
Output: method_comparison/data/umap/<Folder>/output_<file>_umap.csv  (input data + UMAP1, UMAP2)
        method_comparison/models/umap/<file>_trained_UMAP.zlib
Data sets with existing coordinates are skipped (move the files away to retrain).
"""
import sys

import pandas as pd
import umap

from modules.modeling import PROJECT_ROOT, save_coordinates, save_model
from modules.preprocessing import load_fingerprints

DATA_DIR = "method_comparison/data/umap"
MODELS_DIR = "method_comparison/models/umap"

#### input ####
datasets = [("AgroTrak", "agrotrak_zhang_2025"),
            ("DrugBank", "drugbank_5.1.13"),
            ("PFAS", "pfas_nist"),
            ("PlastChem", "plastchem_db_v1.01"),
            ("ZeroPM", "zeropm"),
            ("COCONUT", "coconut")]  # largest last (several hours)
if len(sys.argv) > 1:
    datasets = [d for d in datasets if d[0] in sys.argv[1:]]

for folder_name, file_name in datasets:
    output_path = PROJECT_ROOT / DATA_DIR / folder_name / f"output_{file_name}_umap.csv"
    if output_path.exists():
        print(f"{folder_name}: {output_path} exists, skipped")
        continue

    #### load fingerprints: one point per unique fingerprint ####
    df_fingerprints = load_fingerprints(folder_name=folder_name, file_name=file_name).dropna()
    df_fingerprints = df_fingerprints.drop_duplicates(subset="FP_HEX")
    X = df_fingerprints.drop(columns=["FP_HEX"]).to_numpy(dtype=bool)

    #### train model ####
    print(f"--> {folder_name}: training UMAP on {len(X)} unique fingerprints")
    umap_model = umap.UMAP(n_neighbors=100, n_components=2, metric="jaccard",
                           min_dist=0.0,  # a, b fitted from min_dist (~1.93, 0.79)
                           init="pca", local_connectivity=5, negative_sample_rate=10,
                           n_epochs=1500, random_state=42, verbose=True).fit(X)
    # transform() on the training array returns the fitted embedding (umap-learn 0.5); compounds
    # cut off from the neighbour graph get NaN coordinates ('Unplaced compounds' in the metrics)
    coordinates = pd.DataFrame(umap_model.transform(X), columns=["UMAP1", "UMAP2"])
    coordinates["FP_HEX"] = df_fingerprints["FP_HEX"].values
    print(f"{folder_name}: {coordinates['UMAP1'].isna().sum()} compounds without coordinates")

    #### save coordinates (merged with data/<Folder>/input_<file>.csv) and model ####
    save_coordinates(coordinates, folder_name, file_name, base_dir=DATA_DIR, method="UMAP",
                     input_dir="data")
    save_model(umap_model, file_name, method="UMAP", base_dir=MODELS_DIR)
