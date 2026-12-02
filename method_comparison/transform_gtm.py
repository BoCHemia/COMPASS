"""Transform target data sets onto a GTM reference map (as scripts/transform.py, MODE='transform').

Run from the COMPASS root:  python -m method_comparison.transform_gtm
Needs the reference model from train_gtm.py (PCA of the reference, then GTM projection).

Input:  method_comparison/models/gtm/<reference_file>_trained_GTM.zlib,
        data/<Folder>/fingerprints_<file>.csv, data/<Folder>/input_<file>.csv
Output: method_comparison/data/gtm/<Folder>/output_<file>_on_<reference_file>_gtm.csv
Existing outputs are skipped (move the files away to recompute).
"""
import numpy as np
import pandas as pd

from modules.modeling import PROJECT_ROOT, load_model, save_coordinates
from modules.preprocessing import load_fingerprints

DATA_DIR = "method_comparison/data/gtm"
MODELS_DIR = "method_comparison/models/gtm"
CHUNK = 20000  # compounds per projection block (memory); projections are per compound

#### input ####
reference_folder_name, reference_file_name = "ZeroPM", "zeropm"
datasets = [("AgroTrak", "agrotrak_zhang_2025"),
            ("DrugBank", "drugbank_5.1.13"),
            ("PFAS", "pfas_nist"),
            ("PlastChem", "plastchem_db_v1.01")]

model = load_model(reference_file_name, method="GTM", base_dir=MODELS_DIR)

for folder_name, file_name in datasets:
    output_path = (PROJECT_ROOT / DATA_DIR / folder_name
                   / f"output_{file_name}_on_{reference_file_name}_gtm.csv")
    if output_path.exists():
        print(f"{folder_name}: {output_path} exists, skipped")
        continue
    print(f"--> Transforming {folder_name} onto the GTM map of {reference_folder_name}")

    df_fingerprints = load_fingerprints(folder_name=folder_name, file_name=file_name).dropna()
    X_pca = model["pca"].transform(df_fingerprints.drop(columns=["FP_HEX"]).to_numpy(dtype=bool))
    coordinates = pd.DataFrame(
        np.vstack([model["gtm"].transform(X_pca[s:s + CHUNK]) for s in range(0, len(X_pca), CHUNK)]),
        columns=["GTM1", "GTM2"])
    coordinates["FP_HEX"] = df_fingerprints["FP_HEX"].values

    save_coordinates(coordinates, folder_name, file_name, reference_name=reference_file_name,
                     base_dir=DATA_DIR, method="GTM", input_dir="data")
