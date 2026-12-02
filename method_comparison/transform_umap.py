"""Transform target data sets onto a UMAP reference map (as scripts/transform.py, MODE='transform').

Run from the COMPASS root:  python -m method_comparison.transform_umap
Needs the reference model from train_umap.py.

Input:  method_comparison/models/umap/<reference_file>_trained_UMAP.zlib,
        data/<Folder>/fingerprints_<file>.csv, data/<Folder>/input_<file>.csv
Output: method_comparison/data/umap/<Folder>/output_<file>_on_<reference_file>_umap.csv
Existing outputs are skipped (move the files away to recompute).
"""
import pandas as pd

from modules.modeling import PROJECT_ROOT, load_model, save_coordinates
from modules.preprocessing import load_fingerprints

DATA_DIR = "method_comparison/data/umap"
MODELS_DIR = "method_comparison/models/umap"

#### input ####
reference_folder_name, reference_file_name = "ZeroPM", "zeropm"
datasets = [("AgroTrak", "agrotrak_zhang_2025"),
            ("DrugBank", "drugbank_5.1.13"),
            ("PFAS", "pfas_nist"),
            ("PlastChem", "plastchem_db_v1.01")]

umap_model = load_model(reference_file_name, method="UMAP", base_dir=MODELS_DIR)

for folder_name, file_name in datasets:
    output_path = (PROJECT_ROOT / DATA_DIR / folder_name
                   / f"output_{file_name}_on_{reference_file_name}_umap.csv")
    if output_path.exists():
        print(f"{folder_name}: {output_path} exists, skipped")
        continue
    print(f"--> Transforming {folder_name} onto the UMAP map of {reference_folder_name}")

    df_fingerprints = load_fingerprints(folder_name=folder_name, file_name=file_name).dropna()
    df_fingerprints = df_fingerprints.drop_duplicates(subset="FP_HEX")
    X = df_fingerprints.drop(columns=["FP_HEX"]).to_numpy(dtype=bool)

    coordinates = pd.DataFrame(umap_model.transform(X), columns=["UMAP1", "UMAP2"])
    coordinates["FP_HEX"] = df_fingerprints["FP_HEX"].values

    save_coordinates(coordinates, folder_name, file_name, reference_name=reference_file_name,
                     base_dir=DATA_DIR, method="UMAP", input_dir="data")
