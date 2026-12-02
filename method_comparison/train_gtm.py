"""Train GTM reference maps for the method comparison (t-SNE vs UMAP vs GTM)."""

import sys

import numpy as np
import pandas as pd
import ugtm
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.metrics import pairwise_distances_argmin_min

from modules.modeling import PROJECT_ROOT, save_coordinates, save_model
from modules.preprocessing import load_fingerprints

DATA_DIR = "method_comparison/data/gtm"
MODELS_DIR = "method_comparison/models/gtm"
CHUNK = 20000  # compounds per projection block (memory); projections are per compound

#### input ####
datasets = [("AgroTrak", "agrotrak_zhang_2025"),
            ("DrugBank", "drugbank_5.1.13"),
            ("PFAS", "pfas_nist"),
            ("PlastChem", "plastchem_db_v1.01"),
            ("ZeroPM", "zeropm"),
            ("COCONUT", "coconut")]  # largest last
if len(sys.argv) > 1:
    datasets = [d for d in datasets if d[0] in sys.argv[1:]]

for folder_name, file_name in datasets:
    output_path = PROJECT_ROOT / DATA_DIR / folder_name / f"output_{file_name}_gtm.csv"
    if output_path.exists():
        print(f"{folder_name}: {output_path} exists, skipped")
        continue

    #### load fingerprints ####
    df_fingerprints = load_fingerprints(folder_name=folder_name, file_name=file_name).dropna()
    X = df_fingerprints.drop(columns=["FP_HEX"]).to_numpy(dtype=bool)

    #### train model ####
    print(f"--> {folder_name}: PCA and satellite selection ({len(X)} compounds)")
    pca = PCA(n_components=50, random_state=42).fit(X)  # no scaling: keeps PCA variance weights
    X_pca = pca.transform(X)
    kmeans = MiniBatchKMeans(n_clusters=int(len(X) * 0.1), batch_size=10000, random_state=42,
                             verbose=1).fit(X_pca)
    satellites, _ = pairwise_distances_argmin_min(kmeans.cluster_centers_, X_pca)

    print(f"--> {folder_name}: training GTM on {len(satellites)} satellites")
    gtm = ugtm.eGTM(k=40, m=10, s=0.3, regul=1.0, random_state=42, niter=300, verbose=True,
                    model="means").fit(X_pca[satellites])
    coordinates = pd.DataFrame(
        np.vstack([gtm.transform(X_pca[s:s + CHUNK]) for s in range(0, len(X_pca), CHUNK)]),
        columns=["GTM1", "GTM2"])
    coordinates["FP_HEX"] = df_fingerprints["FP_HEX"].values

    #### save coordinates (merged with data/<Folder>/input_<file>.csv) and model ####
    save_coordinates(coordinates, folder_name, file_name, base_dir=DATA_DIR, method="GTM",
                     input_dir="data")
    # drop stored responsibility matrices (compounds x nodes); transform() does not need them
    gtm.projected = None
    gtm.optimizedModel.matR = gtm.optimizedModel.matP = None
    save_model({"pca": pca, "gtm": gtm}, file_name, method="GTM", base_dir=MODELS_DIR)
