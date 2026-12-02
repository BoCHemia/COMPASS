"""SI table of the chemical space metrics: t-SNE (COMPASS) vs UMAP vs GTM on each reference data set."""

import pandas as pd

from modules.modeling import PROJECT_ROOT, load_coordinates
from modules.visualizing import METRIC_DESCRIPTIONS, evaluate_chemical_space_metrics

OUTPUT_DIR = PROJECT_ROOT / "method_comparison" / "output"

#### input ####
datasets = [("AgroTrak", "agrotrak_zhang_2025"),
            ("COCONUT", "coconut"),
            ("DrugBank", "drugbank_5.1.13"),
            ("PFAS", "pfas_nist"),
            ("PlastChem", "plastchem_db_v1.01"),
            ("ZeroPM", "zeropm")]
methods = [  # label, data folder, method suffix of the file names, coordinate column labels
    ("t-SNE", "data", "", ("TSNE1", "TSNE2")),
    ("UMAP", "method_comparison/data/umap", "UMAP", ("UMAP1", "UMAP2")),
    ("GTM", "method_comparison/data/gtm", "GTM", ("GTM1", "GTM2"))]

#### metrics, one data set at a time (memory) ####
tables = []
for folder_name, file_name in datasets:
    maps = []
    for label, base_dir, method, xy in methods:
        suffix = f"_{method.lower()}" if method else ""
        if not (PROJECT_ROOT / base_dir / folder_name / f"output_{file_name}{suffix}.csv").exists():
            print(f"{folder_name}: no {label} map yet, skipped")
            continue
        maps.append({"label": label, "folder": folder_name, "file": file_name, "xy": xy,
                     "coordinates": load_coordinates(folder_name, file_name, base_dir=base_dir,
                                                     method=method)})
    if maps:
        tables.append(evaluate_chemical_space_metrics(maps))
    del maps
table = pd.concat(tables)

#### SI layout: global metric as "all (organic)" ####
r2_all = table.pop("Cluster order R2 (all clusters)")
r2_organic = table.pop("Cluster order R2 (organic clusters)")
table["Cluster order R2 all (organic)"] = (r2_all.map("{:.3f}".format) + " ("
                                           + r2_organic.map("{:.3f}".format) + ")")
legend = pd.Series(METRIC_DESCRIPTIONS)
legend["Cluster order R2 all (organic)"] = (
    legend.pop("Cluster order R2 (all clusters)") + " In brackets: "
    + legend.pop("Cluster order R2 (organic clusters)"))

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
table.to_csv(OUTPUT_DIR / "chemical_space_metrics.csv")
legend.rename_axis("Metric").rename("How to read").to_csv(
    OUTPUT_DIR / "chemical_space_metrics_legend.csv")
print(f"Saved to {OUTPUT_DIR / 'chemical_space_metrics.csv'} (+ _legend.csv)")
with pd.option_context("display.width", 250, "display.max_columns", 20):
    print(table.to_string())
