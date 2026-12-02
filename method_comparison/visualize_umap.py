"""Figures of the UMAP maps"""

from modules.modeling import PROJECT_ROOT, load_coordinates
from modules.visualizing import plot_chemical_space

DATA_DIR = "method_comparison/data/umap"
FIGURES_DIR = PROJECT_ROOT / "method_comparison" / "output" / "figures"
XY = ("UMAP1", "UMAP2")
HOVER = dict(hover_name="PREFERRED_NAME", hover_data=["Superclass", "Class", "Subclass", "SMILES"])
COLOURS = dict(column_for_color_map="Superclass", color_type="discrete", palette="Alphabet")

#### input ####
datasets = [("AgroTrak", "agrotrak_zhang_2025"),
            ("COCONUT", "coconut"),
            ("DrugBank", "drugbank_5.1.13"),
            ("PFAS", "pfas_nist"),
            ("PlastChem", "plastchem_db_v1.01"),
            ("ZeroPM", "zeropm")]
reference_folder_name, reference_file_name = "ZeroPM", "zeropm"  # for the transformed data sets


def save_figure_here(figure, name):
    """Save as PNG and HTML in method_comparison/output/figures (like visualizing.save_figure)."""
    figure.update_layout(paper_bgcolor="white", plot_bgcolor="white")
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    figure.write_image(FIGURES_DIR / f"{name}.png", height=700, width=1200, scale=3)
    figure.write_html(FIGURES_DIR / f"{name}.html")
    print(f"Figure saved to {FIGURES_DIR / name}.png/.html")


def map_exists(folder_name, file_name, reference=""):
    name = f"output_{file_name}" + (f"_on_{reference}" if reference else "") + "_umap.csv"
    return (PROJECT_ROOT / DATA_DIR / folder_name / name).exists()


#### reference maps ####
for folder_name, file_name in datasets:
    if not map_exists(folder_name, file_name):
        print(f"{folder_name}: no UMAP map yet, skipped")
        continue
    df = load_coordinates(folder_name, file_name, base_dir=DATA_DIR, method="UMAP")
    figure = plot_chemical_space(df, xy=XY, nametag=folder_name, **HOVER, **COLOURS)
    save_figure_here(figure, f"umap_{file_name}_superclass")

#### transformed data sets on the reference map ####
if map_exists(reference_folder_name, reference_file_name):
    df_reference = load_coordinates(reference_folder_name, reference_file_name,
                                    base_dir=DATA_DIR, method="UMAP")
    for folder_name, file_name in datasets:
        if not map_exists(folder_name, file_name, reference_file_name):
            continue
        df_target = load_coordinates(folder_name, file_name, reference_data=reference_file_name,
                                     base_dir=DATA_DIR, method="UMAP")
        figure = plot_chemical_space(df_reference, xy=XY,
                                     nametag=f"{reference_folder_name} reference space", **HOVER)
        figure = plot_chemical_space(df_target, xy=XY, nametag=folder_name, map_on=figure,
                                     symbol="diamond", **HOVER, **COLOURS)
        save_figure_here(figure, f"umap_{reference_file_name}_{file_name}_superclass")
