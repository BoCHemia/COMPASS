"""
Build the demo assets (demo_assets/ and demo_assets.zip) from the full data in data/.

For every dataset in config/datasets.py (current versions), the demo contains:

- output_<X>.parquet:          map coordinates and chemical information, without DEMO_DROP_COLUMNS
- output_<X>_on_<R>.parquet:   coordinates of the allowed mappings (FP_HEX, TSNE1, TSNE2; one row per
                               fingerprint); the app adds the chemical information from
                               output_<X>.parquet (modules.modeling.load_coordinates)
- similarity_<X>.parquet:      precomputed similarities ('self' and the blocks of allowed mappings)

The full version keeps the CSV files in data/. Existing demo files are skipped unless
OVERWRITE = True; the zip contains all files of the current demo. 
The MD5 of the zip is printed: update DEMO_ZIP_MD5 in pages/0_compass.py after uploading the zip.
"""

import hashlib
import zipfile
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from config.datasets import ALLOWED_MAPPINGS, DATASETS
from modules.modeling import PROJECT_ROOT, write_parquet

# -----------------------------
# INPUT
# -----------------------------

OVERWRITE = False  # True: rewrite existing demo files

data_path = Path(PROJECT_ROOT, "data")
demo_path = Path(PROJECT_ROOT, "demo_assets")
zip_path = Path(PROJECT_ROOT, "demo_assets.zip")

# columns not used by the app (hover: PREFERRED_NAME, CASRN, ClassyFire; structure image: SMILES;
# joins: FP_HEX); they remain available in data/<folder>/input_<file>.csv of the full version
DEMO_DROP_COLUMNS = ["INCHI", "standardized SMILES", "CID", "IUPAC"]

# -----------------------------
# DEMO FILES
# -----------------------------

demo_files = []  # files of the demo (zipped)
missing = []     # allowed mappings without a mapping file
for folder, file_name in sorted(DATASETS.items()):
    print(folder)

    # map coordinates and chemical information of the dataset itself
    path = demo_path / folder / f"output_{file_name}.parquet"
    if OVERWRITE or not path.exists():
        output = pd.read_csv(data_path / folder / f"output_{file_name}.csv", low_memory=False)
        output = output.drop(columns=[c for c in DEMO_DROP_COLUMNS if c in output.columns])
        write_parquet(output, path)
    demo_files.append(path)

    # allowed mappings of this dataset onto a reference: coordinates only
    for reference in sorted(r for r, t in ALLOWED_MAPPINGS if t == folder):
        mapping_name = f"output_{file_name}_on_{DATASETS[reference]}"
        mapping_file = data_path / folder / f"{mapping_name}.csv"
        if not mapping_file.exists():
            missing.append(f"{folder} on {reference}")
            continue
        path = demo_path / folder / f"{mapping_name}.parquet"
        if OVERWRITE or not path.exists():
            mapping = pd.read_csv(mapping_file, usecols=["FP_HEX", "TSNE1", "TSNE2"])
            mapping = mapping.drop_duplicates(subset="FP_HEX")  # same fingerprint, same coordinates
            write_parquet(mapping, path)
        demo_files.append(path)

    # similarity: 'self' and the blocks of the datasets this one is mapped with
    similarity_file = data_path / folder / f"similarity_{file_name}.parquet"
    if similarity_file.exists():
        path = demo_path / folder / similarity_file.name
        if OVERWRITE or not path.exists():
            partners = {other for pair in ALLOWED_MAPPINGS if folder in pair for other in pair} - {folder}
            blocks = ["self"] + [f"to_{DATASETS[p]}" for p in partners]
            columns = [c for c in pq.read_schema(similarity_file).names
                       if c == "FP_HEX" or c.rsplit("_", 1)[0] in blocks]
            write_parquet(pd.read_parquet(similarity_file, columns=columns), path)
        demo_files.append(path)

# -----------------------------
# ZIP
# -----------------------------
# top-level folder demo_assets/, as expected by modules.preprocessing.get_demo_assets_root

with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    for path in demo_files:
        z.write(path, Path("demo_assets") / path.relative_to(demo_path))

digest = hashlib.md5()
with zip_path.open("rb") as f:
    for chunk in iter(lambda: f.read(1024 * 1024), b""):
        digest.update(chunk)

print(f"\n{len(demo_files)} files, {sum(p.stat().st_size for p in demo_files) / 1e6:.1f} MB; "
      f"{zip_path.name}: {zip_path.stat().st_size / 1e6:.1f} MB, MD5 {digest.hexdigest()}")
if missing:
    print("Allowed mappings without a mapping file (not in the demo):", ", ".join(missing))
