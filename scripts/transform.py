"""
Map reference spaces onto each other (output_<target>_on_<reference>.csv in data/<target folder>/).

Run once per reference space: set reference_folder_name below; all targets with an allowed mapping
onto it (ALLOWED_MAPPINGS in config/datasets.py) are mapped. Only COCONUT, ZeroPM and PlastChem are
reference spaces of allowed mappings (a smaller target onto a larger reference with >= 30% of the
target chemicals similar to the reference; SI Table S3), so the script needs three runs.
Existing output files are skipped unless OVERWRITE = True.
"""
import sys
sys.path.append("..")
from config.datasets import ALLOWED_MAPPINGS, DATASETS
from modules.modeling import *
from modules.preprocessing import *
import time

# reference space to map onto; the targets are all allowed mappings onto it (config/datasets.py)
reference_folder_name = "COCONUT"
reference_file_name = DATASETS[reference_folder_name]
OVERWRITE = False  # True: recompute mappings whose output file already exists

MODE = 'lookup_transform'  # other options: 'transform', 'lookup'

# load t-SNE model object and reference coordinates
model = load_model(reference_file_name)
offset = load_model_offset(reference_file_name)
reference_data = load_coordinates(folder_name=reference_folder_name, file_name=reference_file_name)

for folder_name in sorted(t for r, t in ALLOWED_MAPPINGS if r == reference_folder_name):
    file_name = DATASETS[folder_name]
    output_path = os.path.join(PROJECT_ROOT, "data", folder_name,
                               f"output_{file_name}_on_{reference_file_name}.csv")
    if os.path.exists(output_path) and not OVERWRITE:
        print(f"Skipping {folder_name}: {output_path} exists (set OVERWRITE = True to recompute)")
        continue

    print(f"Transforming dataset: {folder_name} - {file_name}")

    new_fingerprints = load_fingerprints(folder_name, file_name)  # decoded from FP_HEX in input_<file>.csv

    start = time.time()
    if MODE == 'transform': # transform all
        coordinates = transform_target(model, new_fingerprints, offset)

    elif MODE == 'lookup': # lookup only
        coordinates = lookup_target(new_fingerprints, reference_data)

    elif MODE == 'lookup_transform': # lookup first, transform those not found
        coordinates = lookup_or_transform_target(model, new_fingerprints, offset, reference_data)
    else:
        raise ValueError(f"MODE {MODE} not supported. Set it to 'transform', 'lookup' or 'lookup_transform'")
    end = time.time()
    print(f"{MODE} took {end - start} seconds")

    # Save TSNE coordinates to output folder
    save_coordinates(coordinates=coordinates,
                    folder_name=folder_name,
                    file_name=file_name,
                    reference_name=reference_file_name)
