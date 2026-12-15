"""Reference datasets of COMPASS and the allowed mappings between them."""
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# folder name -> file name (name and version) of the current version of each dataset; built by the
# scripts and selected by default in the app;
# files are data/<folder>/<prefix>_<file name>.<ext>, e.g. data/ZeroPM/input_zeropm_v0.9.0.csv
DATASETS: dict[str, str] = {
    "AgroTrak": "agrotrak_zhang_2025",
    "COCONUT": "coconut_v9",
    "DrugBank": "drugbank_v5.1.13",
    "PFAS": "pfas_nist_v1.7",
    "PlastChem": "plastchem_db_v1.01",
    "ZeroPM": "zeropm_v0.9.0",
}

# folder name -> file names of older versions that can still be selected in the app (their files
# must exist in data/<folder>/), e.g. "ZeroPM": ["zeropm_v0.8"]
PREVIOUS_VERSIONS: dict[str, list[str]] = {
    "AgroTrak": [],
    "COCONUT": [],
    "DrugBank": [],
    "PFAS": [],
    "PlastChem": [],
    "ZeroPM": [],
}


def dataset_versions(folder_name: str) -> list[str]:
    """Return the file names of all versions of a dataset, the current version first."""
    return [DATASETS[folder_name]] + PREVIOUS_VERSIONS.get(folder_name, [])


# Convention: (reference_space, target_space)
# Criterion: the target space is smaller than the reference space, and >= 30% of the target
# chemicals have a mean Tanimoto similarity > 0.5 to their 5 nearest reference neighbours
# (SI Table S3).
# NOTE (2026-12-11): COCONUT <- ZeroPM and COCONUT <- PlastChem are not computed yet (after the
# PlastChem fix: scripts/transform.py and scripts/precompute_similarity.py); until then the app
# cannot show these two mappings.
ALLOWED_MAPPINGS: set[tuple[str, str]] = {
    # COCONUT
    ("COCONUT", "ZeroPM"),
    ("COCONUT", "DrugBank"),
    ("COCONUT", "PlastChem"),
    ("COCONUT", "AgroTrak"),

    # ZeroPM
    ("ZeroPM", "DrugBank"),
    ("ZeroPM", "PlastChem"),
    ("ZeroPM", "PFAS"),
    ("ZeroPM", "AgroTrak"),

    # PlastChem
    ("PlastChem", "PFAS"),
}


def is_mapping_allowed(reference_space: str, target_space: str) -> bool:
    """Return True if (reference_space, target_space) is an allowed mapping."""
     # No target space is always allowed
    return (reference_space, target_space) in ALLOWED_MAPPINGS or target_space == None