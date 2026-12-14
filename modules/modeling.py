from openTSNE.sklearn import TSNE
from modules.preprocessing import *
import yaml
import joblib


# -----------------------------
# utils
# -----------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent 

minimal_columns = ['SMILES', 'INCHIKEY', 'PREFERRED_NAME',
       'TSNE1', 'TSNE2', 'Kingdom', 'Superclass',
       'Class', 'Subclass']



def ensure_dirs():
    """
    Ensure that the folders temp and output exist, and if not, create them
    """
    os.makedirs(os.path.join(PROJECT_ROOT, "temp"), exist_ok=True)
    os.makedirs(os.path.join(PROJECT_ROOT, "output"), exist_ok=True)
    os.makedirs(os.path.join(PROJECT_ROOT, "models"), exist_ok=True)
    os.makedirs(os.path.join(PROJECT_ROOT, "data"), exist_ok=True)
    
def load_configs(params = 'tsne_params'):
    """
    Load t-SNE configurations from the config folder
    :param params: name of file in config folder (without the .yaml)
    :return: dictionary of hyperparameters to be used for t-SNE training
    """
    with open(os.path.join(PROJECT_ROOT, 'config', params+'.yaml'), 'r') as file:
        hyperparameters = yaml.safe_load(file)
    return hyperparameters['hyperparameters']

# -----------------------------
# Modeling
# -----------------------------

def fit_tsne_model(df_fingerprints):
    """
    Fits the TSNE model on the boolean fingerprint array (X) and saves the fitted embedding object.
    If the joblib object exists, it is loaded instead of training again.

    :param df_fingerprints: fingerprints dataframe
    :return: fitted model object and coordinates of transformed fingerprints
    """

    # Load hyperparameters of t-SNE from config
    hyperparameters_dict = load_configs('tsne_params')

    # Prepare boolean fingerprint array; chemicals without a fingerprint are skipped
    df_fingerprints = df_fingerprints.dropna().reset_index(drop=True)
    X = np.array(df_fingerprints.drop(columns=['FP_HEX']).astype('bool'))

    # Training
    print('--> Start training')
    tsne = TSNE(**hyperparameters_dict)
    coordinates = pd.DataFrame(tsne.fit_transform(X), columns=['TSNE1', 'TSNE2'])
    coordinates['FP_HEX'] = df_fingerprints['FP_HEX'].to_numpy()

    print('Finished training')
    return tsne, coordinates

def save_model(model, file_name, method="tSNE", base_dir="models"):
    """
    Save model as joblib object (<base_dir>/<file_name>_trained_<method>.zlib)
    :param model: trained model (t-SNE by default)
    :param file_name: name tag of the original data file (e.g. for 'data_market.csv' the file_name would be 'data_market')
    :param method: method tag in the file name: 'tSNE' (default), 'UMAP', 'GTM'
    :param base_dir: folder relative to the project root
    """
    ensure_dirs()
    os.makedirs(os.path.join(PROJECT_ROOT, base_dir), exist_ok=True)
    model_path = os.path.join(PROJECT_ROOT, base_dir, f"{file_name}_trained_{method}.zlib")
    print(f"--> joblib {method} object")
    joblib.dump(model, model_path, compress=5)
    print(f"Saved fitted {method} model to {model_path}")

def save_model_offset(offset, file_name):
    offset_path = os.path.join(PROJECT_ROOT, "models", file_name + '_offset.csv')
    offset.to_csv(offset_path, index=False)
    print(f"Saved model offset to {offset_path}")

def load_model_offset(file_name):
    offset_path = os.path.join(PROJECT_ROOT, "models", file_name + '_offset.csv')
    offset = pd.read_csv(offset_path)
    print(f"Loaded model offset from {offset_path}")
    return offset

def save_coordinates(coordinates, folder_name, file_name, reference_name="", base_dir="data",
                     method="", input_dir=None):
    """
    Save coordinates to output file (<base_dir>/[folder_name]/output_[file_name][_on_reference][_method].csv)

    :param coordinates: coordinates as received from model fitting with index as InChIKey
    :param folder_name: folder name for saving the input file annotated with TSNE coordinates
    :param file_name: name tag of the original data file (e.g. for 'data_market.csv')
    :param reference_name: Name tag of the reference data
    :param method: if given, appended in lower case to the file name (e.g. 'UMAP' -> ..._umap.csv);
        default '' (t-SNE files)
    :param input_dir: folder of input_[file_name].csv; default: same as base_dir
    """
    # load input df
    user_input_folder = os.path.join(PROJECT_ROOT, input_dir or base_dir, folder_name)
    assert user_input_folder
    if user_input_folder:
        input_df_path = os.path.join(user_input_folder, "input_" + file_name + ".csv")
        df = pd.read_csv(input_df_path)
        #ensure no duplicate FP_HEX in coordinates
        df_coordinates = df.merge(coordinates.drop_duplicates(subset='FP_HEX'), on='FP_HEX', how='left')

    else:
        raise FileNotFoundError("Could not find the coordinates, please verify that coordinates have been calculated")

    if reference_name:
        file_name += "_on_" + reference_name
    if method:
        file_name += "_" + method.lower()
    # save data frame annotated with t-SNE coordinates
    os.makedirs(os.path.join(PROJECT_ROOT, base_dir, folder_name), exist_ok=True)
    coordinates_path = os.path.join(PROJECT_ROOT, base_dir, folder_name, "output_" + file_name + '.csv')
    df_coordinates.to_csv(coordinates_path, index=False)
    print(f"Saved coordinates to {coordinates_path}")

    
def output_file_path(folder_name: str, file_name: str, base_dir: str = "data") -> str:
    """Path of output_<file_name>: .parquet if it exists (demo assets), otherwise .csv."""
    path = os.path.join(PROJECT_ROOT, base_dir, folder_name, "output_" + file_name)
    return path + ".parquet" if os.path.exists(path + ".parquet") else path + ".csv"


def read_output_file(path: str) -> pd.DataFrame:
    """Read an output file (.parquet or .csv)."""
    return pd.read_parquet(path) if path.endswith(".parquet") else pd.read_csv(path)


def write_parquet(df: pd.DataFrame, path: str | Path) -> None:
    """Write a dataframe to a zstd-compressed Parquet file (e.g. the demo assets)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, compression="zstd", compression_level=9, index=False)
    print(f"Saved {path} ({len(df)} rows, {Path(path).stat().st_size / 1e6:.1f} MB)")


def load_coordinates(folder_name, file_name, reference_data="", base_dir="data", method=""):
    """
    Load t-SNE coordinates from file

    :param folder_name: name of the folder
    :param file_name: name tag
    :param reference_data: If indicated, load coordinates of mapping of "file_name" on "reference_data"
    :param base_dir: base directory to load coordinates from
    :param method: method suffix of the file name, e.g. 'UMAP' -> output_[file_name]_umap.csv;
        default '' (t-SNE files)
    :return: t-SNE coordinates
    """
    if reference_data:
        file_name += f'_on_{reference_data}'
    if method:
        file_name += "_" + method.lower()
    coordinates_path = output_file_path(folder_name, file_name, base_dir)
    coordinates = read_output_file(coordinates_path)
    # mapping files of the demo contain only FP_HEX and coordinates: fetch the chemical information
    # from the output file of the dataset
    if '_on_' in file_name and 'PREFERRED_NAME' not in coordinates.columns: # only coordinates in file
        target_chemical_space = file_name.split('_on_')[0]
        data_path = output_file_path(folder_name, target_chemical_space, base_dir)
        data = read_output_file(data_path).drop(columns=['TSNE1', 'TSNE2'])
        # chemicals with the same fingerprint have the same coordinates
        coordinates = data.merge(coordinates.drop_duplicates(subset='FP_HEX'), on='FP_HEX', how='left')
        print("Compound information loaded from loaded from {}".format(data_path))
    print("Coordinates loaded from {}".format(coordinates_path))
    return coordinates

def load_model(file_name, method="tSNE", base_dir="models"):
    """
    Load model from joblib object (<base_dir>/<file_name>_trained_<method>.zlib)
    :param file_name: name tag of the original data file (e.g. 'data_market' for 'data_market.csv')
    :param method: method tag in the file name: 'tSNE' (default), 'UMAP', 'GTM'
    :param base_dir: folder relative to the project root
    :return: model object
    """
    print("--> Loading model")
    model_path = os.path.join(PROJECT_ROOT, base_dir, f"{file_name}_trained_{method}.zlib")
    print("loading joblib model from: " + model_path)
    model = joblib.load(filename=model_path)
    return model

# -----------------------------
# Modeling (for the target space)
# -----------------------------

def transform_target(model, fingerprints, offset, **kwargs):
    """
    Transform fingerprints using the provided t-SNE model

    :param model: trained t-SNE model
    :param fingerprints: fingerprint matrix, including a column "INCHIKEY"
    :param offset: model-specific offset values to correct the transformed coordinate
    :return: coordinates of the input compounds in the t-SNE space
    """
    # Prepare boolean fingerprint array
    print(f"--> Calculating mapping for {fingerprints.shape[0]} compounds")
    fingerprints = fingerprints.dropna().reset_index(drop=True)  # chemicals without a fingerprint are skipped
    X = np.array(fingerprints.drop(columns=['FP_HEX'])).astype('bool')
    print("Starting to transform")
    coordinates_target = model.transform(X, **kwargs)
    print("Transforming worked")
    coordinates_df = pd.DataFrame(coordinates_target, columns=['TSNE1', 'TSNE2'])
    coordinates_df = coordinates_df - offset.values
    coordinates_df['FP_HEX'] = fingerprints['FP_HEX'].to_numpy()
    return coordinates_df

def lookup_target(fingerprints, reference_data):
    """
    Looks up TSNE coordinates in the reference data.
    If the compound cannot be found, NaN is provided instead of spatial coordinates

    :param fingerprints: fingerprints dataframe
    :param reference_data: reference data with TSNE coordinates
    :return: dataframe with TSNE coordinates for compounds present in the reference data
    """
    fingerprints.dropna(inplace=True)
    # create a lookup map based on Fingerprints string
    lookup_map = reference_data.loc[:,['FP_HEX', 'TSNE1', 'TSNE2']]
    print("Lookup map loaded:", lookup_map.shape)
    lookup_map.drop_duplicates(subset=['FP_HEX'], inplace=True)

    # fetch coordinates where available based on first 14 letters InChIKey (basic structure)
    print("Lookup map after removing duplicates based FP_HEX:", lookup_map.shape)

    # populate coordinates from lookup map first
    lookup_coordinates_df = pd.DataFrame()
    lookup_coordinates_df['FP_HEX'] = fingerprints['FP_HEX']
    lookup_coordinates_df = lookup_coordinates_df.merge(lookup_map, how='left', on='FP_HEX')
    found_compounds = lookup_coordinates_df.dropna(subset=['TSNE1']).shape[0]
    print(f'{found_compounds} compounds (out of {fingerprints.shape[0]}) could be found in the reference space')
    return lookup_coordinates_df

def lookup_or_transform_target(model, fingerprints, offset, reference_data):
    """
    Looks up t-SNE coordinates in the reference data. For compounds that could not be found in the reference,
    t-SNE coordinates are calculated via the provided t-SNE model.

    :param model: t-SNE model object
    :param fingerprints: fingerprints dataframe
    :param offset: model-specific offset values to correct the transformed coordinate
    :param reference_data: reference data with t-SNE coordinates
    :return: coordinates for all input compounds
    """
    # lookup coordinates in reference_data
    lookup_coordinates_df = lookup_target(fingerprints, reference_data)

    # Get compounds for which no coordinates could be found in the reference space
    remaining_compounds_df = pd.DataFrame()
    remaining_compounds_df['FP_HEX'] = lookup_coordinates_df[lookup_coordinates_df['TSNE1'].isnull()].drop(columns=['TSNE1','TSNE2'])['FP_HEX'].copy()
    print(f'The remaining {remaining_compounds_df.shape[0]} compounds (out of {fingerprints.shape[0]}) need to be transformed')
    print(f'Remaining compounds have {remaining_compounds_df['FP_HEX'].nunique()} unique fingerprints')
    # get fingerprints for which t-SNE coordinates are missing
    fingerprints_unique = fingerprints.drop_duplicates(subset='FP_HEX')
    transform_fingerprints = remaining_compounds_df.merge(fingerprints_unique, how='left', on='FP_HEX')

    # transform fingerprints
    transform_coordinates_df =  transform_target(model, transform_fingerprints, offset)

    # add coordinates from lookup
    lookup_coordinates_df.dropna(subset=['TSNE1'], inplace=True)
    lookup_coordinates_df = lookup_coordinates_df[['TSNE1', 'TSNE2', 'FP_HEX']]
    coordinates_df = pd.concat([transform_coordinates_df, lookup_coordinates_df], ignore_index=True)
    return coordinates_df

# -----------------------------
# Similarity calculation
# -----------------------------
# Tanimoto similarities are computed on the fingerprints of the chemical space maps (FP_HEX: Morgan,
# radius 2, 1024 bits; see preprocessing.calculate_fingerprints), so no SMILES are parsed. Chemicals
# with the same fingerprint (e.g. isomers) are kept as separate chemicals, i.e. they are each other's
# nearest neighbours with similarity 1. Similarities depend only on the fingerprint and are therefore
# stored per unique FP_HEX.

import tempfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import rdkit
import tables as tb
from rdkit import DataStructs
from FPSim2 import FPSim2Engine
from FPSim2.io.chem import process_fp
from FPSim2.io.backends.pytables import BATCH_WRITE_SIZE, create_schema, sort_db_file
from FPSim2.io.backends.pytables import __version__ as FPSIM2_VERSION

SIMILARITY_FP_PARAMS = {"radius": 2, "fpSize": 1024}  # must match the FP_HEX fingerprints
SIMILARITY_MAX_K = 10  # largest number of nearest neighbours stored and offered in the app


# fingerprint_from_hex and fingerprints_from_hex (FP_HEX -> fingerprints) are defined in
# modules/preprocessing.py and imported above.


def create_fpsim2_engine(fp_hex: pd.Series, file_name: str | Path) -> FPSim2Engine:
    """
    Build an FPSim2 database (.h5) directly from FP_HEX fingerprints and load it.

    Same file layout as FPSim2.io.create_db_file (FPSim2 0.7.4), but the fingerprints are decoded
    from FP_HEX instead of being recalculated from SMILES. This is faster and guarantees that the
    similarities are based on exactly the fingerprints of the chemical space maps.

    Parameters
    ----------
    fp_hex : pd.Series
        FP_HEX fingerprints; all rows are kept (also duplicated fingerprints), missing values are
        skipped.
    file_name : str or Path
        Path of the database file to create (overwritten if it exists).

    Returns
    -------
    FPSim2Engine
        Engine with the fingerprints loaded into memory; mol ids are row positions in `fp_hex`.
    """
    file_name = str(file_name)
    fp_size = SIMILARITY_FP_PARAMS["fpSize"]
    filters = tb.Filters(complib="blosc2", complevel=9, fletcher32=False)
    with tb.open_file(file_name, mode="w") as h5:
        table = h5.create_table(h5.root, "fps", create_schema(fp_size), "Table storing fps",
                                filters=filters)
        config = h5.create_vlarray(h5.root, "config", atom=tb.ObjectAtom())
        for value in ["Morgan", SIMILARITY_FP_PARAMS, rdkit.__version__, FPSIM2_VERSION]:
            config.append(value)

        batch = []
        for mol_id, value in enumerate(pd.Series(fp_hex).to_numpy()):
            if not isinstance(value, str):
                continue
            fp = fingerprint_from_hex(value)
            if fp.GetNumBits() != fp_size:
                raise ValueError(f"FP_HEX fingerprint has {fp.GetNumBits()} bits, expected {fp_size}")
            batch.append(process_fp(fp, mol_id))
            if len(batch) == BATCH_WRITE_SIZE:
                table.append(batch)
                batch = []
        if batch:
            table.append(batch)
        table.cols.popcnt.create_index(kind="full")
    sort_db_file(file_name)
    return FPSim2Engine(file_name)


def knn_similarity(engine: FPSim2Engine, fp_hex: pd.Series, k: int = SIMILARITY_MAX_K,
                   exclude_self: bool = False) -> pd.DataFrame:
    """
    Tanimoto similarity of each unique query fingerprint to its k nearest neighbours in `engine`.

    Parameters
    ----------
    engine : FPSim2Engine
        Database that is searched, e.g. from `create_fpsim2_engine`.
    fp_hex : pd.Series
        FP_HEX fingerprints of the query chemicals; duplicates and missing values are dropped.
    k : int
        Number of nearest neighbours.
    exclude_self : bool
        True if the engine contains the query chemicals themselves (similarity within a dataset):
        the query's own entry (similarity 1) is not counted as a neighbour. Other chemicals with the
        same fingerprint still are.

    Returns
    -------
    pd.DataFrame
        Index 'FP_HEX' (unique queries), columns 1..k: Tanimoto similarity (dimensionless, 0-1) to
        the 1st..kth nearest neighbour in descending order; NaN if the database has fewer neighbours.
    """
    queries = pd.unique(pd.Series(fp_hex).dropna())
    similarities = np.full((len(queries), k), np.nan, dtype=np.float32)
    n_search = k + 1 if exclude_self else k
    for i, value in enumerate(queries):
        coefficients = engine.top_k(fingerprint_from_hex(value), k=n_search, threshold=0.0,
                                    metric="tanimoto")["coeff"]
        if exclude_self:
            coefficients = coefficients[1:]  # first hit: the query itself (similarity 1)
        similarities[i, :len(coefficients)] = coefficients
    return pd.DataFrame(similarities, index=pd.Index(queries, name="FP_HEX"),
                        columns=range(1, k + 1))


# parallel k-NN search (scripts/precompute_similarity.py)
_knn_engine = None  # FPSim2 engine of a worker process


def _init_knn_worker(db_file: str) -> None:
    global _knn_engine
    _knn_engine = FPSim2Engine(db_file)


def _knn_chunk(task: tuple[np.ndarray, int, bool]) -> pd.DataFrame:
    fp_hex, k, exclude_self = task
    return knn_similarity(_knn_engine, pd.Series(fp_hex), k, exclude_self)


def knn_similarity_parallel(db_file: str | Path, fp_hex: pd.Series, k: int = SIMILARITY_MAX_K,
                            exclude_self: bool = False, n_workers: int = 8,
                            chunk_size: int = 2000) -> pd.DataFrame:
    """
    `knn_similarity` for the FPSim2 database in `db_file`, split over parallel processes.

    The processes re-import the calling script (Windows): call this function in a script only
    within ``if __name__ == "__main__":``.

    Parameters
    ----------
    db_file : str or Path
        FPSim2 database file, e.g. written by `create_fpsim2_engine`.
    fp_hex : pd.Series
        FP_HEX fingerprints of the query chemicals; duplicates and missing values are dropped.
    k : int
        Number of nearest neighbours.
    exclude_self : bool
        See `knn_similarity`.
    n_workers : int
        Number of processes; 1 runs `knn_similarity` in the current process.
    chunk_size : int
        Number of query fingerprints per task.

    Returns
    -------
    pd.DataFrame
        As returned by `knn_similarity`.
    """
    queries = pd.unique(pd.Series(fp_hex).dropna())
    if n_workers <= 1 or len(queries) <= chunk_size:
        return knn_similarity(FPSim2Engine(str(db_file)), pd.Series(queries), k, exclude_self)
    tasks = [(queries[i:i + chunk_size], k, exclude_self) for i in range(0, len(queries), chunk_size)]
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_knn_worker,
                             initargs=(str(db_file),)) as pool:
        return pd.concat(pool.map(_knn_chunk, tasks))


def compute_similarity_blocks(reference_fp_hex: pd.Series, target_fp_hex: pd.Series,
                              k: int = SIMILARITY_MAX_K) -> dict[str, pd.DataFrame]:
    """
    Similarities that involve a (user) target dataset, computed at runtime.

    The similarity of the reference within itself is not computed here (too slow for large
    reference spaces); it is precomputed with scripts/precompute_similarity.py.

    Parameters
    ----------
    reference_fp_hex, target_fp_hex : pd.Series
        FP_HEX fingerprints of the reference and the target chemicals.
    k : int
        Number of nearest neighbours.

    Returns
    -------
    dict of str to pd.DataFrame
        'target_self', 'target_to_reference' and 'reference_to_target', each as returned by
        `knn_similarity`.
    """
    with tempfile.TemporaryDirectory(prefix="compass_similarity_",
                                     ignore_cleanup_errors=True) as tmp:
        reference_engine = create_fpsim2_engine(reference_fp_hex, Path(tmp, "reference.h5"))
        target_engine = create_fpsim2_engine(target_fp_hex, Path(tmp, "target.h5"))
        blocks = {
            "target_self": knn_similarity(target_engine, target_fp_hex, k, exclude_self=True),
            "target_to_reference": knn_similarity(reference_engine, target_fp_hex, k),
            "reference_to_target": knn_similarity(target_engine, reference_fp_hex, k),
        }
        del reference_engine, target_engine  # release the database files before clean-up
    return blocks


def similarity_path(folder_name: str, file_name: str, base_dir: str = "data") -> Path:
    """Precomputed similarity file <base_dir>/<folder_name>/similarity_<file_name>.parquet."""
    return Path(PROJECT_ROOT, base_dir, folder_name, f"similarity_{file_name}.parquet")


def save_similarity(blocks: dict[str, pd.DataFrame], path: Path) -> None:
    """
    Save the similarity blocks of one dataset to a parquet file.

    Parameters
    ----------
    blocks : dict of str to pd.DataFrame
        `knn_similarity` results with the same query dataset, e.g. {'self': ..., 'to_zeropm_v0.9.0': ...}.
    path : Path
        Output file with the columns 'FP_HEX' and '<block>_<j>' (j = 1..k), stored as float16.
    """
    table = pd.concat(blocks, axis=1)
    table.columns = [f"{block}_{j}" for block, j in table.columns]
    table = table.astype("float16").rename_axis("FP_HEX").reset_index()
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(path, index=False, compression="zstd")


def load_similarity_blocks(folder_name: str, file_name: str, blocks: list[str],
                           base_dir: str = "data") -> dict[str, pd.DataFrame | None]:
    """
    Load blocks from a precomputed similarity file.

    Parameters
    ----------
    folder_name, file_name : str
        Dataset whose chemicals are the queries.
    blocks : list of str
        'self' (within the dataset) and/or 'to_<file name of another dataset>'.
    base_dir : str
        Asset root ('data' or the demo assets folder).

    Returns
    -------
    dict of str to pd.DataFrame or None
        Per block: index 'FP_HEX', columns 1..k with the similarities (float32), or None if the
        file or the block does not exist.
    """
    path = similarity_path(folder_name, file_name, base_dir)
    if not path.exists():
        return {block: None for block in blocks}
    available = pq.read_schema(path).names
    columns = {block: [c for c in available if c.rsplit("_", 1)[0] == block] for block in blocks}
    table = pd.read_parquet(path, columns=["FP_HEX"] + sum(columns.values(), []))
    table = table.set_index("FP_HEX")
    loaded = {}
    for block, block_columns in columns.items():
        if block_columns:
            data = table[block_columns].astype("float32")
            data.columns = [int(c.rsplit("_", 1)[1]) for c in block_columns]
            loaded[block] = data
        else:
            loaded[block] = None
    return loaded


def mean_knn_similarity(block: pd.DataFrame, k: int) -> pd.Series:
    """Mean similarity (dimensionless, 0-1) to the k nearest neighbours, indexed by FP_HEX."""
    return block[list(range(1, k + 1))].mean(axis=1)
