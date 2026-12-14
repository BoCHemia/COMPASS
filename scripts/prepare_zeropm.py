from config.datasets import DATASETS
from modules.preprocessing import *
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# -----------------------------
# INPUT
# -----------------------------

# Data: ZeroPM database of marketed chemicals
# The data was downloaded via https://pubchem.ncbi.nlm.nih.gov/source/25168 on 10/10/2025
# Query for ZeroPM substances :
# --> https://pubchem.ncbi.nlm.nih.gov//#query=Sg3v6Dv9XkFpa1xy3goVVMyEgOSUWaHQ2_W6nMDkqJ3A_ZQ&selected_id_type=cid
# Query for ZeroPM compounds :
# --> https://www.ncbi.nlm.nih.gov/pccompound?cmd=HistorySearch&hinit=true&query_key=8&WebEnv=MCID_68e8e425746347fdcf94f5e6
# The 140,161 ZeroPM substances were linked to 137,915 unique PubChem compounds (due to duplicate CID entries in ZeroPM list)
# Link to git repository: github.com/ZeroPM-H2020/global-chemical-inventory-database
# The downloaded file PubChem_compound_cache_46RGTSiBTT16E8UKR3KMLFXwgJC3R6Z-3Fu9MsdKrzPHU5M.csv was renamed to raw_zeropm_v0.9.0.csv
# Citation: to be added

input_path = os.path.join(PROJECT_ROOT, "data")
temp_path = os.path.join(PROJECT_ROOT, "temp")

folder_name = "ZeroPM"
file_name = DATASETS[folder_name]


# -----------------------------
# PREPROCESSING
# -----------------------------

df_raw = pd.read_csv(os.path.join(input_path, folder_name, f"raw_{file_name}.csv"))

df_raw.rename(columns = {"Compound_CID": "CID",
                        "Name": "PREFERRED_NAME",
                         "IUPAC_Name": "IUPAC",
                         "InChIKey": "INCHIKEY",
                         "InChI": "INCHI"}, inplace=True)

df = df_raw[["CID", "PREFERRED_NAME", "IUPAC", "INCHIKEY", "SMILES", "INCHI"]]

# -----------------------------
# GET PUBCHEM DATA - missing names
# -----------------------------

df_missing_names = df[df['PREFERRED_NAME'].isna()]

output_file = os.path.join(temp_path, f"{file_name}_pubchem.csv")
pubchem = get_pubchem_data(df_missing_names, output_file, 'INCHIKEY', search_columns=[("INCHIKEY", "inchikey")], resume=False)

df_pubchem = df.merge(pubchem[["CID", "IUPAC", "PREFERRED_NAME"]], on='CID', how='left', suffixes=("", "_fill"))

df_pubchem.fillna({'IUPAC': df_pubchem['IUPAC_fill']}, inplace=True)
df_pubchem = df_pubchem.drop(columns='IUPAC_fill')

df_pubchem.fillna({'PREFERRED_NAME': df_pubchem['PREFERRED_NAME_fill'].fillna(df_pubchem["INCHIKEY"])}, inplace=True)
df_pubchem = df_pubchem.drop(columns='PREFERRED_NAME_fill')

print("Dropping ", df_pubchem.duplicated().sum(), " duplicate rows.")
df_pubchem = df_pubchem.drop_duplicates().reset_index(drop=True)

# -----------------------------
# Standardize SMILES
# -----------------------------
df_std = standardize_structures(df_pubchem)
df_std["standardized SMILES"] = df_std["standardized SMILES"].replace('', np.nan)

print("Dropping ", df_std["standardized SMILES"].isna().sum(), " records with missing structures after standardization.")
df_std = df_std.dropna(subset=["standardized SMILES"]).reset_index(drop=True)

print(df_std.duplicated(subset=["INCHIKEY"]).sum(), " duplicate INCHIKEYs found after standardization.")
print(df_std.duplicated(subset=["standardized SMILES"]).sum(), " duplicate or isomeric structures after standardization.")

# intermediate - without classyfire
# df_noCF = df_std.drop_duplicates(subset=["standardized SMILES"]).reset_index(drop=True)
df_std.to_csv(os.path.join(input_path, folder_name, f"input_{file_name}_noCF.csv"), index=False)


# -----------------------------
# MERGE WITH CLASSYFIRE DATA
# -----------------------------

print("Merging with Classyfire data ...")
classyfire = get_classyfire_data(df_std["INCHIKEY"])
df_classyfire = (df_std.assign(INCHIKEY14=df_std["INCHIKEY"].str[:14])
                 .merge(classyfire, on='INCHIKEY14', how='left').drop(columns='INCHIKEY14'))

# -----------------------------
# REPORT MISSING DATA
# -----------------------------

df_missing = df_classyfire[df_classyfire['Kingdom'].isna()][["INCHIKEY", "SMILES"]]

out_dir = os.path.join(temp_path, "ClassyFire")
os.makedirs(out_dir, exist_ok=True)
missing_path = os.path.join(out_dir, f"{file_name}_missing_classyfire.csv")
df_missing.to_csv(missing_path, index=False)

print(f"{len(df_missing)} of {len(df_classyfire)} entries ({len(df_missing)/len(df_classyfire):.1%}) have no ClassyFire classification. List saved in {missing_path}.")

# -----------------------------
# FINGERPRINTS
# -----------------------------
# Morgan fingerprints (radius 2, 1024 bits) are calculated here and stored as FP_HEX in
# input_<file>.csv; all other scripts decode them from there (load_fingerprints).
_, df_classyfire = calculate_fingerprints(df_classyfire)

print(f"Data preparation complete. Saving input_{file_name}.csv.")
df_classyfire.to_csv(os.path.join(input_path, folder_name, f"input_{file_name}.csv"), index=False)
print("Shape of ZeroPM dataframe:", df_classyfire.shape)
