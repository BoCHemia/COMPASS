import streamlit as st
import pandas as pd
import time
import os
from rdkit import Chem
from rdkit.Chem import Draw
import plotly.express as px

from modules.modeling import load_coordinates, save_coordinates
from modules.visualizing import (detect_color_type, plot_chemical_space, plot_similarity_histograms,
                                 plot_similarity_threshold_pie, plot_treemap)
from modules.preprocessing import get_demo_assets_root

def main():

    # # # ----------- RESOURCE LIMITS -----------
    minimal_columns = ['SMILES', 'INCHIKEY', 'IUPAC', 'PREFERRED_NAME',
                       'TSNE1', 'TSNE2', 'Kingdom', 'Superclass','Class', 'Subclass']

    # ----------- APP MODE LOGIC (currently 'demo' or 'full') -----------
    # The test_demo mode is only for testing the demo assets locally without downloading from Zenodo
    # each time, and should not be exposed to users in the app; this is just for development purposes
    MODE = os.getenv("COMPASS_MODE", "demo").strip().lower()

    MODE = 'test_demo'  # todo: !!!! remove !!!!
    IS_DEMO = MODE in ["demo", "test_demo"]

    if MODE == "demo":
        # current: v1.0.3
        DEMO_ZIP_URL = os.getenv("COMPASS_DEMO_ZIP_URL", "https://zenodo.org/records/24564027/files/demo_assets.zip")
        DEMO_ZIP_MD5 = os.getenv("COMPASS_DEMO_ZIP_MD5", "49ff25cde544d7a3ec066dcba1d82721")
        ASSET_ROOT = get_demo_assets_root(DEMO_ZIP_URL, expected_md5=DEMO_ZIP_MD5)

    elif MODE == "test_demo":
        ASSET_ROOT = "demo_assets"  # for testing the demo assets locally without downloading from Zenodo each time
        IS_DEMO = True

    else:
        ASSET_ROOT = "data"

    print(f'MODE={MODE}, IS_DEMO={IS_DEMO}, ASSET_ROOT={ASSET_ROOT}')  # "demo" or "full"

    # ----------- CONFIGURATION SIDEBAR -----------
    # Streamlit app title
    st.sidebar.title("🧭 Run COMPASS") # could be replaced with an image logo later
    #st.sidebar.markdown("# COMPASS\n") 

    st.sidebar.markdown("""
                        Navigate chemical spaces with COMPASS, the **COMPA**rative chemical **S**pace **S**ystem:
                """)


    # Step 1: Select reference space
    st.sidebar.markdown("### 1: Select reference chemical space")
    available_ref_spaces_dict = {'DrugBank': ['5.1.13'],  # should this automatically update with what is available in /data?
                                    'PFAS': ['nist'],
                                    'PlastChem': ['db_v1.01'],
                                    'ZeroPM': [],
                                    'COCONUT': [],
                                    'AgroTrak': ['zhang_2025']}
    
    reference_space = st.sidebar.selectbox('Select reference chemical space"', label_visibility="collapsed",
                            placeholder='Choose an option',
                            index=None,
                            options=available_ref_spaces_dict.keys(),
                            key='ref_space')
    if reference_space:
        reference_folder_name = str(reference_space)
        reference_file_name = str.lower(reference_space)

        ref_versions = available_ref_spaces_dict.get(reference_space)
        if ref_versions:

            if len(ref_versions) == 1:
                # Automatically select the single available version
                reference_space_version = ref_versions[0]
                st.sidebar.write(f"Version: **{reference_space_version}**")
            else:
                # Let the user choose
                reference_space_version = st.sidebar.selectbox('Choose version',
                                                placeholder='Choose an option',
                                                index=None,
                                                options=ref_versions,
                                                key='ref_space_version')
            if reference_space_version:
                reference_file_name = str.lower(reference_space + "_" + reference_space_version)
    
    # Step 2: Select target chemicals to map into
    st.sidebar.markdown("### 2: Select target chemicals to map into the reference space")
    target_space = st.sidebar.selectbox('Select target chemicals to map into the reference space',  label_visibility="collapsed",
                            placeholder='Choose an option',
                            index=None,
                            options= [None] + list(available_ref_spaces_dict.keys()) + ['my_own_substances'],
                            key='target_space')
    
    if target_space:
        target_folder_name = str(target_space)
        target_file_name = str.lower(target_space)

        target_versions = available_ref_spaces_dict.get(target_space)
        if target_versions: 
            if len(target_versions) == 1:
                # Automatically select the single available version
                target_space_version = target_versions[0]
                st.sidebar.write(f"Version: **{target_space_version}**")
            else:
                # Let the user choose
                target_space_version = st.sidebar.selectbox('Choose version',
                                                placeholder='Choose an option',
                                                index=None,
                                                options=target_versions,
                                                key='target_space_version_selectbox')
            if target_space_version:
                target_file_name = str.lower(target_space + "_" + target_space_version)

    # - Enable .csv upload when the user selects 'my_own_substances'
    if target_space == 'my_own_substances':
        if IS_DEMO:
            # ensure _USER folder is there
            user_folder = os.path.join(ASSET_ROOT,'_USER')
            if not os.path.exists(user_folder):
                print('Creating user folder', user_folder)
                os.makedirs(user_folder)

            st.sidebar.warning(
            "With the demo version you can visualize own substances that are part of the reference space compounds. "
            "Transforming your own dataset is available using the "
            "[full version](https://github.com/BoCHemia/global-chemical-space/tree/develop) (local installation).")

        user_target_chemicals = st.file_uploader("Upload a CSV file with your chemical substances of interest. "
                                                 "Mandatory columns: 'SMILES', 'PREFERRED_NAME'", type="csv")

        @st.cache_data
        def cache_df(df):
            # IMPORTANT: Cache the conversion to prevent computation on every rerun
            return df.to_csv(index=False).encode("utf-8")
        example_csv = pd.read_csv(os.path.join('app_data', 'example_target_chemicals.csv'))
        csv = cache_df(example_csv)

        st.sidebar.download_button(
            label="Download example file",
            data=csv,
            file_name="test_space.csv",
            mime="text/csv",
        )
        
        if user_target_chemicals:
            # I could create a userid for each session and save the file with the userid to prevent overwriting when multiple users are using the app at the same time, but for now I will just use a placeholder name and overwrite it each time; this means that if multiple users are using the app at the same time, they will overwrite each other's data, but this is a limitation we can live with for now; if we want to allow multiple users to use the app at the same time in the future, we can implement a user management system and save the files with unique user ids
            target_file_name = 'user_target_chemicals' # placeholder to allow user specified naming later
            target_folder_name = '_USER'

            # Load the uploaded data, save to data/_USER folder
            df_user = pd.read_csv(user_target_chemicals)

            # Check if mandatory columns are present in input data frame
            if not set(['SMILES', 'PREFERRED_NAME']).issubset(list(df_user.columns)):
                st.error('**Error:** The columns SMILES and PREFERRED_NAME are required in the input file.')
                st.stop()

            # if TNSE columns are provided (e.g., by accident), rename them to '[column]_input'
            df_user = df_user.rename(
                columns={col: f"{col}_input"
                        for col in ['TSNE1', 'TSNE2']
                        if col in df_user.columns})

            # save user input
            df_user.to_csv(os.path.join(ASSET_ROOT, '_USER', 'raw_' + target_file_name + '.csv'), index=False)

            # Show the input data
            st.write("Uploaded data:", df_user)
        else:
            st.info("Please upload a CSV file to proceed.")
            st.stop()

    # Step 2.5: Select similarity settings (optional)
    include_similarity = st.sidebar.checkbox("include similarity calculation")
    darkmode = st.sidebar.checkbox("dark mode")

    if IS_DEMO & include_similarity:
            st.sidebar.warning("Uploading similarity calculations are currently not available in the demo version." 
            "The full version is distributed using Docker and can be run locally on your machine;" 
            "please follow this [link](https://github.com/BoCHemia/global-chemical-space/tree/develop) and refer to the README for instructions. ")


    # Step 3: Activate mapping --  Can we make the form/button more beautiful?
    with st.sidebar.form("config_form", clear_on_submit=False, border=False): 
        submit_message = "Get chemical space mapping"
        submitted = st.form_submit_button(submit_message)  
        if submitted:
            st.session_state["submitted"] = True
            # st.cache_resource.clear()  #todo Avoid reusing cached files on resubmission?

    if "submitted" not in st.session_state:
        st.write(f"Please press the '{submit_message}' button to proceed.")
        st.stop()
    
    # - Check if everything is set up correctly
    if st.session_state.get("submitted", False):
        missing = []
        if reference_space is None:
            missing.append("reference space")
        if (available_ref_spaces_dict.get(reference_space)) and (reference_space_version is None):
            missing.append("reference version")

        if (available_ref_spaces_dict.get(target_space)) and (target_space_version is None):
            missing.append("target version")

        if target_space == "my_own_substances" and user_target_chemicals is None:
            missing.append("CSV file with target chemicals")

        # Check that something is missing.
        if missing:
            st.warning("Please provide: " + ", ".join(missing))
            st.stop()

        # Check that the pair selected is allowed based on the config/allowed_mappings.py file
        from config.allowed_mappings import is_mapping_allowed, ALLOWED_MAPPINGS
        if target_space != "my_own_substances":
            if not is_mapping_allowed(reference_space, target_space):
                # Helpful message: show allowed targets for the chosen reference
                allowed_targets = sorted({t for (r, t) in ALLOWED_MAPPINGS if r == reference_space})
                st.error(
                    f"Due to the nature of the selected spaces, mapping **{target_space} into {reference_space}** is not supported.\n"
                )
                st.markdown(
                    f"Please refer to our ")
                st.page_link('pages/1_userguide.py',label='User guide', icon='⬅️')
                st.markdown(
                    f"section for details. "
                    f"Supported targets for **{reference_space}**: \n\n"
                    f"{', '.join(allowed_targets) if allowed_targets else 'None'}"
                )
                st.stop()

        st.sidebar.info("You have selected to map {} into {}".format(target_space, reference_space)) 

        # todo: not sure if this should be here
        # st.cache_resource.clear()  # Clear cached model to prevent memory issues;
        # one problem is that it would clear the cached csv too so consider more targeted cache clearing in the future


    # ----------- END OF CONFIGURATION, START OF APP -----------

    # ----------- DATA LOADING AND TRANSFORMATION SECTION -----------
    # - Transform user data and calculate coordinates (if needed)

    # ----------- Full app feature ------------ #todo
    # import Capabilities
    # APP_MODE = os.getenv("COMPASS_MODE", "demo") # 'demo' or 'full_app'
    # caps = Capabilities.from_mode(APP_MODE)
    # This capabilities thing can be used for an intermediate solution
    # For example "lightweight" app hosted by EAWAG with some of the smaller reference spaces. PFAS?

    ###### Load selected datasets #####
    @st.cache_data
    def load_coordinates_to_cache(folder_name, file_name, reference_data=""):
        # IMPORTANT: Cache the conversion to prevent computation on every rerun
        return load_coordinates(folder_name, file_name, reference_data, base_dir=ASSET_ROOT)

    @st.cache_data
    def save_coordinates_to_cache(coordinates, folder_name, file_name, reference_name):
        save_coordinates(coordinates, folder_name, file_name, reference_name, base_dir=ASSET_ROOT)

    # load reference coordinates
    reference_coordinates_full = load_coordinates_to_cache(reference_folder_name, reference_file_name)
    print("Loading reference coordinates complete")

    if target_space == 'my_own_substances':
        with st.spinner("Calculating the chemical space mapping; this may take several minutes", show_time=True):
            time.sleep(1)

            progress_bar = st.progress(0)
            status_userdata = st.empty()

            from modules.preprocessing import standardize_structures, calculate_fingerprints, save_user_file, save_fingerprints, get_classyfire_data

            progress_bar.progress(5)

            # - preprocessing
            status_userdata.info("Preprocessing user data")
            df_user = standardize_structures(df_user)

            progress_bar.progress(15)

            classyfire_columns = ["Kingdom", "Superclass", "Class", "Subclass"]
            # add missing ClassyFire columns (empty), so that all four exist
            for c in classyfire_columns:
                if c not in df_user.columns:
                    df_user[c] = None
            df_user[classyfire_columns] = df_user[classyfire_columns].astype(object)

            # ClassyFire information provided by the user is kept; only records without any
            # ClassyFire information are complemented with available ClassyFire data
            no_cf = df_user[classyfire_columns].isna().all(axis=1)
            if no_cf.any():
                status_userdata.info(f"No ClassyFire information provided for {no_cf.sum()} of {len(df_user)} substances; "
                                     "complementing with available ClassyFire data.")
                if IS_DEMO:  # classes of the selected reference space (exact InChIKey)
                    classyfire = (reference_coordinates_full[["INCHIKEY"] + classyfire_columns]
                                  .drop_duplicates(subset="INCHIKEY").set_index("INCHIKEY"))
                    keys = df_user.loc[no_cf, "INCHIKEY"]
                else:  # ClassyFire look-up table (first 14 InChIKey characters)
                    classyfire = get_classyfire_data(df_user.loc[no_cf, "INCHIKEY"], base_dir=ASSET_ROOT).set_index("INCHIKEY14")
                    keys = df_user.loc[no_cf, "INCHIKEY"].str[:14]
                for c in classyfire_columns:
                    df_user.loc[no_cf, c] = keys.map(classyfire[c]).values

                missing_cf = df_user['Superclass'].isna().sum()
                if missing_cf>0:
                    found_cf = len(df_user) - missing_cf
                    st.warning(f"ClassyFire information found for {found_cf} out of {len(df_user)} ({found_cf / len(df_user):.1%}).  \n"
                               "Consider adding ClassyFire information to your input file to get a full classification.")
                else:
                    status_userdata.status("ClassyFire information merged; all substances have taxonomy information.")

                save_user_file(user_dataframe=df_user, folder_name=target_folder_name, file_name=target_file_name, base_dir=ASSET_ROOT)
                
                progress_bar.progress(20)
                status_userdata.info("User data was preprocessed and saved in user folder")

            # - fingerprints
            status_userdata.info("Calculating fingerprints")
            new_fingerprints, df_user = calculate_fingerprints(df_user)
            save_user_file(user_dataframe=df_user, folder_name=target_folder_name, file_name=target_file_name, base_dir=ASSET_ROOT)
            save_fingerprints(fingerprints=new_fingerprints, folder_name=target_folder_name, file_name=target_file_name, base_dir=ASSET_ROOT)
            
            progress_bar.progress(30)
            status_userdata.info("Fingerprints have been calculated and saved")

            if IS_DEMO:
                from modules.modeling import lookup_target
                # lookup user input data
                target_coordinates = lookup_target(new_fingerprints, reference_coordinates_full)
                # count number of compounds found through lookup
                n_found, n_total = target_coordinates['TSNE1'].count(), target_coordinates.shape[0]
                st.warning(f"Found {n_found} out of {n_total} ({n_found / n_total:.1%}) input target chemicals "
                           f"within {reference_folder_name} reference space.  \n"
                           "Consider mapping your own data in the Docker app (full version) to get a more complete mapping.")

            else:
                from modules.modeling import (load_model, load_model_offset, lookup_or_transform_target)
                # load tSNE model object
                status_userdata.info("Loading trained reference model; this takes 1-3 mins")

                st.cache_resource(scope="session", show_spinner=True)(load_model)  # Cache the model loading to prevent reloading on every rerun; scope=session ensures it's loaded once per user session
                model = load_model(reference_file_name)

                st.cache_resource(scope="session", show_spinner=False)(load_model_offset)
                offset = load_model_offset(reference_file_name)

                status_userdata.info("Loading model complete")
                progress_bar.progress(75)

                # lookup or transform user input data
                status_userdata.info("Calculating coordinates for user target chemicals mapped into selected reference space")
                target_coordinates = lookup_or_transform_target(model, new_fingerprints, offset, reference_coordinates_full)

            progress_bar.progress(95)
            status_userdata.info("Calculation complete...saving coordinates.")
            save_coordinates_to_cache(coordinates=target_coordinates,
                                folder_name=target_folder_name,
                                file_name=target_file_name,
                                reference_name=reference_file_name)
            progress_bar.progress(100)

            # - empty progress bars and status after a short delay
            time.sleep(1)
            progress_bar.empty()
            status_userdata.empty()

    # ----------- Shared feature full app and demo -------------------------------------
    # - load reference and target coordinates
    project_progress_bar = st.progress(0)
    status = st.empty()

    with st.spinner("Drawing chemical space map...", show_time=True):

        time.sleep(3)
        project_progress_bar.progress(10)

        # The plotly for the reference space is still too much to handle when there are >25k points, so for the demo we will only show a subset of the reference space; for the full app we can show the full reference space since it will be hosted locally and not have the same performance issues as Streamlit Cloud; this is a temporary solution until we can implement more advanced solutions for handling large datasets in Streamlit Cloud (e.g., datashader, server-side rendering, etc.)
        if IS_DEMO:
            MAX_REF_POINTS = 450_000  # tune
            if len(reference_coordinates_full) > MAX_REF_POINTS:
                reference_coordinates = reference_coordinates_full.sample(n=MAX_REF_POINTS, random_state=0)
            else:
                reference_coordinates = reference_coordinates_full
        else:
            reference_coordinates = reference_coordinates_full

        # load target coordinates
        if target_space:
            target_coordinates = load_coordinates_to_cache(target_folder_name, target_file_name, reference_data=reference_file_name)
            status.info("Loading target coordinates complete")
            project_progress_bar.progress(60)

        # Similarity calculation
        if include_similarity:
            if not IS_DEMO:
                status.info("Calculating similarity between target and reference chemicals")
                from modules.modeling import create_fpsim2_engine, compute_similarity_fpsim2, extract_knn_results

                max_k = 10  # maximum number of neighbors we want to allow based on calculation speed - should check what is feasible

                # Reference to Target
                engine, valid_idx = create_fpsim2_engine(target_coordinates, file_name=os.path.join("/tmp", f"fp_{target_file_name}"), smiles_col="SMILES")
                knn_result_ref, valid_idx_ref = compute_similarity_fpsim2(engine, reference_coordinates, smiles_col='SMILES', k=max_k)
                knn_sim_ref, knn_idx_ref = extract_knn_results(knn_result_ref, valid_idx_ref, max_k)
                project_progress_bar.progress(80)

                # Target (self-similarity)
                knn_result_self, valid_idx_self= compute_similarity_fpsim2(engine, target_coordinates, smiles_col='SMILES', k=max_k+1)
                knn_sim_self, knn_idx_self= extract_knn_results(knn_result_self, valid_idx_self, max_k+1)
                project_progress_bar.progress(90)
            else:
                pass
                # load pre-calculated similarity for demo ???

        project_progress_bar.progress(100)
        status.success("Done!!!")

        # - empty progress bars and status after a short delay
        time.sleep(1)
        project_progress_bar.empty()
        status.empty()

   # ----------- END DATA LOADING AND TRANSFORMATION SECTION -----------



    ### ----------- VISUALIZATION SECTION -----------  ###
    ###### Plot 1: Plot user target chemicals on reference space #####
    @st.fragment
    def fragment_plot_chemical_space():    # defining a fragment functions ensure that Streamlit only reruns this part when selecting hue column

        # Default marker settings
        marker_size_reference = 3
        alpha_reference = 0.7
        marker_size_target = 3
        alpha_target = 0.7

        # - Color settings
        custom_hex_30 = [
            "#f9f871",  # bright yellow — Lipids and lipid-like molecules
            "#1A7A6E",  # dark teal — Organoheterocyclic compounds
            "#3ABFCF",  # turquoise — Benzenoids
            "#9B5FA5",  # purple-pink — Hydrocarbons
            "#D4A0CC",  # pale pink-purple — Hydrocarbon derivatives
            "#C02040",  # deep red — Organic acids and derivatives
            "#1530A8",  # deep navy-blue — Organic nitrogen compounds
            "#ea5785",  # bright orange — Organic oxygen compounds
            "#35B84A",  # forest green — Organohalogen compounds
            "#948800",  # dark olive — Organosulfur compounds
            "#FF8C42",  # orange — Organophosphorus compounds
            "#5B2D8E",  # deep purple — Alkaloids and derivatives
            "#B8E865",  # light green — Phenylpropanoids and polyketides
            "#0F7A50",  # dark green — Lignans, neolignans and related compounds
            "#45B8B3",  # teal — Nucleosides, nucleotides, and analogues
            "#4A88D8",  # steel blue — Organometallic compounds
            "#7A9FB5",  # muted blue-grey — Mixed metal/non-metal compounds
            "#1A2255",  # dark navy — Homogeneous metal compounds
            "#A8DCFA",  # pale sky blue — Homogeneous non-metal compounds
            "#C5E5E0",  # pale aqua — Inorganic salts
            "#245060",  # dark teal-grey — Miscellaneous inorganic compounds
            "#2A0020",  # near-black — not assigned
            "#C8389A",  # magenta — Organic 1,3-dipolar compounds
            "#6B3030",  # dark brown-red — Acetylides
            "#C8C0F0",  # pale lavender — Allenes
            "#7A0848",  # dark wine — Carbides
            "#8870E0",  # lavender — Organic Polymers
            "#FFD8A0",  # pale peach — Organic salts
            "#FF85B0",  # pink — Organic cations
            "#7AFFD8",  # mint — Organic anions
        ]
        setattr(px.colors.qualitative, 'Chemistry_30', custom_hex_30)
        available_palettes_discrete = [
            name for name in dir(px.colors.qualitative)
            if not name.startswith("_")
               and isinstance(getattr(px.colors.qualitative, name), list)
        ]
        available_palettes_continuous = px.colors.named_colorscales()
        custom_palette_ref = None
        custom_palette_target = None

        show = st.toggle("Visualize selected molecule")
        col_plot, col_info = st.columns([3, 1 if show else 0.01])

        with col_plot:
            with st.container(border=False):

                def allowed_hue_columns(file_name):
                    classyfire = ['Kingdom', 'Superclass', 'Class', 'Subclass']
                    if 'zhang' in file_name:
                        hue_columns = classyfire + ['Chemical class', 'Primary target class', 'Mode of action',
                                                    'Mode of action group']
                    else:
                        hue_columns = classyfire

                    return hue_columns

                cols = st.columns(3)
                if target_space:
                    dataset_to_color = cols[0].selectbox("Choose a dataset to customize coloring",
                                                         ["Reference", "Target", "None"], index=2)
                else:
                    dataset_to_color = cols[0].selectbox("Choose a dataset to customize coloring", ["Reference"],
                                                         index=0)


                if dataset_to_color == "Reference":
                    hue_options_ref = [None] + list(
                        set(reference_coordinates.columns) & set(allowed_hue_columns(reference_file_name)))

                    if include_similarity:
                        hue_options_ref += ['Similarity']

                    hue_ref = cols[1].selectbox("Color reference by", hue_options_ref, index=0)
                    hue_target = None  # reset target coloring

                else:
                    if target_space == 'my_own_substances':
                        drop_list = ['ID', 'CASRN', 'PREFERRED_NAME', 'INCHIKEY', 'SMILES', 'standardized SMILES', 'TSNE1', 'TSNE2',
                                     'FP_HEX', 'IUPAC', 'InChI']
                        hue_options_target = [None] + [c for c in list(target_coordinates.columns) if c not in drop_list]
                    else:
                        hue_options_target = [None] + list(
                            set(target_coordinates.columns) & set(allowed_hue_columns(target_file_name)))

                    if (not 'user' in target_file_name) and include_similarity:
                        hue_options_target += ['Similarity']

                    hue_target = cols[1].selectbox("Color target by", hue_options_target, index=0)
                    hue_ref = None  # reset reference coloring

                # Advanced settings (collapsed by default)
                settings = cols[2].selectbox("Display settings", ["Default", "Advanced"], index=0)
                if settings == "Advanced":
                    marker_size_reference = cols[0].slider(
                        "Marker size reference",
                        min_value=0.5,
                        max_value=30.0,
                        value=3.0
                    )
                    alpha_reference = cols[1].slider(
                        "Opacity reference",
                        min_value=0.0,
                        max_value=1.0,
                        value=0.7,
                        step=0.05
                    )
                    if hue_ref:
                        color_type_ref = detect_color_type(reference_coordinates[hue_ref])
                        custom_palette_ref = cols[2].selectbox(
                            "Color palette reference",
                            options=(available_palettes_continuous if color_type_ref == 'continuous'
                                     else available_palettes_discrete),
                    )
                    if target_space:
                        marker_size_target = cols[0].slider(
                            "Marker size target",
                            min_value=0.5,
                            max_value=30.0,
                            value=3.0
                        )
                        alpha_target = cols[1].slider(
                            "Opacity target",
                            min_value=0.0,
                            max_value=1.0,
                            value=0.5,
                            step=0.05
                        )
                        if hue_target:
                            color_type_target = detect_color_type(target_coordinates[hue_target])
                            custom_palette_target = cols[2].selectbox(
                                "Color palette target",
                                options=(available_palettes_continuous if color_type_target == 'continuous'
                                         else available_palettes_discrete),
                        )

                # similarity settings
                if include_similarity and not IS_DEMO:  # hue_ref=='Similarity' or hue_target=='Similarity':
                    similarity_k = cols[0].number_input("Number of nearest neighbors for similarity", min_value=1,
                                                        max_value=max_k, value=5)
                    similarity_threshold = cols[1].selectbox("Similarity threshold", [None, 'default', 'custom'],
                                                            index=0,
                                                            help="default = mean similarity of target chemicals to their k nearest neighbors within the target set.")

                    similarity_ref = knn_sim_ref.iloc[:, :similarity_k].mean(axis=1)
                    similarity_target = knn_sim_self.iloc[:, 1:similarity_k + 1].mean(axis=1)
                    default = similarity_target.mean() - 0.5*similarity_target.std() # Tetko

                    if similarity_threshold is None: # "Similarity" is continuous
                        threshold = None
                        reference_coordinates['Similarity'] = similarity_ref
                        target_coordinates['Similarity'] = similarity_target

                    else: # "Similarity" is binary (above threshol = True)
                        if similarity_threshold == 'default':
                            threshold = default

                        elif similarity_threshold == 'custom':
                            
                            threshold = cols[1].slider("Similarity threshold", min_value=0.0, max_value=1.0,
                                                    value=default)

                        reference_coordinates['Similarity'] = (similarity_ref >= threshold)
                        target_coordinates['Similarity'] = (similarity_target >= threshold)

            binary_color_map = {True: '#1f77b4', False: "#E9AAAA"}

            # - reference set
            hover_data_ref_preferred = ['Superclass', 'Class', 'Subclass', 'CASRN']
            hover_data_ref_available = [c for c in hover_data_ref_preferred if c in reference_coordinates.columns]

            if hue_ref:
                color_type_ref = detect_color_type(reference_coordinates[hue_ref])
                # check custom palette
                if custom_palette_ref:
                    palette_ref = (custom_palette_ref if color_type_ref != 'binary' else binary_color_map)
                else:
                    palette_ref = ('Chemistry_30' if hue_ref == 'Superclass'
                                   else 'Alphabet' if color_type_ref == 'discrete'
                                   else binary_color_map if color_type_ref == 'binary'
                                   else 'Spectral')


                figure = plot_chemical_space(reference_coordinates, nametag=reference_folder_name + ' reference space',
                                             hover_name='PREFERRED_NAME', hover_data=hover_data_ref_available,
                                             column_for_color_map=hue_ref, color_type=color_type_ref,
                                             palette=palette_ref, size=marker_size_reference, opacity=alpha_reference)
            else:
                color = ('dimgrey' if darkmode else 'lightgrey')
                figure = plot_chemical_space(reference_coordinates, nametag=reference_folder_name + ' reference space',
                                             hover_name='PREFERRED_NAME', hover_data=hover_data_ref_available,
                                             color=color, size=marker_size_reference, opacity=alpha_reference)

            # - target set
            if target_space:
                hover_data_preferred = ['Superclass', 'Class', 'Subclass', 'CASRN']
                hover_data_available = [c for c in hover_data_preferred if c in target_coordinates.columns]

                if hue_target:

                    color_type_target = detect_color_type(target_coordinates[hue_target])
                    # check custom palette
                    if custom_palette_target:
                        palette_target = (custom_palette_target if color_type_target != 'binary' else binary_color_map)
                    else:
                        palette_target = ( 'Chemistry_30' if hue_ref == 'Superclass'
                                            else 'Alphabet' if color_type_target == 'discrete'
                                            else binary_color_map if color_type_target == 'binary'
                                            else 'Spectral')

                    figure_1 = plot_chemical_space(target_coordinates, nametag=target_folder_name + ' target space',
                                                   map_on=figure,
                                                   hover_name='PREFERRED_NAME', hover_data=hover_data_available,
                                                   column_for_color_map=hue_target, color_type=color_type_target,
                                                   palette=palette_target,
                                                   symbol='diamond', size=marker_size_target, opacity=alpha_target)
                else: # no target hue indicated, show b&w
                    color = ('white' if darkmode else 'black')
                    figure_1 = plot_chemical_space(target_coordinates, nametag=target_folder_name + ' target space',
                                                   map_on=figure,
                                                   hover_name='PREFERRED_NAME', hover_data=hover_data_available,
                                                   color=color,
                                                   symbol='diamond', size=marker_size_target, opacity=alpha_target) # previously: size=3, opacity=0.7)

            else: # no target space
                figure_1 = figure

            selected = st.plotly_chart(figure_1, on_select='rerun', config={
                                                                            "displaylogo": False,
                                                                            "toImageButtonOptions": {
                                                                                    "format": "png",
                                                                                    "filename": "chemical_space",
                                                                                    "height": 2000,
                                                                                    "width": 3000,
                                                                                    "scale": 2
                                                                                }
                                                                             })
        # render selected molecule
        with col_info:
            if show:
                st.subheader("Selected molecule")
                if selected:
                    selected_datapoint = selected["selection"]["points"]
                    if selected_datapoint:
                        # st.markdown(selected_datapoint[0])
                        name = selected_datapoint[0]['hovertext']
                        origin = selected_datapoint[0]["customdata"][-1] # data origin to be found
                        if 'reference space' in origin:
                            row = reference_coordinates[reference_coordinates['PREFERRED_NAME']==name]
                        elif 'target space' in origin:
                            row = target_coordinates[target_coordinates['PREFERRED_NAME']==name]
                        else:
                            st.markdown(f"No data found for {origin}")
                        # if several compounds have the same coordinates, only the first hit is shown
                        first_row = row.iloc[0]
                        # visualize smiles
                        mol = Chem.MolFromSmiles(first_row["SMILES"])
                        st.image(Draw.MolToImage(mol, size=(300, 300)))
                        # Add info
                        st.markdown("### Properties")
                        st.write(f"**Data origin:** {origin}")
                        st.write(f"**Name:** {name}")
                        st.write(f"**SMILES:** {first_row['SMILES']}")
                        st.write(f"**InChIKey:** {first_row['INCHIKEY']}")
                else:
                    st.info("Select a molecule from the plot.")

        # Add similarity plots if similarity is included
        if include_similarity and not IS_DEMO:
            col1, col2 = st.columns(2)  # create two columns

            with col1:
                figure_2 = plot_similarity_histograms(similarity_ref, similarity_target, threshold=threshold, darkmode=darkmode)
                with st.container(border=True):
                    st.plotly_chart(figure_2, width='stretch', config={"displaylogo": False,
                                                                                "toImageButtonOptions": {
                                                                                    "format": "png",
                                                                                    "filename": "similarity_histogram",
                                                                                    "height": 800,
                                                                                    "width": 1000,
                                                                                    "scale": 2
                                                                                }
                                                                             })

            with col2:
                if threshold is not None:
                    figure_3 = None
                    if dataset_to_color == 'Reference':
                        figure_3 = plot_similarity_threshold_pie(similarity_ref, set_name='Reference',
                                                                 threshold=threshold)
                    elif dataset_to_color == 'Target':
                        figure_3 = plot_similarity_threshold_pie(similarity_target, set_name='Target',
                                                                 threshold=threshold)

                    if figure_3 is not None:
                        with st.container(border=True):
                            st.plotly_chart(figure_3, width='stretch', config={"displaylogo": False,
                                                                                "toImageButtonOptions": {
                                                                                    "format": "png",
                                                                                    "filename": "piechart",
                                                                                    "height": 800,
                                                                                    "width": 1000,
                                                                                    "scale": 2
                                                                                }
                                                                             })

        return


    with st.container(border=True):
        fragment_plot_chemical_space()


    ###### Plot 2: Treemap #####

    @st.fragment
    def fragment_plot_treemap():
        #st.subheader("ClassyFire Taxonomy distribution")
        # - Color settings
        available_palettes_discrete = [
            name for name in dir(px.colors.qualitative)
            if not name.startswith("_")
               and isinstance(getattr(px.colors.qualitative, name), list)
        ]
        custom_palette = None
        # Advanced settings (collapsed by default)
        col1, col2 = st.columns([3, 1])
        with col2:
            settings = col2.selectbox("Color settings", ["Default settings", "Custom palette"], index=0, label_visibility='collapsed')
            if settings == "Custom palette":
                custom_palette = st.selectbox("Color palette",
                    options=(available_palettes_discrete),
                    )


        required = {"Superclass", "Class", "Subclass"}
        palette = ('Chemistry_30' if custom_palette is None else custom_palette)

        # --- Reference ---
        if required.issubset(reference_coordinates.columns):
            st.markdown('**' +reference_folder_name + ' reference space**')
            fig_reference = plot_treemap(reference_coordinates, palette=palette)
            st.plotly_chart(fig_reference, width='stretch', config={"displaylogo": False,
                                                                                "toImageButtonOptions": {
                                                                                    "format": "png",
                                                                                    "filename": "treemap_reference",
                                                                                    "height": 1000,
                                                                                    "width": 2500,
                                                                                    "scale": 2
                                                                                }
                                                                             })
        else:
            st.info(
                "Reference dataset does not contain required "
                "ClassyFire taxonomy columns."
            )

        # --- Target ---
        if target_space and required.issubset(target_coordinates.columns):
            st.markdown('**' +target_folder_name + ' target space**')
            fig_target = plot_treemap(target_coordinates, palette=palette)
            st.plotly_chart(fig_target, width='stretch', config={"displaylogo": False,
                                                                                "toImageButtonOptions": {
                                                                                    "format": "png",
                                                                                    "filename": "treemap_target",
                                                                                    "height": 1000,
                                                                                    "width": 2500,
                                                                                    "scale": 2
                                                                                }
                                                                             })
        elif target_space:
            st.info(
                "Target dataset does not contain required "
                "ClassyFire taxonomy columns."
            )
        else:
            st.info(
                "No target dataset provided. "
            )

    with st.container(border=True, width='stretch'):
        fragment_plot_treemap()



if __name__ == '__main__':
    main()
    print('app is running')
    #todo: clear the user folder after the app is closed? or after a certain time period? to prevent storage issues when hosting in EAWAG
    # todo: The u should know that if they install the app locally, the data will be stored on their computer in the /data/_USER folder, and they can delete it whenever they want