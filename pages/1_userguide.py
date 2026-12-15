import streamlit as st


st.set_page_config(
    page_title="COMPASS app",
    page_icon="🧭",
    layout="wide"
)

st.title("⚙️ User guide")
st.markdown("""
COMPASS (**COMPA**rative chemical **S**ub-**S**paces) is an interactive tool for visualizing,
navigating, and comparing chemical spaces.

The application allows users to map chemical datasets onto harmonized reference spaces,
helping to locate and explore chemical data sets in relation to known chemical landscapes.""")
st.subheader("Demo vs. full version")
st.markdown("""
The online [demo version](compass-demo.streamlit.app) can only map compounds that are already part of the selected reference space.
Therefore, the similarity perspective is limited to **How similar is the target to the reference?** for these chemicals.
To transform all of your own chemicals to one of the reference spaces using a pretrained t-SNE model, you can run COMPASS locally ([instructions here](https://github.com/BoCHemia/COMPASS)).
The local installation requires approx. 10 GB of free storage space on your computer to store data and models.
""")

st.divider()

# -------------------------------------------------------------------------------------
# Getting Started
# -------------------------------------------------------------------------------------

st.header("🚀 Getting started")


with st.expander("1️⃣ Select a reference chemical space", expanded=False):
    st.markdown("""
Available reference spaces include:

- **DrugBank** – pharmaceuticals and drug-like molecules
- **PFAS** – per- and polyfluoroalkyl substances
- **PlastChem** – plastic-related chemicals
- **ZeroPM**
- **COCONUT** – natural products
- **AgroTrak** – agrochemicals

The selected reference space defines the landscape onto which target compounds are visualized.
""")

with st.expander("2️⃣ Select target chemicals"):
    st.markdown("""
Target compounds can be:

- A predefined dataset
- Your own dataset 

Target compounds are projected into the selected reference space and displayed alongside the reference chemicals.
""")

with st.expander("3️⃣ Generate the mapping"):
    st.markdown("""
After selecting a reference and target dataset:

✅ Click **Get chemical space mapping**

COMPASS will calculate the 2D coordinates and generate the visualization.
""")

st.divider()

# -------------------------------------------------------------------------------------
# Main Visualization
# -------------------------------------------------------------------------------------

st.header("🗺️ Chemical space map")

st.markdown("""
The main visualization is an interactive two-dimensional map of chemical space. 
Chemically similar structures tend to be clustered together.
""")

col1, col2 = st.columns(2)

with col1:
    left = st.container(border=True)
    left.write("""
**Reference compounds**

• Grey by default  
• Can be colored by taxonomy or similarity
""")

with col2:
    right = st.container(border=True)
    right.write("""
**Target compounds**

• Black/white by default  
• Can be colored independently
""")

st.subheader("Hints")
st.markdown("""
- Tick the dark mode box if your browser runs in dark mode
- Use the navigation bar on the top right of the plot to zoom into a region of interest
- Enjoy the map in full screen mode
- Click on the camera icon to download the map as high-resolution .png file
- Click on a data label to add/remove the selected category from the map, double-click to reverse the selection.
""")
st.divider()

# -------------------------------------------------------------------------------------
# Display Controls
# -------------------------------------------------------------------------------------

st.header("🎨 Display controls")

with st.expander("Dataset Coloring", expanded=True):
    st.markdown("""
                **Choose a dataset to customize coloring**:
                """)

    st.markdown("""
                By default, Classyfire classes are provided for coloring:
                
                - Kingdom
                - Superclass
                - Class
                - Subclass
                
                When mapping your own data, columns in the uploaded table are available for coloring in addition.
                """)

with st.expander("Advanced Display Settings"):
    st.markdown("""
                Open **Display settings → Advanced** to customize marker settings.
                
                Control 
                - **marker size** 
                - **opacity** 
                - **color palette**
                independently for both reference and target compounds.
                
                """)

st.divider()

# -------------------------------------------------------------------------------------
# Molecule Inspection
# -------------------------------------------------------------------------------------

st.header("🔍 Molecule inspection")

st.markdown("""
Enable **Visualize selected molecule** to show structure of selected molecule.

Displayed information includes:
- Structure image
- Preferred name
- SMILES
- InChIKey
- Dataset origin
""")

st.divider()

# -------------------------------------------------------------------------------------
# Similarity
# -------------------------------------------------------------------------------------

st.header("🧪 Similarity analysis")

st.markdown("""
Similarity is the Tanimoto similarity of the fingerprints used for the chemical space maps
(Morgan, radius 2, 1024 bits), averaged over the k nearest neighbors. It is precomputed for the
datasets in COMPASS and calculated in the app for your own substances (full version). The demo
version looks up the similarity of your substances found in the reference space: the reference
chemical itself counts as their nearest neighbor (similarity 1), followed by its precomputed
nearest neighbors among the other reference chemicals.
""")

with st.expander("Nearest-Neighbor Similarity"):
    st.markdown("""
Similarity is shown whenever target chemicals are selected. For your own substances in the full
version, tick **Calculate similarity for your substances**; this can take several minutes for large
reference datasets. In the demo version, only the perspective **How similar is the target to the
reference?** is available for your own substances.

The **similarity perspective** sets which set is compared with which:

- **How similar is the reference to the target?** Each reference chemical is compared with its
  nearest neighbors among the target chemicals, e.g. to see which part of a chemical space is
  covered by the (training) data in the target set.
- **How similar is the target to the reference?** Each target chemical is compared with its
  nearest neighbors among the reference chemicals, e.g. to see whether your substances lie within
  the domain of the reference space.

""")

with st.expander("Similarity parameters"):
    st.markdown("""
### Number of nearest neighbors (k)

Examples:

- **k = 1** → closest neighbor only
- **k = 5** → average of five neighbors
- **k = 10** → broader neighborhood

### Similarity threshold

- **Default:** mean − 0.5 × standard deviation of the similarity of the domain set's chemicals to
  their nearest neighbors within that set
- **Custom:** any value between 0 and 1

Thresholds can be used to classify compounds as being inside or outside a desired similarity domain.
""")

with st.expander("Additional Similarity Visualizations"):
    st.markdown("""
When similarity calculations are enabled, COMPASS generates:

- Similarity distribution histograms of both sets, with the threshold
- A pie chart with the number and fraction of chemicals of the set of interest that are shared with
  the domain set (same InChIKey), or fall above or below its threshold
- Similarity coloring on the chemical space map: select **Similarity** as color; tick
  **Use threshold for coloring** to color by above/below the threshold instead of the
  continuous value
""")

st.divider()

# -------------------------------------------------------------------------------------
# Treemap
# -------------------------------------------------------------------------------------

st.header("🌳 ClassyFire Treemap")

st.markdown("""
COMPASS visualizes the taxonomic composition of datasets using a hierarchical treemap.
""")

st.markdown("""
Required columns:

- Superclass
- Class
- Subclass
""")

st.markdown("""
Treemaps help users:

- Assess chemical diversity
- Compare datasets
- Identify dominant chemical classes
""")

st.divider()

# -------------------------------------------------------------------------------------
# User Dataset Upload
# -------------------------------------------------------------------------------------

st.header("📂 Upload Your Own Dataset")

with st.expander("Required File Format", expanded=True):
    st.markdown("""
Input files must be CSV files containing at least:

- `SMILES`
- `PREFERRED_NAME`
""")

    st.code(
        """PREFERRED_NAME,SMILES
Caffeine,CN1C(=O)N(C)c2ncn(C)c2C1=O
Aspirin,CC(=O)OC1=CC=CC=C1C(=O)O""",
        language="text"
    )

    st.markdown("""
**One row per chemical.** Every row is mapped as a separate chemical. If the same substance is
repeated, e.g. once per experiment, the copies count as each other's nearest neighbours and the
similarity within your dataset is overestimated. Report repeated measurements in additional
columns instead:
""")

    st.code(
        """PREFERRED_NAME,SMILES,experimental data 1,experimental data 2
Caffeine,CN1C(=O)N(C)c2ncn(C)c2C1=O,0.5,12""",
        language="text"
    )

    st.markdown("""
Distinct structures that share an InChIKey, such as stereoisomers or tautomers, are correctly kept
as separate chemicals.
""")

with st.expander("Optional data", expanded=True):
    st.markdown("""
Additional data columns may be provided, including:

- `CASRN`
- `INCHIKEY`
- ClassyFire classes: `Kingdom`, `Superclass`, `Class`, `Subclass`
- Any other columns with categorical or continuous data

Additional columns can later be used for coloring.

**ClassyFire classes** provided in your file are always kept as they are. Substances without any ClassyFire class are
complemented where possible:

- Demo version: with the classes of the selected reference space (only for substances contained in it).
- Full version: from the ClassyFire database ([Zenodo, v4](https://doi.org/10.5281/zenodo.20514155)), matched on the
  first 14 characters of the InChIKey.
""")

st.divider()


# -------------------------------------------------------------------------------------
# Privacy
# -------------------------------------------------------------------------------------

st.header("🖥️ Full version")

st.markdown("""
When running the full version locally:

- You can map your own list of chemicals (actually transform, not only look up in a reference space)
- Uploaded files remain on your machine
- Calculated TSNE coordinates and ClassyFire classifications are stored in `data/_USER/` and can be re-used for other purposes.
""")

st.divider()
