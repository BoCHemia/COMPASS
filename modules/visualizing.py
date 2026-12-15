import plotly.express as px
import plotly.graph_objects as go
import json
import os
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.sparse import csr_matrix
from scipy.spatial.distance import cdist
from scipy.stats import rankdata
from sklearn.neighbors import NearestNeighbors

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def get_color_map(palette, df, column_for_color_map):
    """
    Convert diverse inputs into a discrete color map with distinct colors for each category.

    :param palette: continuous plotly palette, a list of colors, or a mapping dictionary
    :param df: dataframe
    :param column_for_color_map: column to be color mapped
    :return: dictionary where categories are the keys, and colors are the values
    """
    # categories = df[column_for_color_map].unique()
    if column_for_color_map=="Superclass": # fixed order and categories for ClassyFire Superclass
        categories = ['Lipids and lipid-like molecules',
                        'Organoheterocyclic compounds',
                        'Benzenoids',
                        'Hydrocarbons',
                        'Hydrocarbon derivatives',
                        'Organic acids and derivatives',
                        'Organic nitrogen compounds',
                        'Organic oxygen compounds',
                        'Organohalogen compounds',
                        'Organosulfur compounds',
                        'Organophosphorus compounds',
                        'Alkaloids and derivatives',
                        'Phenylpropanoids and polyketides',
                        'Lignans, neolignans and related compounds',
                        'Nucleosides, nucleotides, and analogues',
                        'Organometallic compounds',
                        'Mixed metal/non-metal compounds',
                        'Homogeneous metal compounds',
                        'Homogeneous non-metal compounds',
                        'Inorganic salts',
                        'Miscellaneous inorganic compounds',
                        'not assigned',
                        'Organic 1,3-dipolar compounds',
                        'Acetylides',
                        'Allenes',
                        'Carbides',
                        'Organic Polymers',
                        'Organic salts',
                        'Organic cations',
                        'Organic anions',]
    else:
        categories = df[column_for_color_map].value_counts().index.tolist() # sort by frequency

    if type(palette) == str:
        # colors = px.colors.sample_colorscale(palette, len(categories)) 
        colors = getattr(px.colors.qualitative, palette) # use qualitative palettes for discrete coloring
        
        if len(colors) < len(categories):
            print(f"Warning: The provided palette '{palette}' has only {len(colors)} colors, but {len(categories)} categories exist. Colors will be repeated.")
        
        # repeat colors if not enough colors in palette - alternative: throw all remaining in 'other' category?
        repeat_colors = (colors * (len(categories) // len(colors) + 1))[:len(categories)]
        color_map = dict(zip(categories, repeat_colors))

    elif type(palette) == list:
        assert len(palette) == len(categories), "The size of the provided palette does not match the number of categories"
        color_map = dict(zip(categories, palette))
    elif type(palette) == dict:
        assert all(c in palette.keys() for c in categories), (f"The provided palette is missing categories: \
                                                              palette: {palette}, categories: {categories}")
        color_map = palette
    else:
        raise ValueError("The provided palette could not be parsed:", palette)
    return color_map


def detect_color_type(series):
    """
    Color type of a column: 'binary' for True/False values, 'continuous' for numbers (also when
    they only take the values 0 and 1, e.g. counts) and 'discrete' otherwise (also for text
    columns with only two categories, e.g. two ClassyFire classes).
    """
    s = series.dropna()
    if s.empty:
        return 'discrete'

    # boolean; a True/False column with missing values is read as object dtype
    if pd.api.types.is_bool_dtype(s) or pd.api.types.infer_dtype(s, skipna=True) == 'boolean':
        return 'binary'

    if pd.api.types.is_numeric_dtype(s):
        return 'continuous'

    return 'discrete'


def plot_chemical_space(df, nametag = '', map_on=None,
                   hover_name = 'SMILES', hover_data = ['INCHIKEY'], # minimal input requirements
                   color='lightgrey',
                   column_for_color_map = None,
                   color_type=None,
                   palette=None,
                   size=3, opacity=0.7, symbol='circle', height=700, width=1200,
                   xy=('TSNE1', 'TSNE2'), color_label=None, hover_formats=None):
    """
    Map data into new or onto existing chemical space plot

    :param df: data to be mapped, laoded from data/input/output_[nametag].csv
    :param nametag: nametag of data set
    :param map_on: figure where new dataset should be mapped (optional)
    :param hover_name: title of data box displayed on interactive plot
    :param hover_data: data columns to be shown in display box
    :param color: default color for data points
    :param column_for_color_map: column to be color mapped
    :param color_type: 'binary', 'discrete' or 'continuous'
    :param palette: continuous plotly palette, a list of colors, or a mapping dictionary
    :param size: size of data points
    :param opacity: opacity of data points
    :param symbol: marker symbol
    :param height: height of plot
    :param width: width of the plot
    :param xy: names of the x and y coordinate columns, e.g. ('UMAP1', 'UMAP2') (default: t-SNE)
    :param color_label: title of the color legend / colorbar (default: name of column_for_color_map)
    :param hover_formats: dict {column: d3 format}, optional number formats of hover_data columns,
        e.g. {'Similarity': ':.4f'}
    :return: figure object
    """
    print(f"Mapping {nametag} data...")
    hover_data = list(hover_data) + ["Data origin"]
    df['Data origin'] = [nametag]*len(df) # add data origin to each point in dataframe

    if column_for_color_map is not None: # coloring by column
        labels = {column_for_color_map: color_label} if color_label else None
        assert column_for_color_map in df.columns, (f"Column {column_for_color_map} does not exist in dataframe. "
                                                    f"Available columns: {df.columns.tolist()}")
        if color_type== 'discrete': # discrete coloring
            print("Use {} column to color map".format(column_for_color_map))
            color_discrete_map = get_color_map(palette, df, column_for_color_map)
            input_fig = px.scatter(df, x=xy[0], y=xy[1],
                                   hover_name = hover_name, hover_data=hover_data,
                                   render_mode="webgl", height=height, width=width,
                                   color=column_for_color_map, color_discrete_map=color_discrete_map,
                                   labels=labels)
            input_fig.update_traces(marker=dict(size=size, opacity=opacity, symbol=symbol, line=dict(width=0)))

            # Add custom legend traces to control the opacity of the legend markers
            input_fig.update_traces(showlegend=False)
            for c in color_discrete_map:
                input_fig.add_trace(go.Scatter(x=[None], y=[None],
                    mode='markers', marker=dict(color=color_discrete_map[c], size=min(size*4, 10), opacity=1, symbol=symbol),
                    legendgroup=c, showlegend=True, name=c))

        elif color_type== 'continuous': # continuous coloring
            print("Use {} column to color map".format(column_for_color_map))

            assert type(palette) == str, "The provided continuous palette must be plotly palette name"
            color_continuous_scale = palette
            input_fig = px.scatter(df, x=xy[0], y=xy[1],
                                   hover_name=hover_name, hover_data=hover_data,
                                   render_mode="webgl", height=height, width=width,
                                   color=column_for_color_map, color_continuous_scale=color_continuous_scale,
                                   labels=labels)
            input_fig.update_traces(marker=dict(size=size, opacity=opacity, line=dict(width=0)))

        elif color_type== 'binary': # binary coloring
            print("Use {} column to color map as binary".format(column_for_color_map))
            color_binary_map = palette
            input_fig = px.scatter(df, x=xy[0], y=xy[1],
                                   hover_name = hover_name, hover_data=hover_data,
                                   render_mode="webgl", height=height, width=width, 
                                   color=column_for_color_map, color_discrete_map=color_binary_map,
                                   labels=labels)
            input_fig.update_traces(marker=dict(size=size, opacity=opacity, symbol=symbol, line=dict(width=0)))

        else:
            raise ValueError("color_type must be discrete or continuous")

    else: #single color
        print('Use single color')
        input_fig = px.scatter(df, x=xy[0], y=xy[1], hover_name=hover_name, hover_data=hover_data,
                        render_mode="webgl", height=height, width=width)
        input_fig.update_traces(marker=dict(color=color, size=size, opacity=opacity, line=dict(width=0)),
                                name=nametag, showlegend=False)
        
        input_fig.add_trace(go.Scatter(x=[None], y=[None], mode='markers', 
                                       marker=dict(color=color, size=12, opacity=1),
                                       legendgroup=nametag, showlegend=True, name=nametag))
    
    # build custom hovertemplate
    coordinate_label = os.path.commonprefix(list(xy))  # e.g. 'TSNE' for ('TSNE1', 'TSNE2')
    hovertemplate = ("<b>%{hovertext}</b><br>"
                     f"{coordinate_label}=(%{{x}}, %{{y}})<br>")
    for i, col in enumerate(hover_data):
        fmt = (hover_formats or {}).get(col, '')  # e.g. ':.4f'
        hovertemplate += f"{col}: %{{customdata[{i}]{fmt}}}<br>"
    hovertemplate += "<extra></extra>"
    input_fig.update_traces(hovertemplate=hovertemplate, hoverlabel=dict(align="left"))
    
    # merge data
    if map_on is not None:

        if palette is None:
            merged_fig = go.Figure(data=map_on.data + input_fig.data, layout=map_on.layout) 
        else:
            merged_fig = go.Figure(data=map_on.data + input_fig.data, layout=input_fig.layout) 

    else:
        merged_fig = input_fig

    # keep stable aspect ratio
    merged_fig.update_yaxes(scaleanchor="x", scaleratio=0.8)

    merged_fig.update_layout(
        margin=dict(l=40, r=40, t=40, b=40),
        font_color='black',
        xaxis=dict(title=xy[0],visible=False, showgrid=False, zeroline=False,
                    fixedrange=False),
        yaxis=dict(title=xy[1],visible=False, showgrid=False, zeroline=False,
                    fixedrange=False),
        # align legend look 
        legend_tracegroupgap=0, 
        legend_itemsizing='constant',
        title='',
        font=dict(
            family="Arial",
            size=12,
            color="black"),)

    return merged_fig

def plot_similarity_histograms(sim_ref, sim_target, threshold=None, nbins=100, opacity=0.7, darkmode=False,
                               names=('Reference', 'Target'),
                               title='Distribution of similarity with Target chemicals'):
    """
    Plot overlaid similarity histograms for reference and target datasets.
    
    :param sim_ref: pd.Series containing similarity values for the reference set
    :param sim_target: pd.Series containing similarity values for the target set
    :param threshold: float, similarity threshold shown as a vertical line (optional)
    :param nbins: int, number of histogram bins
    :param opacity: float, opacity for overlaid bars
    :param darkmode: bool, use white instead of black for the target set and the text
    :param names: tuple of str, legend names of the reference and the target set
    :param title: str, figure title
    :return: plotly.graph_objects.Figure
    """
    # handle darkmode
    black_or_white = 'white' if darkmode else 'black' # use black for light mode and white for darkmode

    # Add a dataset identifier
    df_ref_plot = sim_ref.to_frame(name='Similarity').copy()
    df_ref_plot['dataset'] = names[0]
    
    df_target_plot = sim_target.to_frame(name='Similarity').copy()
    df_target_plot['dataset'] = names[1]
    
    # Concatenate for plotting
    df_plot = pd.concat([df_ref_plot, df_target_plot], axis=0)
    

    custom_colors = {names[0]: "#adadad",
                     names[1]: black_or_white}
    
    # Create histogram
    fig = px.histogram(
        df_plot,
        x='Similarity',
        color='dataset',
        nbins=nbins,
        color_discrete_map=custom_colors,
        histnorm='probability density',  # normalize to density
        opacity=opacity,
        barmode='overlay',
        labels={'Similarity': 'mean similarity to k nearest neighbors', 'dataset': ''},
    )

    # Add vertical lines at means

    line_colors = {names[0]: "#AAA7A7",
                   names[1]: black_or_white}
    
    mean_ref = df_ref_plot['Similarity'].mean()
    mean_target = df_target_plot['Similarity'].mean()

    fig.add_vline(x=mean_ref, line=dict(color=line_colors[names[0]], width=2, dash='dash'),
                annotation_text=f"mean:\n{mean_ref:.2f}", annotation_position="top", annotation_y = 0.95, 
                annotation_font=dict(color=line_colors[names[0]], size=12))
    fig.add_vline(x=mean_target, line=dict(color=line_colors[names[1]], width=2, dash='dash'),
                annotation_text=f"mean:\n{mean_target:.2f}", annotation_position="top", annotation_y = 1.00, 
                annotation_font=dict(color=line_colors[names[1]], size=12))
    
    # Add vertical line for threshold if provided 
    if threshold is not None: 
        fig.add_vline(x=threshold, line=dict(color='red', width=2, dash='dot'), 
                    annotation_text=f"threshold:\n{threshold:.2f}", annotation_position="top", annotation_y = 1.05, 
                    annotation_font=dict(color='red', size=12))
        
        dens_ref, _ = np.histogram(sim_ref.dropna(), bins=nbins, density=True)
        dens_target, _ = np.histogram(sim_target.dropna(), bins=nbins, density=True)
        y_max = max(dens_ref.max(), dens_target.max())*1.2

        fig.update_yaxes(range=[0, y_max])
    
    fig.update_layout(
        title=dict(text=title, x=0.5, xanchor='center'),
        margin=dict(l=40, r=40, t=80, b=90),
        legend=dict(orientation='h', yanchor='top', y=-0.2, xanchor='center', x=0.5),  # below the figure
        font_color=black_or_white,
        # align legend look 
        legend_tracegroupgap=0, 
        legend_itemsizing='constant',
        font=dict(
            family="Arial",
            size=12,
            color=black_or_white),)
    
    return fig



def plot_similarity_threshold_pie(similarity, set_name, threshold=None, shared=None,
                                  colors={'Shared': '#0b2e59', 'Above': '#1f77b4', 'Below': "#E9AAAA"}):
    """
    Create a pie chart showing the number of chemicals above/below a similarity threshold and,
    optionally, the number of chemicals that are also contained in the other set (shared).

    :param similarity: pd.Series with similarity values of the chemical set (missing values are ignored)
    :param threshold: float, similarity threshold
    :param set_name: str, name of the chemical set, e.g. 'PlastChem chemicals'
    :param shared: pd.Series of bool, indexed like `similarity`, True if the chemical is also contained
        in the other set, i.e. same InChIKey (optional); shared chemicals are counted separately, not as
        above/below
    :param colors: dict, mapping {'Shared': color1, 'Above': color2, 'Below': color3}
    :return: plotly.graph_objects.Figure
    """
    if threshold is None:
        raise ValueError("Threshold must be provided for pie chart.")

    if shared is None:
        shared = pd.Series(False, index=similarity.index)
    shared = shared.loc[similarity.index]
    counts = {'Above': ((similarity >= threshold) & ~shared).sum(),
              'Below': ((similarity < threshold) & ~shared).sum()}
    if shared.any():
        counts = {'Shared': shared.sum(), **counts}

    df_pie = pd.DataFrame({'Category': list(counts), 'Count': list(counts.values())})
    # one decimal for all percentages; very small (large) fractions as <0.1% (>99.9%)
    percent = 100 * df_pie['Count'] / df_pie['Count'].sum()
    df_pie['Percent'] = ['<0.1%' if 0 < p < 0.1 else '>99.9%' if 99.9 < p < 100 else f'{p:.1f}%'
                         for p in percent]

    fig = px.pie(
        df_pie,
        names='Category',
        values='Count',
        color='Category',
        color_discrete_map=colors,
        hole=0.3  # optional, makes it a donut chart
    )

    fig.update_traces(
        text=df_pie['Percent'],
        textposition='outside',
        texttemplate='%{value:,} (%{text})',  # number and fraction of chemicals; labels are in the legend
        textfont_size=12,
        pull=[0.05 if c == 'Below' else 0 for c in df_pie['Category']],  # slightly "pop" the Below slice
        sort=False,  # fixed order Shared / Above / Below instead of sorting by size
        direction='clockwise'  # slices follow each other clockwise from 12 o'clock
    )

    title = f'{set_name[:1].upper()}{set_name[1:]} above and below threshold'  # capitalized first letter
    fig.update_layout(
        title=dict(text=title, x=0.5, xanchor='center'),
        margin=dict(l=40, r=40, t=70, b=40),  # room between the title and the slice numbers
        showlegend=True,
        font=dict(family="Arial", size=12, color="black")
    )

    return fig

def plot_treemap(df, palette='Alphabet'):
    """
    Map ClassyFire classes as treemap

    :param df: dataframe with ClassyFire annotations
    :param palette: color palette for treemap
    :return: figure object
    """

    df_treemap = df[["Superclass", "Class", "Subclass"]].dropna(thresh=3).fillna("not assigned")
    color_discrete_map = get_color_map(palette, df_treemap, "Superclass")

    figure = px.treemap(df_treemap, path=["Superclass", "Class", "Subclass"], color='Superclass', 
                            color_discrete_map=color_discrete_map)
    
    hovertemplate = (
                        "<b>%{label}</b><br>" 
                        "Parent: %{parent}<br>" 
                        "ID: %{id}<br>"
                        "Count: %{value}<br>"
                        "<extra></extra>"
                    )
        
    figure.update_traces(hovertemplate=hovertemplate)
    figure.update_layout(margin=dict(t=0, l=0, r=0, b=0))

    return figure

def save_figure(fig, file_name, format='.png', height=700, width=1200, scale=3):
    # todo: currently, the resolution of the exported figures is very low
    fig.update_layout(paper_bgcolor='white', plot_bgcolor='white')  # white background for exported figures (changes fig in place)
    os.makedirs(os.path.join(PROJECT_ROOT, 'output'), exist_ok=True)
    output_path_static = os.path.join(PROJECT_ROOT, 'output', file_name + format)
    output_path_html = os.path.join(PROJECT_ROOT, 'output', file_name + '.html')
    fig.write_image(output_path_static, height=height, width=width, scale=scale)
    fig.write_html(output_path_html)
    print('Static figure saved to {}'.format(output_path_static))
    print('Interactive figure saved to {}'.format(output_path_html))


# ---------------------------------------------------------------------------------------------------
# Map quality metrics: how well does a 2D map (t-SNE, UMAP, ...) preserve fingerprint similarity?
# Fingerprint similarity = Tanimoto (exact); map distance = Euclidean.
# ---------------------------------------------------------------------------------------------------

INORGANIC_SUPERCLASSES = ("Mixed metal/non-metal compounds", "Homogeneous metal compounds",
                          "Homogeneous non-metal compounds")

METRIC_DESCRIPTIONS = {
    "Compounds":
        "Number of compounds in the data set (one per unique fingerprint).",
    "Unplaced compounds":
        "Number of compounds the method could not place on the map (e.g. UMAP compounds cut off "
        "from its neighbour graph). They are left out of this map's other metrics, and count as "
        "'not found' where they are among another compound's most similar compounds. "
        "Lower is better.",
    "Closest analogue lost (%)":
        "Local. Of the compounds that have a close analogue (Tanimoto >= 0.6), the % whose most "
        "similar compound is NOT among their 15 nearest neighbours on the map. "
        "0% = every closest analogue sits right next to its compound. Lower is better.",
    "Neighbourhood kept @100":
        "Medium range. Average share of a compound's 100 most similar compounds that are also among "
        "its 100 nearest neighbours on the map. 0-1, higher is better.",
    "Neighbouring clusters kept @5":
        "Between clusters. Compounds are grouped into clusters by Tanimoto k-means on the "
        "fingerprints (k = sqrt(n), seed 42; clusters < 30 compounds excluded). Average share of a "
        "cluster's 5 most similar clusters that are also its 5 nearest clusters on the map. "
        "0-1, higher is better.",
    "Cluster order R2 (all clusters)":
        "Global. Clusters as above. For each cluster, all other clusters are ranked by chemical "
        "similarity and compared with their distance on the map (Spearman rho^2, negative if the "
        "order is reversed); mean over clusters. 1 = more different clusters are always placed "
        "further away, 0 = no relation. Higher is better.",
    "Cluster order R2 (organic clusters)":
        "As above, but without inorganic/metal clusters (dominant ClassyFire superclass "
        "inorganic), which Morgan fingerprints describe poorly and which are therefore "
        "dissimilar to everything.",
}


def tanimoto_similarity(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Tanimoto similarity between all rows of two binary fingerprint arrays.

    Parameters
    ----------
    A, B : np.ndarray, shape (n_a, n_bits) and (n_b, n_bits)
        Binary fingerprints (bool or 0/1 float).

    Returns
    -------
    np.ndarray, shape (n_a, n_b)
        Tanimoto similarity (0-1, dimensionless); 0 where both fingerprints are empty.
    """
    A, B = A.astype(np.float32, copy=False), B.astype(np.float32, copy=False)
    inter = A @ B.T
    union = A.sum(1)[:, None] + B.sum(1)[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def tanimoto_neighbours(X: np.ndarray, k: int = 100,
                        chunk_size: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Exact k most similar compounds (Tanimoto) of every compound, excluding itself.

    Compounds are compared block-wise (``chunk_size`` compounds against all n); the block size
    only affects memory and speed, not the result.

    Parameters
    ----------
    X : np.ndarray, shape (n, n_bits)
        Binary fingerprints, ideally unique (duplicates are each other's neighbours at 1.0).
    k : int
        Number of neighbours.
    chunk_size : int, optional
        Compounds per block; peak memory ~ 30 * chunk_size * n bytes. Default: 2000, reduced to
        1e8 // n for data sets above 50,000 compounds, so peak memory stays below ~3 GB.

    Returns
    -------
    idx : np.ndarray of int, shape (n, k)
        Neighbour indices, most similar first.
    sim : np.ndarray of float32, shape (n, k)
        Their Tanimoto similarity (0-1).
    """
    Xf = X.astype(np.float32)
    n = len(Xf)
    if chunk_size is None:  # 2000 compounds per block; fewer for large data sets (memory cap ~3 GB)
        chunk_size = max(1, min(2000, int(1e8 // n)))
    idx, sim = np.empty((n, k), np.int64), np.empty((n, k), np.float32)
    for s in range(0, n, chunk_size):
        e = min(s + chunk_size, n)
        block = tanimoto_similarity(Xf[s:e], Xf)
        block[np.arange(e - s), np.arange(s, e)] = -1.0  # exclude self
        part = np.argpartition(-block, k, axis=1)[:, :k]
        part_sim = np.take_along_axis(block, part, axis=1)
        order = np.argsort(-part_sim, axis=1)
        idx[s:e] = np.take_along_axis(part, order, axis=1)
        sim[s:e] = np.take_along_axis(part_sim, order, axis=1)
    return idx, sim


def tanimoto_kmeans(X: np.ndarray, n_clusters: int, seed: int = 42, max_iter: int = 200,
                    tol: float = 1e-4, chunk_size: int = 20000) -> np.ndarray:
    """K-means on fingerprints with Tanimoto similarity to the mean fingerprint of a cluster.

    Each compound is assigned to the centroid c with the highest continuous Tanimoto similarity
    x.c / (|x|^2 + |c|^2 - x.c); centroids are the mean fingerprints of their members. Random
    initial centroids (compounds drawn with ``seed``); stops when < ``tol`` of labels change.

    Parameters
    ----------
    X : np.ndarray, shape (n, n_bits)
        Binary fingerprints.
    n_clusters : int
        Number of clusters.
    seed : int
        Seed for the initial centroids (and for refilling empty clusters).
    max_iter : int
        Maximum number of iterations.
    tol : float
        Stop when the fraction of compounds changing cluster is below this value.
    chunk_size : int
        Rows per block for the similarity computation.

    Returns
    -------
    np.ndarray of int, shape (n,)
        Cluster label of each compound.
    """
    rng = np.random.default_rng(seed)
    Xf = X.astype(np.float32)
    n = len(Xf)
    bits = Xf.sum(1)
    centres = Xf[rng.choice(n, n_clusters, replace=False)].copy()
    labels = np.full(n, -1)
    for _ in range(max_iter):
        c2 = (centres ** 2).sum(1)
        new = np.empty(n, np.int64)
        for s in range(0, n, chunk_size):
            dot = Xf[s:s + chunk_size] @ centres.T
            new[s:s + chunk_size] = np.argmax(dot / (bits[s:s + chunk_size, None] + c2 - dot), axis=1)
        changed = np.mean(new != labels)
        labels = new
        if changed < tol:
            break
        counts = np.bincount(labels, minlength=n_clusters)
        sums = csr_matrix((np.ones(n, np.float32), (labels, np.arange(n))), shape=(n_clusters, n)) @ Xf
        empty = counts == 0
        centres[~empty] = sums[~empty] / counts[~empty, None]
        centres[empty] = Xf[rng.choice(n, empty.sum(), replace=False)]
    return labels


def cluster_distances(points: np.ndarray, onehot: np.ndarray, metric: str,
                      chunk_size: int = 2000) -> np.ndarray:
    """Mean pairwise distance between and within clusters.

    Parameters
    ----------
    points : np.ndarray, shape (m, d)
        Fingerprints (metric='tanimoto') or map coordinates (metric='euclidean') of the sampled
        cluster members.
    onehot : np.ndarray, shape (m, n_clusters)
        Cluster membership of each sampled member (1/0).
    metric : {'tanimoto', 'euclidean'}
        'tanimoto': distance = 1 - Tanimoto similarity; 'euclidean': map distance.

    Returns
    -------
    np.ndarray, shape (n_clusters, n_clusters)
        D[a, b] = mean distance between members of a and b; diagonal = mean distance within a
        (self-pairs excluded). Units: 1 - Tanimoto (0-1) or map units.
    """
    dist = (lambda a, b: 1 - tanimoto_similarity(a, b)) if metric == "tanimoto" else cdist
    sums = np.zeros((onehot.shape[1], onehot.shape[1]))
    for s in range(0, len(points), chunk_size):
        sums += onehot[s:s + chunk_size].T @ (dist(points[s:s + chunk_size], points) @ onehot)
    m = onehot.sum(0)
    D = sums / np.outer(m, m)
    D[np.diag_indices_from(D)] *= m / (m - 1)
    return D


def _map_neighbours(coordinates: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """k nearest map neighbours (Euclidean) of every placed point, excluding itself.

    Points without coordinates (NaN) are skipped. Returns the indices of the placed points and
    their neighbours, both as row indices of ``coordinates``.
    """
    placed = np.flatnonzero(~np.isnan(coordinates).any(axis=1))
    _, nb = (NearestNeighbors(n_neighbors=k + 1).fit(coordinates[placed])
             .kneighbors(coordinates[placed]))
    return placed, placed[nb[:, 1:]]


def _is_among(a: np.ndarray, b: np.ndarray, chunk_size: int = 2000) -> np.ndarray:
    """Row-wise membership: out[i, j] = a[i, j] in b[i, :]."""
    out = np.zeros(a.shape, bool)
    for s in range(0, len(a), chunk_size):
        out[s:s + chunk_size] = (a[s:s + chunk_size, :, None] == b[s:s + chunk_size, None, :]).any(2)
    return out


def closest_analogue_lost(coordinates: np.ndarray, nn_idx: np.ndarray, nn_sim: np.ndarray,
                          n_map_neighbours: int = 15, min_similarity: float = 0.6) -> float:
    """Local metric: % of compounds whose closest analogue is not next to them on the map.

    Considers compounds with a close analogue (highest Tanimoto >= ``min_similarity``). A compound
    counts as 'lost' if none of its most similar compounds (all compounds tied at the highest
    similarity) is among its ``n_map_neighbours`` nearest map neighbours.

    Compounds without coordinates (NaN) are left out; where they are another compound's most
    similar compound, they count as not found on the map.

    Parameters
    ----------
    coordinates : np.ndarray, shape (n, 2)
        Map coordinates.
    nn_idx, nn_sim : np.ndarray, shape (n, k)
        Most similar compounds and their Tanimoto similarity (from ``tanimoto_neighbours``).
    n_map_neighbours : int
        Number of nearest map neighbours searched.
    min_similarity : float
        Tanimoto threshold for a close analogue.

    Returns
    -------
    float
        Lost compounds in % of compounds with a close analogue (0-100, lower is better).
    """
    placed, map_nb = _map_neighbours(coordinates, n_map_neighbours)
    nn_idx, nn_sim = nn_idx[placed], nn_sim[placed]
    has_analogue = nn_sim[:, 0] >= min_similarity
    closest = nn_sim >= nn_sim[:, :1] - 1e-6  # most similar compound(s), ties included
    on_map = _is_among(nn_idx, map_nb)
    lost = has_analogue & ~(closest & on_map).any(axis=1)
    return 100 * lost.sum() / has_analogue.sum()


def neighbourhood_kept(coordinates: np.ndarray, nn_idx: np.ndarray, k: int = 100) -> float:
    """Medium-range metric: mean share of the k most similar compounds among the k nearest on the map.

    Compounds without coordinates (NaN) are left out, and count as not found where they are among
    another compound's k most similar compounds.

    Parameters
    ----------
    coordinates : np.ndarray, shape (n, 2)
        Map coordinates.
    nn_idx : np.ndarray, shape (n, >= k)
        Most similar compounds, most similar first (from ``tanimoto_neighbours``).
    k : int
        Neighbourhood size.

    Returns
    -------
    float
        Mean overlap fraction (0-1, higher is better).
    """
    placed, map_nb = _map_neighbours(coordinates, k)
    return _is_among(nn_idx[placed, :k], map_nb).sum(1).mean() / k


def neighbouring_clusters_kept(D_fp: np.ndarray, D_map: np.ndarray, k: int = 5) -> float:
    """Between-cluster metric: mean share of a cluster's k most similar clusters among its k nearest on the map.

    Parameters
    ----------
    D_fp, D_map : np.ndarray, shape (n_clusters, n_clusters)
        Mean fingerprint distance (1 - Tanimoto) and mean map distance between clusters
        (from ``cluster_distances``).
    k : int
        Number of neighbouring clusters.

    Returns
    -------
    float
        Mean overlap fraction (0-1, higher is better).
    """
    self_inf = np.diag(np.full(len(D_fp), np.inf))
    a = np.argsort(D_fp + self_inf, axis=1)[:, :k]
    b = np.argsort(D_map + self_inf, axis=1)[:, :k]
    return (a[:, :, None] == b[:, None, :]).any(2).sum(1).mean() / k


def cluster_order_r2(D_fp: np.ndarray, D_map: np.ndarray, keep: np.ndarray | None = None) -> float:
    """Global metric: do more dissimilar clusters lie further away on the map?

    For each cluster a, the other clusters are ranked by fingerprint distance to a and by map
    distance to a; R2 = Spearman rho^2, with the sign of rho kept (negative = order reversed).
    Returns the mean over clusters.

    Parameters
    ----------
    D_fp, D_map : np.ndarray, shape (n_clusters, n_clusters)
        Mean fingerprint distance (1 - Tanimoto) and mean map distance between clusters.
    keep : np.ndarray of bool, shape (n_clusters,), optional
        Clusters to include (e.g. organic clusters only); default all.

    Returns
    -------
    float
        Mean signed rank R2 (-1 to 1, higher is better).
    """
    idx = np.arange(len(D_fp)) if keep is None else np.flatnonzero(keep)
    r2 = []
    for a in idx:
        others = idx[idx != a]
        rho = np.corrcoef(rankdata(D_fp[a, others]), rankdata(D_map[a, others]))[0, 1]
        r2.append(np.sign(rho) * rho ** 2)
    return float(np.mean(r2))


def load_metrics_reference(folder_name: str, file_name: str, seed: int = 42,
                           n_clusters: int | None = None, min_cluster_size: int = 30,
                           max_cluster_members: int = 100) -> dict:
    """High dimensional similarity based on fingerprints.

    The 100 most similar compounds of every unique fingerprint (exact Tanimoto) and one Tanimoto
    k-means clustering (k = sqrt(n) by default; clusters with >= ``min_cluster_size`` members, of
    which <= ``max_cluster_members`` are sampled; a cluster is organic if its most frequent
    ClassyFire superclass is not in INORGANIC_SUPERCLASSES). Saved to
    data/<folder_name>/metrics_reference_<file_name>.npz and reused while the settings and the
    fingerprints (FP_HEX of input_<file_name>.csv) are unchanged; otherwise recomputed.

    Parameters
    ----------
    folder_name, file_name : str
        Data set folder and name tag (fingerprints decoded from FP_HEX and superclasses from
        data/<folder_name>/input_<file_name>.csv).
    seed : int
        Seed of the k-means initialisation and of the member sampling.
    n_clusters : int, optional
        Number of k-means clusters; default round(sqrt(n)).
    min_cluster_size, max_cluster_members : int
        Minimum cluster size; maximum number of sampled members per cluster.

    Returns
    -------
    dict
        'hex' (n,): FP_HEX of the unique fingerprints; 'nn_idx', 'nn_sim' (n, 100): most similar
        compounds and their Tanimoto similarity (0-1); 'sample' (m,): sampled cluster members;
        'onehot' (m, n_groups): their cluster; 'organic' (n_groups,): organic clusters;
        'D_fp' (n_groups, n_groups): mean fingerprint distance between clusters (1 - Tanimoto).
    """
    from modules.preprocessing import fingerprints_from_hex

    folder = PROJECT_ROOT / "data" / folder_name
    path = folder / f"metrics_reference_{file_name}.npz"
    settings = {"n_neighbours": 100, "seed": seed, "n_clusters": n_clusters,
                "min_cluster_size": min_cluster_size, "max_cluster_members": max_cluster_members}
    # unique fingerprints in the order of the input file (as in the saved 'hex')
    unique_hex = (pd.read_csv(folder / f"input_{file_name}.csv", usecols=["FP_HEX"])["FP_HEX"]
                  .dropna().drop_duplicates())
    if path.exists():
        with np.load(path) as saved:
            saved_settings = json.loads(str(saved["settings"]))
            # earlier versions also stored the size and date of the fingerprint file; the
            # fingerprints themselves are compared below instead
            saved_settings = {key: saved_settings.get(key) for key in settings}
            if saved_settings == settings and np.array_equal(saved["hex"], unique_hex.to_numpy(dtype=str)):
                print(f"[{folder_name}] metrics reference loaded from {path}", flush=True)
                ref = {key: saved[key] for key in saved.files if key != "settings"}
                ref["onehot"] = (ref.pop("sample_cluster")[:, None]
                                 == np.arange(len(ref["organic"]))[None, :]).astype(np.float32)
                return ref
        print(f"[{folder_name}] {path.name} is outdated (settings or fingerprints changed): "
              f"recomputing", flush=True)

    fps = fingerprints_from_hex(unique_hex)
    X = fps.drop(columns=["FP_HEX"]).to_numpy(dtype=bool)
    print(f"[{folder_name}] {len(X)} unique fingerprints: Tanimoto neighbours ...", flush=True)
    nn_idx, nn_sim = tanimoto_neighbours(X, k=100)
    k = n_clusters or int(round(np.sqrt(len(X))))
    print(f"[{folder_name}] Tanimoto k-means k={k}, seed {seed} ...", flush=True)
    cl = tanimoto_kmeans(X, k, seed)
    counts = np.bincount(cl, minlength=k)
    groups = np.flatnonzero(counts >= min_cluster_size)
    rng = np.random.default_rng(seed)
    sample = np.concatenate([rng.choice(np.flatnonzero(cl == g),
                                        min(max_cluster_members, counts[g]), replace=False)
                             for g in groups])
    sample_cluster = np.searchsorted(groups, cl[sample])  # position of each member's cluster
    onehot = (sample_cluster[:, None] == np.arange(len(groups))[None, :]).astype(np.float32)
    superclass = (pd.read_csv(folder / f"input_{file_name}.csv", usecols=["FP_HEX", "Superclass"])
                  .drop_duplicates(subset="FP_HEX").set_index("FP_HEX")["Superclass"]
                  .reindex(fps["FP_HEX"]).to_numpy(dtype=object))
    organic = np.array([~pd.Series(superclass[cl == g]).mode().isin(INORGANIC_SUPERCLASSES).any()
                        for g in groups])
    ref = {"hex": fps["FP_HEX"].to_numpy(dtype=str), "nn_idx": nn_idx.astype(np.int32),
           "nn_sim": nn_sim, "sample": sample, "organic": organic,
           "D_fp": cluster_distances(X[sample], onehot, "tanimoto")}
    np.savez(path, settings=json.dumps(settings), sample_cluster=sample_cluster, **ref)
    print(f"[{folder_name}] metrics reference saved to {path}", flush=True)
    return {**ref, "onehot": onehot}


def evaluate_chemical_space_metrics(maps: list[dict], seed: int = 42,
                                    n_clusters: int | None = None, min_cluster_size: int = 30,
                                    max_cluster_members: int = 100) -> pd.DataFrame:
    """Compute the map quality metrics for several maps; one table row per map.

    Maps can be different methods on the same data set or the same method on different data sets
    (or any mix). High dimensional similarity based on fingerprints (Tanimoto neighbours, clusters) depends only on the data set
    and is loaded or computed once per data set with ``load_metrics_reference`` (saved in
    data/<folder>/). Each map is evaluated on the compounds it placed; compounds without map
    coordinates are counted in 'Unplaced compounds'. Metric definitions: METRIC_DESCRIPTIONS.

    Parameters
    ----------
    maps : list of dict
        One dict per map (= table row) with keys
        - 'label': method name, e.g. 'UMAP',
        - 'folder', 'file': data set folder and name tag, e.g. 'ZeroPM', 'zeropm_v0.9.0',
        - 'coordinates': DataFrame with 'FP_HEX' and the map coordinates
          (e.g. load_coordinates('ZeroPM', 'zeropm_v0.9.0', base_dir=..., method='UMAP')),
        - 'xy': names of the coordinate columns, e.g. ('UMAP1', 'UMAP2').
    seed, n_clusters, min_cluster_size, max_cluster_members
        Clustering settings, see ``load_metrics_reference``.

    Returns
    -------
    pd.DataFrame
        Index (data set folder, method label); one column per metric (keys of METRIC_DESCRIPTIONS).
    """
    references, rows = {}, []
    for m in maps:
        key = (m["folder"], m["file"])
        if key not in references:
            references[key] = load_metrics_reference(*key, seed=seed, n_clusters=n_clusters,
                                                     min_cluster_size=min_cluster_size,
                                                     max_cluster_members=max_cluster_members)
        ref = references[key]
        xy = list(m["xy"])
        coords = (m["coordinates"].dropna(subset=xy).drop_duplicates(subset="FP_HEX")
                  .set_index("FP_HEX")[xy].reindex(ref["hex"]).to_numpy())
        n_unplaced = int(np.isnan(coords).any(axis=1).sum())
        print(f"[{m['folder']}] evaluating {m['label']} ({n_unplaced} unplaced compounds) ...",
              flush=True)
        members = coords[ref["sample"]]
        members_placed = ~np.isnan(members).any(axis=1)
        D_map = cluster_distances(members[members_placed], ref["onehot"][members_placed],
                                  "euclidean")
        rows.append({
            "Data set": m["folder"], "Method": m["label"],
            "Compounds": len(coords),
            "Unplaced compounds": n_unplaced,
            "Closest analogue lost (%)": round(closest_analogue_lost(coords, ref["nn_idx"],
                                                                     ref["nn_sim"]), 1),
            "Neighbourhood kept @100": round(neighbourhood_kept(coords, ref["nn_idx"]), 3),
            "Neighbouring clusters kept @5": round(neighbouring_clusters_kept(ref["D_fp"], D_map), 3),
            "Cluster order R2 (all clusters)": round(cluster_order_r2(ref["D_fp"], D_map), 3),
            "Cluster order R2 (organic clusters)": round(
                cluster_order_r2(ref["D_fp"], D_map, ref["organic"]), 3)})
    return pd.DataFrame(rows).set_index(["Data set", "Method"])


# deprecated
def chemical_space_plot_grey(df,
                             hover_name = 'PREFERRED_NAME', hover_data = ['CASRN', 'Superclass', 'Class', 'Subclass'],
                             size=3, opacity=0.3, symbol='circle'):
    # palette, top15, hue_order = get_color_class_mapping(folder_name, file_name) not used here
    fig_grey = px.scatter(df, x="TSNE1", y="TSNE2",
                          hover_name = hover_name, hover_data=hover_data,
                          render_mode="webgl", height=700, width=1200)

    fig_grey.update_traces(
        marker=dict(color='lightgrey',size=size, opacity=opacity, symbol=symbol, line=dict(width=0)),
        name='reference space')

    fig_grey.update_layout(
        # paper_bgcolor='white',
        # plot_bgcolor='white',
        font_color='black',
        xaxis=dict(title="TSNE1",visible=False, showgrid=False, zeroline=False, 
                    fixedrange=False),
        yaxis=dict(title="TSNE2",visible=False, showgrid=False, zeroline=False, 
                    fixedrange=False))

    return fig_grey


def map_input_data(fig, df, nametag = '',
                   hover_name = 'SMILES', hover_data = ['INCHIKEY'], # minimal input requirements
                   color='lightgrey',
                   column_for_color_map = None,
                   color_type='discrete',
                   palette='Alphabet',
                   size=3, opacity=0.7, symbol='circle', height=700, width=1200):
    """
    Map new data to existing chemical space plot

    :param fig: figure where new dataset should be mapped
    :param df: data to be mapped, laoded from data/input/output_[nametag].csv
    :param nametag: nametag of data set
    :param hover_name: title of data box displayed on interactive plot
    :param hover_data: data columns to be shown in display box
    :param color: default color for data points
    :param column_for_color_map: column to be color mapped
    :param color_type: 'discrete' or 'continuous'
    :param palette: continuous plotly palette, a list of colors, or a mapping dictionary
    :param size: size of data points
    :param opacity: opacity of data points
    :param height: height of plot
    :param width: width of the plot
    :return: figure object
    """
    print(f"Adding {nametag} data...")

    if column_for_color_map is not None: # coloring by column
        assert column_for_color_map in df.columns, f"Column {column_for_color_map} does not exist in dataframe"

        if color_type== 'discrete': # discrete coloring
            print("Use {} column to color map".format(column_for_color_map))
            color_discrete_map = get_color_map(palette, df, column_for_color_map)
            input_fig = px.scatter(df, x="TSNE1", y="TSNE2",
                                   hover_name = hover_name, hover_data=hover_data,
                                   render_mode="webgl", height=height, width=width,
                                   color=column_for_color_map, color_discrete_map=color_discrete_map)
            input_fig.update_traces(marker=dict(size=size, opacity=opacity, symbol=symbol, line=dict(width=0)))

            # Add custom legend traces to control the opacity of the legend markers
            input_fig.update_traces(showlegend=False)
            for c in color_discrete_map:
                input_fig.add_trace(go.Scatter(x=[None], y=[None],
                    mode='markers', marker=dict(color=color_discrete_map[c], size=12, opacity=1),
                    legendgroup=c, showlegend=True, name=c))

        elif color_type== 'continuous': # continuous coloring
            print("Use {} column to color map".format(column_for_color_map))
            assert type(palette) == str, "The provided continuous palette must be plotly palette name"
            color_continuous_scale = palette
            input_fig = px.scatter(df, x="TSNE1", y="TSNE2",
                                   hover_name=hover_name, hover_data=hover_data,
                                   render_mode="webgl", height=height, width=width,
                                   color=column_for_color_map, color_continuous_scale=color_continuous_scale)
            input_fig.update_traces(marker=dict(size=size, opacity=opacity, line=dict(width=0)))
        else:
            raise ValueError("color_type must be discrete or continuous")

    else: #single color
        print('Use single color')
        input_fig = px.scatter(df, x="TSNE1", y="TSNE2", hover_name=hover_name, hover_data=hover_data,
                        render_mode="webgl", height=height, width=width)
        input_fig.update_traces(marker=dict(color=color, size=size, opacity=opacity, line=dict(width=0)),
            name=nametag)
        
        input_fig.update_traces(showlegend=False)
        input_fig.add_trace(go.Scatter(x=[None], y=[None], mode='markers', 
                                       marker=dict(color=color, size=12, opacity=1),
                                       legendgroup=nametag, showlegend=True, name=nametag))

    # merge data
    merged_fig = go.Figure(data=fig.data + input_fig.data)

    merged_fig.update_layout(
        # paper_bgcolor='white',
        # plot_bgcolor='white',
        font_color='black',
        xaxis=dict(title="TSNE1",visible=False, showgrid=False, zeroline=False,
                    fixedrange=False),
        yaxis=dict(title="TSNE2",visible=False, showgrid=False, zeroline=False,
                    fixedrange=False))

    return merged_fig

