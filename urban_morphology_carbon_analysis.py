#!/usr/bin/env python3
"""
================================================================================
Urban Morphology Predicts Carbon Intensity Across 11,000 Global Cities
================================================================================
Results Analysis Script — Nature Sustainability

Authors : [Author list]
Data    : GHS Urban Centre Database R2024A (JRC, 2024)
License : MIT
DOI     : [To be assigned on Zenodo deposit]

Description
-----------
This script reproduces all results, figures, and tables reported in the
manuscript. It is designed to run end-to-end in Google Colab with the
GHS-UCDB GeoPackage file stored in Google Drive.

Outputs
-------
  figures/     — PNG (300 dpi) and PDF versions of all figures
  tables/      — CSV exports of all summary and regression tables
  data/        — Derived analytical datasets for replication

Requirements
------------
  pip install geopandas scikit-learn statsmodels matplotlib seaborn scipy

Citation
--------
  Mari Rivero, I. et al. (2024). GHS-UCDB R2024A.
  https://doi.org/10.2905/1a338be6-7eaf-480c-9664-3a8ade88cbcd
================================================================================
"""

# ═══════════════════════════════════════════════════════════════════════════════
# 0. SETUP & CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════

import os, sys, warnings, textwrap
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import seaborn as sns
from scipy import stats
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score
import statsmodels.api as sm
from statsmodels.regression.quantile_regression import QuantReg

warnings.filterwarnings('ignore')
print(f"Python {sys.version.split()[0]} | NumPy {np.__version__} | "
      f"Pandas {pd.__version__} | Matplotlib {matplotlib.__version__}")

# --- Google Drive mount (Colab only) ----------------------------------------
try:
    from google.colab import drive
    drive.mount('/content/drive')
    IN_COLAB = True
    print("Google Drive mounted.")
except ImportError:
    IN_COLAB = False
    print("Not running in Colab — using local paths.")

# --- Paths -------------------------------------------------------------------
DATA_PATH = '/content/drive/MyDrive/GHS_UCDB_GLOBE_R2024A.gpkg'
OUT_DIR   = '/content/drive/MyDrive/urban_morphology_results'
FIG_DIR   = os.path.join(OUT_DIR, 'figures')
TAB_DIR   = os.path.join(OUT_DIR, 'tables')
DAT_DIR   = os.path.join(OUT_DIR, 'data')

for d in [FIG_DIR, TAB_DIR, DAT_DIR]:
    os.makedirs(d, exist_ok=True)

# --- Global constants --------------------------------------------------------
ID_COL = 'ID_UC_G0'
INCOME_ORDER = ['Low', 'Lower Middle', 'Upper Middle', 'High']

INCOME_MAP = {
    'Low': 'Low', 'Low Income': 'Low', 'Low income': 'Low',
    'Lower Middle': 'Lower Middle', 'Lower Middle Income': 'Lower Middle',
    'Lower middle income': 'Lower Middle', 'Lower-middle income': 'Lower Middle',
    'Upper Middle': 'Upper Middle', 'Upper Middle Income': 'Upper Middle',
    'Upper middle income': 'Upper Middle', 'Upper-middle income': 'Upper Middle',
    'High': 'High', 'High Income': 'High', 'High income': 'High',
}

LAYER_NAMES = {
    'gc':   'GHS_UCDB_THEME_GENERAL_CHARACTERISTICS_GLOBE_R2024A',
    'sc':   'GHS_UCDB_THEME_SOCIOECONOMIC_GLOBE_R2024A',
    'em':   'GHS_UCDB_THEME_EMISSIONS_GLOBE_R2024A',
    'cl':   'GHS_UCDB_THEME_CLIMATE_GLOBE_R2024A',
    'ghsl': 'GHS_UCDB_THEME_GHSL_GLOBE_R2024A',
    'geo':  'GHS_UCDB_THEME_GEOGRAPHY_GLOBE_R2024A',
    'sdg':  'GHS_UCDB_THEME_SDG_GLOBE_R2024A',
    'infr': 'GHS_UCDB_THEME_INFRASTRUCTURES_GLOBE_R2024A',
    'cent': 'UC_centroids',
}

HEADER_COLS = [
    'GC_UCN_MAI_2025', 'GC_CNT_GAD_2025', 'GC_UCA_KM2_2025',
    'GC_POP_TOT_2025', 'GC_DEV_WIG_2025', 'GC_DEV_USR_2025',
]

SECTOR_KEYS  = {'ENE': 'Energy', 'IND': 'Industry', 'TRA': 'Transport',
                'RES': 'Residential', 'AGR': 'Agriculture', 'WAS': 'Waste'}
SHARE_CODES  = {'SEN': 'Energy', 'SIN': 'Industry', 'STR': 'Transport',
                'SRE': 'Residential', 'SAG': 'Agriculture', 'SWA': 'Waste'}
BTYPE_CODES  = ['P11', 'P12', 'P13', 'P21', 'P22', 'P23']
BTYPE_LABELS = ['Enclosed low-rise', 'Enclosed mid-rise', 'Enclosed high-rise',
                'Lightweight low-rise', 'Lightweight mid-rise', 'Lightweight high-rise']

# --- Colour palettes (Nature Sustainability–compatible) ----------------------
INCOME_COLORS = {
    'Low': '#D62728', 'Lower Middle': '#FF7F0E',
    'Upper Middle': '#2CA02C', 'High': '#1F77B4',
}
SECTOR_COLORS = {
    'Energy': '#E24A33', 'Industry': '#348ABD', 'Transport': '#988ED5',
    'Residential': '#FBC15E', 'Agriculture': '#8EBA42', 'Waste': '#FFB5B8',
}
ARCHETYPE_PAL = [
    '#1B3A5C', '#2E75B6', '#5BA3D9', '#E07B39',
    '#D4A843', '#7CAA2D', '#8C564B', '#999999',
]
QUAD_COLORS = {
    'Q1: Priority transition': '#D62728', 'Q2: Constrained': '#FF7F0E',
    'Q3: Ready': '#2CA02C', 'Q4: Low urgency': '#1F77B4',
}

# --- Nature Sustainability figure style -------------------------------------
MM = 1 / 25.4                          # mm → inches
FIG_1COL = 88 * MM                     # single column  ≈ 3.46 in
FIG_2COL = 180 * MM                    # double column  ≈ 7.09 in
FIG_MAXH = 230 * MM                    # max height     ≈ 9.06 in

plt.rcParams.update({
    'font.family':        'sans-serif',
    'font.sans-serif':    ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size':          7,
    'axes.titlesize':     8,
    'axes.labelsize':     7,
    'xtick.labelsize':    6,
    'ytick.labelsize':    6,
    'legend.fontsize':    6,
    'figure.dpi':         150,          # screen preview
    'savefig.dpi':        300,          # publication quality
    'savefig.bbox':       'tight',
    'savefig.pad_inches': 0.05,
    'axes.linewidth':     0.5,
    'xtick.major.width':  0.5,
    'ytick.major.width':  0.5,
    'xtick.major.size':   2.5,
    'ytick.major.size':   2.5,
    'lines.linewidth':    0.8,
    'axes.spines.top':    False,
    'axes.spines.right':  False,
})


# ═══════════════════════════════════════════════════════════════════════════════
# HELPER FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════════

def strip_bom(text):
    """Remove invisible Unicode BOM characters from strings."""
    return text.replace('\ufeff', '').strip() if isinstance(text, str) else text


def load_layer(path, layer_name, keep_geometry=False):
    """Load one GeoPackage layer with BOM cleaning."""
    print(f"  Loading {layer_name} …")
    gdf = gpd.read_file(path, layer=layer_name)
    gdf.columns = [strip_bom(c) for c in gdf.columns]
    for col in gdf.select_dtypes(include='object').columns:
        if col != 'geometry':
            gdf[col] = gdf[col].apply(strip_bom)
    if not keep_geometry and 'geometry' in gdf.columns:
        gdf = pd.DataFrame(gdf.drop(columns='geometry'))
    return gdf


def find_col(df, pattern, exclude=None):
    """Find the column matching *pattern*, preferring the latest year."""
    for c in sorted(df.columns, reverse=True):
        if pattern.upper() in c.upper():
            if exclude and any(e.upper() in c.upper() for e in exclude):
                continue
            return c
    return None


def to_num(df, pattern, exclude=None):
    """Locate a column by pattern and coerce to numeric; return column name."""
    c = find_col(df, pattern, exclude)
    if c:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    return c


def save_fig(fig, name, show=True):
    """Save as PNG + PDF, optionally display, then close."""
    fig.savefig(os.path.join(FIG_DIR, f'{name}.png'), dpi=300)
    fig.savefig(os.path.join(FIG_DIR, f'{name}.pdf'))
    if show:
        plt.show()
    plt.close(fig)
    print(f"    ✓ {name}.png / .pdf")


def save_table(df, name):
    """Save DataFrame as CSV."""
    path = os.path.join(TAB_DIR, f'{name}.csv')
    df.to_csv(path)
    print(f"    ✓ {name}.csv")


def panel_label(ax, label, x=-0.12, y=1.08):
    """Add bold panel label in Nature style."""
    ax.text(x, y, label, transform=ax.transAxes,
            fontsize=9, fontweight='bold', va='top')


# ═══════════════════════════════════════════════════════════════════════════════
# 1. DATA LOADING & MERGING
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 72)
print(" PHASE 1 — Loading and merging GHS-UCDB R2024A layers")
print("=" * 72)

raw = {}
for key, lname in LAYER_NAMES.items():
    raw[key] = load_layer(DATA_PATH, lname, keep_geometry=(key in ('gc', 'cent')))

# --- Master merge ------------------------------------------------------------
df = raw['gc'].copy()

# Extract coordinates from gc geometry BEFORE any merges alter the frame
# Use a robust approach: compute centroids, reproject to WGS84, store as plain arrays
_has_geom = False
try:
    if hasattr(df, 'geometry') and df.geometry is not None and not df.geometry.isna().all():
        # Check CRS and reproject to WGS84 if needed
        gc_crs = df.crs
        print(f"  GC layer CRS: {gc_crs}")

        if gc_crs is not None and not gc_crs.is_geographic:
            print(f"  Reprojecting from {gc_crs} to EPSG:4326 (WGS84) …")
            df_reproj = df.to_crs(epsg=4326)
            _centroids = df_reproj.geometry.centroid
        else:
            _centroids = df.geometry.centroid

        _lat_vals = _centroids.y.values.copy()
        _lon_vals = _centroids.x.values.copy()
        _n_valid = int(np.isfinite(_lat_vals).sum())
        print(f"  Centroid extraction: {_n_valid:,} valid coords from {len(df):,} rows")
        print(f"  Lat range: {np.nanmin(_lat_vals):.2f} to {np.nanmax(_lat_vals):.2f}")
        print(f"  Lon range: {np.nanmin(_lon_vals):.2f} to {np.nanmax(_lon_vals):.2f}")

        # Sanity check: lat should be -90..90, lon -180..180
        if np.nanmax(np.abs(_lat_vals)) > 90:
            print("  ⚠ Coordinates not in degrees — forcing reproject to EPSG:4326")
            df_reproj = df.to_crs(epsg=4326)
            _centroids = df_reproj.geometry.centroid
            _lat_vals = _centroids.y.values.copy()
            _lon_vals = _centroids.x.values.copy()
            print(f"  After reproject: Lat {np.nanmin(_lat_vals):.2f} to "
                  f"{np.nanmax(_lat_vals):.2f}")

        _has_geom = True
except Exception as e:
    print(f"  ⚠ Centroid extraction failed: {e}")

# Drop geometry FIRST, convert to plain DataFrame
if 'geometry' in df.columns:
    df = pd.DataFrame(df.drop(columns='geometry'))

# Now assign coordinates as plain numpy arrays (index-safe)
if _has_geom:
    df['_lat'] = _lat_vals
    df['_lon'] = _lon_vals
    print(f"  _lat in df: {df['_lat'].notna().sum():,} valid")
else:
    df['_lat'] = np.nan
    df['_lon'] = np.nan
    print("  ⚠ No coordinates extracted — maps will be empty")

for key in ['sc', 'em', 'cl', 'ghsl', 'geo', 'sdg', 'infr']:
    tmp = raw[key].copy()
    drop = [c for c in HEADER_COLS if c in tmp.columns]
    if drop:
        tmp.drop(columns=drop, inplace=True)
    df = df.merge(tmp, on=ID_COL, how='left')

# Verify coordinates survived the merges
print(f"  Post-merge _lat valid: {df['_lat'].notna().sum():,} / {len(df):,}")

# --- Standardise income groups -----------------------------------------------
inc_col = find_col(df, 'GC_DEV_WIG')
df['income_group'] = df[inc_col].map(INCOME_MAP)
df.dropna(subset=['income_group'], inplace=True)
df['income_group'] = pd.Categorical(df['income_group'],
                                    categories=INCOME_ORDER, ordered=True)

reg_col = find_col(df, 'GC_DEV_USR')
df['sdg_region'] = df[reg_col]

print(f"\nMaster frame: {df.shape[0]:,} cities × {df.shape[1]:,} columns")
print(df['income_group'].value_counts().sort_index().to_string())


# ═══════════════════════════════════════════════════════════════════════════════
# 2. VARIABLE EXTRACTION & DERIVED MEASURES
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 72)
print(" PHASE 2 — Extracting analytical variables")
print("=" * 72)

# Registry of variable column names
V = {}

# --- Morphological variables -------------------------------------------------
V['bh_avg']  = to_num(df, 'GH_BUH_AVG')
V['bh_max']  = to_num(df, 'GH_BUH_MAX')
V['bh_std']  = to_num(df, 'GH_BUH_STD')
V['bpc_tot'] = to_num(df, 'GH_BPC_TOT')
V['bpc_res'] = to_num(df, 'GH_BPC_RES')
V['bpc_nre'] = to_num(df, 'GH_BPC_NRE')

# Built-up volume → residential ratio
V['buv_tot'] = to_num(df, 'GH_BUV_TOT', exclude=['RES', 'NRE'])
V['buv_res'] = to_num(df, 'GH_BUV_RES')
if V['buv_tot'] and V['buv_res']:
    df['res_vol_ratio'] = df[V['buv_res']] / df[V['buv_tot']].replace(0, np.nan)
    V['res_ratio'] = 'res_vol_ratio'

# Building morphology type shares
V['btypes'] = {}
for code, label in zip(BTYPE_CODES, BTYPE_LABELS):
    col = find_col(df, f'GH_BUT_{code}')
    if col:
        df[col] = pd.to_numeric(df[col], errors='coerce')
        V['btypes'][label] = col

# Local Climate Zones (17 classes)
lcz_cols = []
for i in range(1, 18):
    col = find_col(df, f'CL_LCZ_A{i:02d}')
    if col:
        df[col] = pd.to_numeric(df[col], errors='coerce')
        lcz_cols.append(col)
V['lcz_cols'] = lcz_cols

# --- Emission variables ------------------------------------------------------
V['co2_tot']  = to_num(df, 'EM_CO2_TOT')
V['co2_pec']  = to_num(df, 'EM_CO2_PEC')
V['ghg_tot']  = to_num(df, 'EM_GHG_TOT')
V['pm25_con'] = to_num(df, 'EM_PM2_CON')

V['sectors'] = {}
for code, label in SECTOR_KEYS.items():
    col = find_col(df, f'EM_CO2_{code}')
    if col:
        df[col] = pd.to_numeric(df[col], errors='coerce')
        V['sectors'][label] = col

V['sec_shares'] = {}
for code, label in SHARE_CODES.items():
    col = find_col(df, f'EM_CO2_{code}')
    if col:
        df[col] = pd.to_numeric(df[col], errors='coerce')
        V['sec_shares'][label] = col

# --- Renewable energy --------------------------------------------------------
V['pv_out'] = to_num(df, 'CL_REN_PVO')
# Find wind speed columns; prefer 100 m hub height
wind_candidates = [c for c in df.columns if 'CL_REN_W' in c.upper()]
if wind_candidates:
    # Sort to prefer W10 (100m) if available, else last
    V['wind'] = sorted(wind_candidates, reverse=True)[0]
    df[V['wind']] = pd.to_numeric(df[V['wind']], errors='coerce')
else:
    V['wind'] = None

# --- Control variables -------------------------------------------------------
V['gdp_pc']    = to_num(df, 'SC_GDP_AVG')
V['pop']       = to_num(df, 'GH_POP_TOT')
V['area']      = to_num(df, 'GC_UCA_KM2')
V['temp']      = to_num(df, 'CL_B01_CUR')
V['precip']    = to_num(df, 'CL_B12_CUR')
V['temp_seas'] = to_num(df, 'CL_B04_CUR')
V['hdi']       = to_num(df, 'SC_SEC_HDI')
V['elev']      = to_num(df, 'GE_ELV_AVG')
V['cisi']      = to_num(df, 'IN_CIS_ALL')
V['road_den']  = to_num(df, 'IN_ROA_DEN')

# Lat/lon: use the columns extracted from gc polygon centroids
V['lat'] = '_lat'
V['lon'] = '_lon'
print(f"  Coordinates: {df['_lat'].notna().sum():,} cities with valid lat/lon")

# SDG 11.3.1 sprawl ratio (most recent period)
V['lue_lpr'] = find_col(df, 'SD_LUE_LPR')
if V['lue_lpr']:
    df[V['lue_lpr']] = pd.to_numeric(df[V['lue_lpr']], errors='coerce')

# --- Derived variables -------------------------------------------------------
if V['pop'] and V['area']:
    df['pop_density'] = df[V['pop']] / df[V['area']].replace(0, np.nan)

if V['co2_pec']:
    df['ln_co2_pc'] = np.log(df[V['co2_pec']].replace(0, np.nan))
if V['gdp_pc']:
    df['ln_gdp_pc'] = np.log(df[V['gdp_pc']].replace(0, np.nan))
if V['pop']:
    df['ln_pop'] = np.log(df[V['pop']].replace(0, np.nan))

# Combined renewable potential index (min-max normalised mean)
if V['pv_out'] and V['wind']:
    re_sub = df[[V['pv_out'], V['wind']]].dropna()
    if len(re_sub) > 100:
        scaler = MinMaxScaler()
        re_scaled = scaler.fit_transform(re_sub)
        df.loc[re_sub.index, 're_index'] = re_scaled.mean(axis=1)

n_vars = sum(1 for val in V.values() if val is not None and not isinstance(val, (dict, list)))
print(f"Variables registered: {n_vars} scalar + "
      f"{len(V.get('btypes', {}))} building types + "
      f"{len(V.get('lcz_cols', []))} LCZ + "
      f"{len(V.get('sectors', {}))} sectors")
print(f"Sample: {df.shape[0]:,} cities")

# ═══════════════════════════════════════════════════════════════════════════════
# 3. MORPHOLOGICAL CLUSTER ANALYSIS  (Results §1)
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 72)
print(" PHASE 3 — Morphological cluster analysis")
print("=" * 72)

# --- Assemble feature matrix -------------------------------------------------
# Core features: building height, built-up per capita, building types
core_feats = []
for key in ['bh_avg', 'bh_max', 'bh_std', 'bpc_tot', 'bpc_res', 'bpc_nre']:
    col = V.get(key)
    if col and col in df.columns:
        core_feats.append(col)

if 'res_vol_ratio' in df.columns:
    core_feats.append('res_vol_ratio')

for label, col in V['btypes'].items():
    if col in df.columns:
        core_feats.append(col)

# Diagnose missingness per feature
print("  Feature missingness:")
for f in core_feats:
    n_valid = df[f].notna().sum()
    print(f"    {f}: {n_valid:,} / {len(df):,} ({n_valid/len(df)*100:.1f}%)")

# Check how many cities have all core features
n_core_complete = df.dropna(subset=core_feats).shape[0]
print(f"  Cities with all core features: {n_core_complete:,}")

# LCZ PCA — only add if it preserves most of the sample
lcz_valid = [c for c in lcz_cols if c in df.columns]
lcz_feats = []
if len(lcz_valid) >= 5:
    lcz_complete = df[lcz_valid].dropna()
    print(f"  Cities with all {len(lcz_valid)} LCZ columns: {len(lcz_complete):,}")

    # Only use LCZ if ≥80% of core-complete cities also have LCZ data
    overlap = df.dropna(subset=core_feats).index.intersection(lcz_complete.index)
    pct_overlap = len(overlap) / max(n_core_complete, 1) * 100
    print(f"  LCZ overlap with core: {len(overlap):,} ({pct_overlap:.1f}%)")

    if pct_overlap >= 50:
        pca = PCA(n_components=min(5, len(lcz_valid)))
        lcz_pcs = pca.fit_transform(StandardScaler().fit_transform(
            df.loc[lcz_complete.index, lcz_valid]))
        cum_var = np.cumsum(pca.explained_variance_ratio_)
        n_keep = min(max(np.searchsorted(cum_var, 0.85) + 1, 3), pca.n_components_)
        for i in range(n_keep):
            cname = f'lcz_pc{i+1}'
            df.loc[lcz_complete.index, cname] = lcz_pcs[:, i]
            lcz_feats.append(cname)
        print(f"  LCZ PCA → {n_keep} PCs ({cum_var[n_keep-1]:.1%} variance)")
    else:
        print(f"  ⚠ LCZ excluded from clustering (only {pct_overlap:.1f}% overlap)")

# Final feature set: core features + LCZ (if available)
morph_feats = core_feats + lcz_feats
print(f"  Feature vector: {len(morph_feats)} dimensions "
      f"({len(core_feats)} core + {len(lcz_feats)} LCZ)")

# --- Prepare clustering dataset ----------------------------------------------
df_cl = df.dropna(subset=morph_feats).copy()
X_raw  = df_cl[morph_feats].values
X_sc   = StandardScaler().fit_transform(X_raw)
print(f"  Clustering sample: {len(df_cl):,} cities")

# --- Evaluate k = 4 … 8 -----------------------------------------------------
K_RANGE = range(4, 9)
sil, bic = [], []

for k in K_RANGE:
    km = KMeans(n_clusters=k, n_init=20, random_state=42)
    lab = km.fit_predict(X_sc)
    s = silhouette_score(X_sc, lab, sample_size=min(5000, len(X_sc)))
    sil.append(s)

    gm = GaussianMixture(n_components=k, n_init=5, random_state=42)
    gm.fit(X_sc)
    bic.append(gm.bic(X_sc))
    print(f"    k={k}  Silhouette={s:.4f}  BIC={bic[-1]:,.0f}")

k_best = list(K_RANGE)[int(np.argmax(sil))]
print(f"  → Selected k = {k_best} (max silhouette)")

# --- Extended Data Fig 1: Cluster validation ---------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(FIG_2COL, FIG_1COL * 0.6))

ax1.plot(list(K_RANGE), sil, 'o-', color='#1B3A5C', ms=4, zorder=3)
ax1.axvline(k_best, color='#E07B39', ls='--', lw=0.7, alpha=0.6)
ax1.set(xlabel='Number of clusters ($k$)', ylabel='Silhouette score')
panel_label(ax1, 'a')

ax2.plot(list(K_RANGE), bic, 's-', color='#2E75B6', ms=4, zorder=3)
ax2.axvline(list(K_RANGE)[int(np.argmin(bic))],
            color='#E07B39', ls='--', lw=0.7, alpha=0.6)
ax2.set(xlabel='Number of clusters ($k$)', ylabel='BIC (Gaussian mixture)')
ax2.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{x/1e6:.1f}M'))
panel_label(ax2, 'b')

fig.tight_layout(w_pad=3)
save_fig(fig, 'ED_Fig1_cluster_validation')

# --- Final clustering --------------------------------------------------------
km_fin = KMeans(n_clusters=k_best, n_init=50, random_state=42)
df_cl['cluster'] = km_fin.fit_predict(X_sc)

# Inverse-transform centroids to original scale
centroids = pd.DataFrame(
    StandardScaler().fit(df_cl[morph_feats]).inverse_transform(km_fin.cluster_centers_),
    columns=morph_feats
)

# Auto-label by mean building height
bh_col = V.get('bh_avg')
if bh_col and bh_col in centroids.columns:
    height_order = centroids[bh_col].sort_values().index.tolist()
    label_pool = ['Low-rise lightweight', 'Sprawling low-rise',
                  'Open mid-rise', 'Compact mid-rise',
                  'Compact high-rise', 'Dense megacity',
                  'Mixed tall', 'Other']
    arch_map = {}
    for rank, idx in enumerate(height_order):
        arch_map[idx] = label_pool[min(rank, len(label_pool) - 1)]
else:
    arch_map = {i: f'Archetype {i+1}' for i in range(k_best)}

df_cl['archetype'] = df_cl['cluster'].map(arch_map)
df = df.merge(df_cl[[ID_COL, 'cluster', 'archetype']],
              on=ID_COL, how='left', suffixes=('', '_dup'))

# Drop any duplicate columns from merge
dup_cols = [c for c in df.columns if c.endswith('_dup')]
if dup_cols:
    df.drop(columns=dup_cols, inplace=True)

arch_list = sorted(df['archetype'].dropna().unique())
arch_color = {a: ARCHETYPE_PAL[i % len(ARCHETYPE_PAL)] for i, a in enumerate(arch_list)}

print(f"\n  Archetype counts:")
print(df['archetype'].value_counts().sort_index().to_string())

# --- Table 1: Archetype summary ---------------------------------------------
rows = []
for arch in arch_list:
    s = df[df['archetype'] == arch]
    rows.append({
        'Archetype':            arch,
        'N':                    len(s),
        'Median height (m)':    s[V['bh_avg']].median()  if V['bh_avg'] else np.nan,
        'Median pop density':   s['pop_density'].median() if 'pop_density' in s else np.nan,
        'Median CO₂ pc (t)':    s[V['co2_pec']].median()  if V['co2_pec'] else np.nan,
        'Median GDP pc ($k)':   (s[V['gdp_pc']].median() / 1e3) if V['gdp_pc'] else np.nan,
        'Median PM2.5 (µg/m³)': s[V['pm25_con']].median() if V['pm25_con'] else np.nan,
        'Median PV (kWh/kWp)':  s[V['pv_out']].median()   if V['pv_out'] else np.nan,
    })
tab1 = pd.DataFrame(rows).set_index('Archetype')
print("\n", tab1.round(2).to_string())
save_table(tab1, 'Table1_archetype_summary')


# ═══════════════════════════════════════════════════════════════════════════════
# 4. FIGURE 1 — Global morphological typology map  (Results §1)
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 72)
print(" PHASE 4 — Figure 1: Global morphological map")
print("=" * 72)

lat_col, lon_col = V['lat'], V['lon']
n_coords = df[[lat_col, lon_col]].dropna().shape[0]
print(f"  Lat: {lat_col}  |  Lon: {lon_col}  |  Valid: {n_coords:,}")

fig = plt.figure(figsize=(FIG_2COL, FIG_2COL * 0.6))
gs = gridspec.GridSpec(1, 2, width_ratios=[3, 1], wspace=0.08)

# Panel a: World scatter map
ax_map = fig.add_subplot(gs[0])

# Basemap
try:
    world = gpd.read_file(
        "https://naciscdn.org/naturalearth/110m/cultural/ne_110m_admin_0_countries.zip"
    )
except Exception:
    try:
        world = gpd.read_file(gpd.datasets.get_path('naturalearth_lowres'))
    except Exception:
        world = None

if world is not None:
    world.plot(ax=ax_map, color='#FAFAFA', edgecolor='#CCCCCC', lw=0.2)

# Vivid, high-contrast palette
MAP_COLORS = ['#E63946', '#457B9D', '#2A9D8F', '#E9C46A',
              '#F4A261', '#264653', '#6A0572', '#1D3557']
arch_color_map = {a: MAP_COLORS[i % len(MAP_COLORS)] for i, a in enumerate(arch_list)}

plot_df = df.dropna(subset=[lat_col, lon_col, 'archetype']).copy()
print(f"  Plotting {len(plot_df):,} cities on map")

# Plot smallest archetypes first so they are visible on top
arch_sizes = plot_df['archetype'].value_counts()
arch_plot_order = arch_sizes.sort_values().index.tolist()

for arch in arch_plot_order:
    sub = plot_df[plot_df['archetype'] == arch]
    ax_map.scatter(sub[lon_col].values, sub[lat_col].values,
                   s=2.0, alpha=0.75, color=arch_color_map[arch],
                   label=f'{arch} ({len(sub):,})', rasterized=True,
                   linewidths=0, zorder=3)

ax_map.set(xlim=(-180, 180), ylim=(-60, 85), xlabel='', ylabel='')
ax_map.set_facecolor('#E8F0FE')
ax_map.tick_params(labelsize=5)
ax_map.legend(loc='lower left', fontsize=4.5, markerscale=5,
              frameon=True, framealpha=0.95, edgecolor='none',
              handletextpad=0.3, borderpad=0.3)
panel_label(ax_map, 'a', x=-0.02, y=1.04)

# Update arch_color globally
arch_color = arch_color_map

# Panel b: Archetype share by income group
ax_bar = fig.add_subplot(gs[1])
cross = pd.crosstab(df['income_group'], df['archetype'], normalize='index') * 100
cross = cross.reindex(columns=arch_list)
cross.plot.barh(stacked=True, ax=ax_bar,
                color=[arch_color[c] for c in cross.columns],
                edgecolor='none', lw=0)
ax_bar.set(xlabel='Share (%)', ylabel='', xlim=(0, 100))
ax_bar.legend(fontsize=4, loc='lower right', frameon=True,
              framealpha=0.95, edgecolor='none')
panel_label(ax_bar, 'b', x=-0.15, y=1.04)

save_fig(fig, 'Fig1_global_morphological_map')


# ═══════════════════════════════════════════════════════════════════════════════
# 5. FIGURE 2 — Morphology–carbon intensity relationship  (Results §2)
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 72)
print(" PHASE 5 — Figure 2: Morphology vs carbon intensity")
print("=" * 72)

fig, axes = plt.subplots(1, 3, figsize=(FIG_2COL, FIG_1COL * 0.8))

# --- Panel a: Box plots by archetype × income --------------------------------
ax = axes[0]
bp = df.dropna(subset=[V['co2_pec'], 'archetype']).copy()
bp['co2_val'] = bp[V['co2_pec']]
bp = bp[bp['co2_val'] <= bp['co2_val'].quantile(0.99)]

sns.boxplot(data=bp, y='archetype', x='co2_val', order=arch_list,
            hue='income_group', hue_order=INCOME_ORDER,
            palette=INCOME_COLORS, fliersize=0.2, linewidth=0.4, ax=ax,
            showfliers=False)
ax.set(xlabel='CO$_2$ per capita (t)', ylabel='')
ax.legend(title='Income', fontsize=4.5, title_fontsize=5,
          loc='lower right', frameon=True, edgecolor='none')
panel_label(ax, 'a')

# --- Panel b: OLS coefficient plot -------------------------------------------
ax = axes[1]

reg_df = df.dropna(subset=['ln_co2_pc', 'ln_gdp_pc', 'ln_pop', 'archetype']).copy()
if V['temp']:
    reg_df['temp'] = reg_df[V['temp']]
    reg_df.dropna(subset=['temp'], inplace=True)
if V['precip']:
    reg_df['precip'] = reg_df[V['precip']]
    reg_df.dropna(subset=['precip'], inplace=True)

# Region dummies
reg_dum = pd.get_dummies(reg_df['sdg_region'], prefix='reg', drop_first=True).astype(int)
# Archetype dummies
arch_dum = pd.get_dummies(reg_df['archetype'], prefix='arch', drop_first=True).astype(int)

controls = ['ln_gdp_pc', 'ln_pop']
if 'temp' in reg_df.columns:
    controls.append('temp')
if 'precip' in reg_df.columns:
    controls.append('precip')

X_full = pd.concat([reg_df[controls].reset_index(drop=True),
                     arch_dum.reset_index(drop=True),
                     reg_dum.reset_index(drop=True)], axis=1)
X_full.index = reg_df.index                      # restore original index
X_full = sm.add_constant(X_full)

# Safety: force every column to float, drop anything that fails
for col in X_full.columns:
    X_full[col] = pd.to_numeric(X_full[col], errors='coerce')
mask = X_full.notna().all(axis=1) & reg_df['ln_co2_pc'].notna()
X_full = X_full.loc[mask]
y_full = reg_df.loc[mask, 'ln_co2_pc'].astype(float)

ols_model = sm.OLS(y_full, X_full).fit(cov_type='HC3')

# Plot archetype coefficients
arch_vars = [c for c in ols_model.params.index if c.startswith('arch_')]
coefs = ols_model.params[arch_vars]
ci_lo = ols_model.conf_int().loc[arch_vars, 0]
ci_hi = ols_model.conf_int().loc[arch_vars, 1]
labels = [c.replace('arch_', '').replace('_', ' ') for c in arch_vars]

ypos = np.arange(len(arch_vars))
ax.barh(ypos, coefs,
        xerr=[coefs - ci_lo, ci_hi - coefs],
        color='#2E75B6', alpha=0.75, height=0.55,
        capsize=2, ecolor='#444', error_kw={'lw': 0.6})
ax.axvline(0, color='k', lw=0.5)
ax.set_yticks(ypos)
ax.set_yticklabels(labels, fontsize=5)
ax.set_xlabel('Coefficient (95% CI)')
panel_label(ax, 'b')

# --- Panel c: Partial regression — building height vs CO2 --------------------
ax = axes[2]
if V['bh_avg']:
    pr = df.dropna(subset=['ln_co2_pc', 'ln_gdp_pc', V['bh_avg']]).copy()
    pr['bh'] = pr[V['bh_avg']]
    X_c = sm.add_constant(pr['ln_gdp_pc'])
    ry = sm.OLS(pr['ln_co2_pc'], X_c).fit().resid
    rx = sm.OLS(pr['bh'], X_c).fit().resid

    ax.scatter(rx, ry, s=0.25, alpha=0.12, color='#2E75B6', rasterized=True)

    sl, ic, r, pv, se = stats.linregress(rx, ry)
    xln = np.linspace(rx.quantile(0.01), rx.quantile(0.99), 100)
    ax.plot(xln, ic + sl * xln, color='#E07B39', lw=1)
    ax.text(0.05, 0.95,
            f'$\\beta$ = {sl:.3f}\n$r$ = {r:.3f}\n$p$ < 0.001' if pv < 0.001
            else f'$\\beta$ = {sl:.3f}\n$r$ = {r:.3f}\n$p$ = {pv:.3f}',
            transform=ax.transAxes, fontsize=5.5, va='top',
            bbox=dict(boxstyle='round,pad=0.3', fc='w', alpha=0.85, ec='none'))

ax.set(xlabel='Building height (residual)',
       ylabel='ln(CO$_2$ per capita) (residual)')
panel_label(ax, 'c')

fig.tight_layout(w_pad=2)
save_fig(fig, 'Fig2_morphology_carbon_relationship')

# --- Save OLS table ----------------------------------------------------------
ols_tab = pd.DataFrame({
    'Coef.':   ols_model.params,
    'SE':      ols_model.bse,
    't':       ols_model.tvalues,
    'p':       ols_model.pvalues,
    'CI_lo':   ols_model.conf_int()[0],
    'CI_hi':   ols_model.conf_int()[1],
})
save_table(ols_tab, 'Table2_OLS_baseline')
print(f"  OLS: R² = {ols_model.rsquared:.4f}, "
      f"Adj-R² = {ols_model.rsquared_adj:.4f}, "
      f"N = {int(ols_model.nobs):,}")

# ═══════════════════════════════════════════════════════════════════════════════
# 6. FIGURE 3 — Sectoral emission decomposition  (Results §3)
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 72)
print(" PHASE 6 — Figure 3: Sectoral decomposition by archetype")
print("=" * 72)

fig = plt.figure(figsize=(FIG_2COL, FIG_1COL * 1.1))
gs3 = gridspec.GridSpec(1, 3, width_ratios=[2.2, 1.0, 1.2], wspace=0.65)

# --- Panel a: Stacked bar — sectoral CO₂ shares by archetype ----------------
ax_a = fig.add_subplot(gs3[0])
if V['sec_shares']:
    share_rows = []
    for arch in arch_list:
        sub = df[df['archetype'] == arch]
        row = {'Archetype': arch}
        for sector, col in V['sec_shares'].items():
            row[sector] = sub[col].median()
        share_rows.append(row)

    share_df = pd.DataFrame(share_rows).set_index('Archetype')
    share_df = share_df.div(share_df.sum(axis=1), axis=0) * 100
    share_df = share_df[list(SECTOR_COLORS.keys())]  # consistent order

    share_df.plot.barh(
        stacked=True, ax=ax_a,
        color=[SECTOR_COLORS[s] for s in share_df.columns],
        edgecolor='none', lw=0, legend=False
    )
    ax_a.set(xlabel='CO$_2$ share (%)', ylabel='', xlim=(0, 105))
    handles = [mpatches.Patch(color=SECTOR_COLORS[s], label=s)
               for s in share_df.columns]
    ax_a.legend(handles=handles, fontsize=4.5, loc='lower right',
                frameon=True, edgecolor='none', ncol=2)
panel_label(ax_a, 'a')

# --- Panel b: PM₂.₅ by archetype -------------------------------------------
ax_b = fig.add_subplot(gs3[1])
if V['pm25_con']:
    pm = df.dropna(subset=[V['pm25_con'], 'archetype']).copy()
    pm['pm25'] = pm[V['pm25_con']]
    pm = pm[pm['pm25'] <= pm['pm25'].quantile(0.99)]
    sns.boxplot(data=pm, y='archetype', x='pm25', order=arch_list,
                color='#5BA3D9', fliersize=0, linewidth=0.4,
                ax=ax_b, showfliers=False)
    ax_b.axvline(15, color='#D62728', ls='--', lw=0.6, label='WHO guideline')
    ax_b.set(xlabel='PM$_{2.5}$ (µg/m³)', ylabel='')
    ax_b.tick_params(axis='y', labelleft=False)   # hide duplicate archetype labels
    ax_b.legend(fontsize=5, frameon=True, edgecolor='none')
panel_label(ax_b, 'b')

# --- Panel c: Transport vs residential share scatter -------------------------
ax_c = fig.add_subplot(gs3[2])
tra_col = V['sec_shares'].get('Transport')
res_col = V['sec_shares'].get('Residential')
if tra_col and res_col:
    sc = df.dropna(subset=[tra_col, res_col, 'archetype']).copy()

    # Auto-detect whether shares are 0–1 or 0–100
    tra_max = sc[tra_col].quantile(0.99)
    scale = 1 if tra_max > 1.5 else 100
    print(f"  Sector share scale: {'already %' if scale == 1 else 'fraction → ×100'} "
          f"(transport Q99 = {tra_max:.3f})")

    for arch in arch_list:
        sub = sc[sc['archetype'] == arch]
        ax_c.scatter(sub[tra_col] * scale, sub[res_col] * scale,
                     s=2.0, alpha=0.35, color=arch_color[arch],
                     label=arch, rasterized=True, linewidths=0)
    ax_c.plot([0, 80], [0, 80], 'k--', lw=0.4, alpha=0.4)
    ax_c.set(xlabel='Transport share (%)', ylabel='Residential share (%)',
             xlim=(0, 80), ylim=(0, 80))
    ax_c.legend(fontsize=4, markerscale=4, frameon=True, edgecolor='none',
                loc='upper right')
panel_label(ax_c, 'c')

save_fig(fig, 'Fig3_sectoral_decomposition')

# --- Sectoral regressions table ----------------------------------------------
sec_results = []
if V['sectors']:
    print("\n  Sectoral regression diagnostics:")
    for sector, col in V['sectors'].items():
        try:
            sd = df.dropna(subset=['ln_gdp_pc', 'ln_pop', 'archetype']).copy()
            sd['ln_y'] = np.log(sd[col].replace(0, np.nan))
            sd.dropna(subset=['ln_y'], inplace=True)
            ad = pd.get_dummies(sd['archetype'], prefix='arch', drop_first=True).astype(int)
            sX = sm.add_constant(
                pd.concat([sd[['ln_gdp_pc', 'ln_pop']].reset_index(drop=True),
                           ad.reset_index(drop=True)], axis=1)
            )
            sX.index = sd.index
            for col in sX.columns:
                sX[col] = pd.to_numeric(sX[col], errors='coerce')
            sX = sX.dropna()
            sy = sd.loc[sX.index, 'ln_y']
            sm_res = sm.OLS(sy, sX).fit(cov_type='HC3')
            sec_results.append({
                'Sector': sector, 'R²': sm_res.rsquared,
                'Adj R²': sm_res.rsquared_adj,
                'N': int(sm_res.nobs), 'F': sm_res.fvalue,
            })
            print(f"    {sector:12s}  R²={sm_res.rsquared:.3f}  N={int(sm_res.nobs):,}")
        except Exception as e:
            print(f"    {sector:12s}  FAILED: {e}")

if sec_results:
    save_table(pd.DataFrame(sec_results), 'Table3_sectoral_regressions')

# Save sectoral share table
if 'share_df' in dir():
    save_table(share_df, 'ED_Table1_sectoral_shares')


# ═══════════════════════════════════════════════════════════════════════════════
# 7. FIGURE 4 — Temporal dynamics  (Results §4)
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 72)
print(" PHASE 7 — Figure 4: Temporal trajectories (1990–2020)")
print("=" * 72)

# Build panel from emission layer
em_raw = raw['em']
YEARS = [1990, 1995, 2000, 2005, 2010, 2015, 2020]

panel_rows = []
for yr in YEARS:
    co2_c = find_col(em_raw, f'EM_CO2_PEC_{yr}')
    if not co2_c:
        continue
    em_raw[co2_c] = pd.to_numeric(em_raw[co2_c], errors='coerce')
    for _, row in em_raw.iterrows():
        val = row[co2_c]
        if pd.notna(val) and val > 0:
            panel_rows.append({'id': row[ID_COL], 'year': yr, 'co2_pc': val})

panel = pd.DataFrame(panel_rows)
panel = panel.merge(
    df[[ID_COL, 'income_group', 'archetype']].drop_duplicates(),
    left_on='id', right_on=ID_COL, how='inner'
)
print(f"  Panel: {len(panel):,} city-year observations")

# --- Build height-change panel for densification analysis --------------------
ghsl_raw = raw['ghsl']
bh_first, bh_last = None, None
for yr in [2000, 2005, 2010, 2015, 2020]:
    c = find_col(ghsl_raw, f'GH_BUH_AVG_{yr}')
    if c:
        if bh_first is None:
            bh_first = (yr, c)
        bh_last = (yr, c)

if len(panel) > 100:
    fig, axes = plt.subplots(1, 3, figsize=(FIG_2COL, FIG_1COL * 0.7))

    # Panel a: Median CO₂ trajectories by income group
    ax = axes[0]
    traj = panel.groupby(['year', 'income_group'])['co2_pc'].median().reset_index()
    for inc in INCOME_ORDER:
        sub = traj[traj['income_group'] == inc]
        if not sub.empty:
            ax.plot(sub['year'], sub['co2_pc'], 'o-', ms=3,
                    color=INCOME_COLORS[inc], label=inc)
    ax.set(xlabel='Year', ylabel='Median CO$_2$ per capita (t)')
    ax.legend(fontsize=5, frameon=True, edgecolor='none')
    panel_label(ax, 'a')

    # Panel b: Median CO₂ trajectories by archetype
    ax = axes[1]
    traj2 = panel.groupby(['year', 'archetype'])['co2_pc'].median().reset_index()
    for i, arch in enumerate(arch_list):
        sub = traj2[traj2['archetype'] == arch]
        if not sub.empty:
            ax.plot(sub['year'], sub['co2_pc'], 'o-', ms=3,
                    color=ARCHETYPE_PAL[i % len(ARCHETYPE_PAL)], label=arch)
    ax.set(xlabel='Year', ylabel='Median CO$_2$ per capita (t)')
    ax.legend(fontsize=4, frameon=True, edgecolor='none', loc='upper left')
    panel_label(ax, 'b')

    # Panel c: Emission growth rate by income group (1990→2020)
    ax = axes[2]
    early_yr = YEARS[0]
    late_yr  = YEARS[-1]
    p_early = panel[panel['year'] == early_yr].set_index('id')['co2_pc']
    p_late  = panel[panel['year'] == late_yr].set_index('id')['co2_pc']
    common  = p_early.index.intersection(p_late.index)
    growth  = ((p_late.loc[common] - p_early.loc[common]) /
               p_early.loc[common].replace(0, np.nan) * 100)

    growth_df = growth.reset_index()
    growth_df.columns = ['id', 'pct_change']
    growth_df = growth_df.merge(
        df[[ID_COL, 'income_group']].drop_duplicates(),
        left_on='id', right_on=ID_COL, how='inner'
    )
    growth_df = growth_df.dropna(subset=['pct_change'])
    # Clip outliers for display
    growth_df['pct_change'] = growth_df['pct_change'].clip(-200, 500)

    sns.boxplot(data=growth_df, y='income_group', x='pct_change',
                order=INCOME_ORDER, palette=INCOME_COLORS,
                fliersize=0, linewidth=0.4, ax=ax, showfliers=False)
    ax.axvline(0, color='k', lw=0.5)
    ax.set(xlabel=f'CO$_2$ pc change {early_yr}–{late_yr} (%)', ylabel='')
    panel_label(ax, 'c')

    fig.tight_layout(w_pad=2)
    save_fig(fig, 'Fig4_temporal_trajectories')

    # Panel data summary
    panel_summary = panel.groupby('income_group').agg(
        cities=('id', 'nunique'),
        obs=('co2_pc', 'count'),
        median_co2=('co2_pc', 'median'),
    ).round(2)
    save_table(panel_summary, 'ED_Table3_panel_summary')
else:
    print("  ⚠ Insufficient panel data — skipping Figure 4")

# ═══════════════════════════════════════════════════════════════════════════════
# 8. FIGURE 5 — Decarbonisation feasibility typology  (Results §5)
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 72)
print(" PHASE 8 — Figure 5: Decarbonisation feasibility")
print("=" * 72)

if 're_index' in df.columns and V['co2_pec']:
    fd = df.dropna(subset=[V['co2_pec'], 're_index', 'archetype']).copy()
    fd['co2_val'] = fd[V['co2_pec']]
    fd = fd[fd['co2_val'] > 0]

    # Normalise
    fd['co2_n'] = MinMaxScaler().fit_transform(fd[['co2_val']])
    fd['re_n']  = MinMaxScaler().fit_transform(fd[['re_index']])

    co2_med = fd['co2_n'].median()
    re_med  = fd['re_n'].median()

    def quadrant(r):
        hi_c, hi_r = r['co2_n'] >= co2_med, r['re_n'] >= re_med
        if hi_c and hi_r:     return 'Q1: Priority transition'
        elif hi_c and not hi_r: return 'Q2: Constrained'
        elif not hi_c and hi_r: return 'Q3: Ready'
        else:                   return 'Q4: Low urgency'

    fd['quadrant'] = fd.apply(quadrant, axis=1)

    # --- 2-panel figure -------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(FIG_2COL, FIG_1COL * 0.85),
                                    gridspec_kw={'width_ratios': [1.3, 1]})

    # Panel a: Scatter
    for quad, color in QUAD_COLORS.items():
        sub = fd[fd['quadrant'] == quad]
        ax1.scatter(sub['co2_n'], sub['re_n'], s=0.8, alpha=0.22,
                    color=color, label=f'{quad} (n={len(sub):,})',
                    rasterized=True)

    ax1.axvline(co2_med, color='grey', lw=0.5, ls='--', alpha=0.4)
    ax1.axhline(re_med, color='grey', lw=0.5, ls='--', alpha=0.4)

    # Quadrant annotations
    txt_kw = dict(fontsize=5, alpha=0.6, ha='center', va='center', style='italic')
    ax1.text(0.25, 0.75, 'Ready', transform=ax1.transAxes, color='#2CA02C', **txt_kw)
    ax1.text(0.75, 0.75, 'Priority\ntransition', transform=ax1.transAxes,
             color='#D62728', **txt_kw)
    ax1.text(0.25, 0.25, 'Low urgency', transform=ax1.transAxes,
             color='#1F77B4', **txt_kw)
    ax1.text(0.75, 0.25, 'Constrained', transform=ax1.transAxes,
             color='#FF7F0E', **txt_kw)

    ax1.set(xlabel='Per capita CO$_2$ (normalised)',
            ylabel='Renewable energy potential (normalised)',
            xlim=(-0.03, 1.03), ylim=(-0.03, 1.03))
    ax1.legend(fontsize=5, markerscale=5, frameon=True, edgecolor='none',
               loc='upper right')
    panel_label(ax1, 'a')

    # Panel b: Quadrant composition by income group
    qt = pd.crosstab(fd['quadrant'], fd['income_group'], normalize='index') * 100
    qt = qt.reindex(columns=INCOME_ORDER)
    qt.plot.barh(stacked=True, ax=ax2,
                 color=[INCOME_COLORS[i] for i in INCOME_ORDER],
                 edgecolor='none', lw=0)
    ax2.set(xlabel='Share of cities (%)', ylabel='', xlim=(0, 100))
    ax2.legend(fontsize=5, frameon=True, edgecolor='none')
    panel_label(ax2, 'b')

    fig.tight_layout(w_pad=2)
    save_fig(fig, 'Fig5_decarbonisation_feasibility')

    # --- Table 4: Quadrant profile --------------------------------------------
    quad_tab = fd.groupby('quadrant').agg(
        N=('co2_val', 'count'),
        Median_CO2_pc=('co2_val', 'median'),
        Median_RE=('re_index', 'median'),
        Median_GDP_k=(V['gdp_pc'], lambda x: x.median() / 1e3),
        Median_Height=(V['bh_avg'], 'median') if V['bh_avg'] else ('co2_val', 'count'),
    ).round(3)
    print(quad_tab)
    save_table(quad_tab, 'Table4_feasibility_quadrants')

    # Sensitivity: vary threshold from 40th to 60th percentile
    sens_rows = []
    for pct in [40, 45, 50, 55, 60]:
        co2_thr = fd['co2_n'].quantile(pct / 100)
        re_thr  = fd['re_n'].quantile(pct / 100)
        n_q1 = ((fd['co2_n'] >= co2_thr) & (fd['re_n'] >= re_thr)).sum()
        n_q2 = ((fd['co2_n'] >= co2_thr) & (fd['re_n'] <  re_thr)).sum()
        sens_rows.append({'Threshold_pct': pct, 'Q1_priority': n_q1,
                          'Q2_constrained': n_q2, 'Total': len(fd)})
    save_table(pd.DataFrame(sens_rows), 'ED_Table4_threshold_sensitivity')
else:
    print("  ⚠ Missing renewable index or CO₂ data — skipping Figure 5")


# ═══════════════════════════════════════════════════════════════════════════════
# 9. QUANTILE REGRESSIONS  (Extended Data)
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 72)
print(" PHASE 9 — Quantile regressions")
print("=" * 72)

QUANTILES = [0.10, 0.25, 0.50, 0.75, 0.90]
qr_rows = []

try:
    arch_vars = [c for c in ols_model.params.index if c.startswith('arch_')]
    for q in QUANTILES:
        qr = QuantReg(y_full, X_full).fit(q=q, max_iter=2000)
        for var in arch_vars:
            qr_rows.append({
                'Quantile': q,
                'Variable': var.replace('arch_', '').replace('_', ' '),
                'Coef': qr.params[var],
                'SE': qr.bse[var],
                'p': qr.pvalues[var],
                'CI_lo': qr.conf_int().loc[var, 0],
                'CI_hi': qr.conf_int().loc[var, 1],
            })
        print(f"  τ = {q:.2f}  Pseudo-R² = {qr.prsquared:.4f}")
except Exception as e:
    print(f"  Quantile regression failed: {e}")

if qr_rows:
    qr_df = pd.DataFrame(qr_rows)
    save_table(qr_df, 'ED_Table2_quantile_regressions')

    # --- ED Figure 2: Quantile coefficient trajectories -----------------------
    uniq_vars = qr_df['Variable'].unique()
    n_vars = len(uniq_vars)
    ncols = min(3, n_vars)
    nrows = int(np.ceil(n_vars / ncols))

    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(FIG_2COL, FIG_1COL * 0.55 * nrows),
                             squeeze=False)

    for idx, var in enumerate(uniq_vars):
        r, c = divmod(idx, ncols)
        ax = axes[r][c]
        sub = qr_df[qr_df['Variable'] == var]
        ax.fill_between(sub['Quantile'], sub['CI_lo'], sub['CI_hi'],
                        alpha=0.15, color='#2E75B6')
        ax.plot(sub['Quantile'], sub['Coef'], 'o-', ms=3, color='#1B3A5C')
        # OLS reference
        ols_var = f'arch_{"_".join(var.split())}'
        if ols_var in ols_model.params.index:
            ax.axhline(ols_model.params[ols_var], color='#E07B39',
                       ls='--', lw=0.6, alpha=0.7, label='OLS')
        ax.axhline(0, color='k', lw=0.4)
        ax.set(xlabel='Quantile (τ)', ylabel='Coefficient')
        ax.set_title(var, fontsize=6)
        if idx == 0:
            ax.legend(fontsize=5, frameon=True, edgecolor='none')

    # Hide empty panels
    for idx in range(n_vars, nrows * ncols):
        r, c = divmod(idx, ncols)
        axes[r][c].set_visible(False)

    fig.tight_layout(h_pad=2, w_pad=2)
    save_fig(fig, 'ED_Fig2_quantile_coefficients')


# ═══════════════════════════════════════════════════════════════════════════════
# 10. FIGURE 6 — Policy summary heatmap  (Results §5 / Discussion)
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 72)
print(" PHASE 10 — Figure 6: Policy summary heatmap")
print("=" * 72)

policy_rows = []
for arch in arch_list:
    s = df[df['archetype'] == arch]
    row = {
        'Archetype':   arch,
        'N cities':    len(s),
        'Pop (M)':     s[V['pop']].sum() / 1e6 if V['pop'] else np.nan,
        'CO₂ pc (t)':  s[V['co2_pec']].median() if V['co2_pec'] else np.nan,
        'GDP pc ($k)': (s[V['gdp_pc']].median() / 1e3) if V['gdp_pc'] else np.nan,
        'Height (m)':  s[V['bh_avg']].median() if V['bh_avg'] else np.nan,
        'PM2.5':       s[V['pm25_con']].median() if V['pm25_con'] else np.nan,
        'PV output':   s[V['pv_out']].median() if V['pv_out'] else np.nan,
        'RE index':    s['re_index'].median() if 're_index' in s else np.nan,
        'CISI':        s[V['cisi']].median() if V['cisi'] else np.nan,
        'Road den.':   s[V['road_den']].median() if V['road_den'] else np.nan,
    }
    policy_rows.append(row)

pol_df = pd.DataFrame(policy_rows).set_index('Archetype')
save_table(pol_df, 'Table5_policy_summary')

# Heatmap of normalised values
heat_cols = [c for c in pol_df.columns
             if c not in ('N cities', 'Pop (M)')]
heat = pol_df[heat_cols].copy()
# Normalise each column 0–1 for heatmap display
for c in heat.columns:
    rng = heat[c].max() - heat[c].min()
    if rng > 0:
        heat[c] = (heat[c] - heat[c].min()) / rng

fig, ax = plt.subplots(figsize=(FIG_2COL * 0.85, FIG_1COL * 0.7))
sns.heatmap(heat, annot=pol_df[heat_cols].round(1).values,
            fmt='', cmap='YlOrRd', linewidths=0.5, linecolor='white',
            cbar_kws={'shrink': 0.6, 'label': 'Normalised value'},
            ax=ax, annot_kws={'fontsize': 5})
ax.set_ylabel('')
ax.set_xticklabels(ax.get_xticklabels(), rotation=35, ha='right', fontsize=6)
ax.set_yticklabels(ax.get_yticklabels(), fontsize=6)

save_fig(fig, 'Fig6_policy_heatmap')


# ═══════════════════════════════════════════════════════════════════════════════
# 11. ADDITIONAL DIAGNOSTICS (Extended Data)
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 72)
print(" PHASE 11 — Diagnostics (VIF, spatial autocorrelation)")
print("=" * 72)

# --- Variance Inflation Factors -----------------------------------------------
from statsmodels.stats.outliers_influence import variance_inflation_factor

try:
    vif_X = X_full.drop(columns='const', errors='ignore').dropna()
    vif_vals = [variance_inflation_factor(vif_X.values, i)
                for i in range(vif_X.shape[1])]
    vif_df = pd.DataFrame({'Variable': vif_X.columns, 'VIF': vif_vals})
    vif_df = vif_df.sort_values('VIF', ascending=False)
    print("  Top VIF values:")
    print(vif_df.head(10).to_string(index=False))
    save_table(vif_df, 'ED_Table5_VIF')
except Exception as e:
    print(f"  VIF calculation failed: {e}")

# --- Moran's I on OLS residuals (if PySAL available) -------------------------
try:
    from libpysal.weights import DistanceBand
    from esda.moran import Moran

    resid_df = df.loc[y_full.index].dropna(subset=[V['lat'], V['lon']]).copy()
    resid_df['resid'] = ols_model.resid.loc[resid_df.index]
    coords = resid_df[[V['lon'], V['lat']]].values

    if len(coords) > 500:
        # Subsample for computational feasibility
        np.random.seed(42)
        idx = np.random.choice(len(coords), size=min(3000, len(coords)), replace=False)
        w = DistanceBand(coords[idx], threshold=500, binary=True, silence_warnings=True)
        mi = Moran(resid_df['resid'].values[idx], w)
        print(f"  Moran's I = {mi.I:.4f}, p = {mi.p_sim:.4f}")
    else:
        print("  ⚠ Too few observations for Moran's I")
except ImportError:
    print("  ⚠ PySAL not installed — skipping Moran's I")
    print("    Install: pip install libpysal esda")
except Exception as e:
    print(f"  Moran's I failed: {e}")


# ═══════════════════════════════════════════════════════════════════════════════
# 12. ROBUSTNESS: HDI instead of GDP
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 72)
print(" PHASE 12 — Robustness check: HDI specification")
print("=" * 72)

if V['hdi']:
    rob_df = df.dropna(subset=['ln_co2_pc', V['hdi'], 'ln_pop', 'archetype']).copy()
    rob_df['hdi_val'] = rob_df[V['hdi']]
    if V['temp']:
        rob_df['temp'] = rob_df[V['temp']]

    ad2 = pd.get_dummies(rob_df['archetype'], prefix='arch', drop_first=True).astype(int)
    rd2 = pd.get_dummies(rob_df['sdg_region'], prefix='reg', drop_first=True).astype(int)

    rob_controls = ['hdi_val', 'ln_pop']
    if 'temp' in rob_df.columns:
        rob_controls.append('temp')

    X_rob = pd.concat([rob_df[rob_controls].reset_index(drop=True),
                        ad2.reset_index(drop=True),
                        rd2.reset_index(drop=True)], axis=1)
    X_rob.index = rob_df.index
    X_rob = sm.add_constant(X_rob)
    for col in X_rob.columns:
        X_rob[col] = pd.to_numeric(X_rob[col], errors='coerce')
    X_rob = X_rob.dropna()
    y_rob = rob_df.loc[X_rob.index, 'ln_co2_pc'].astype(float)

    rob_model = sm.OLS(y_rob, X_rob).fit(cov_type='HC3')
    print(f"  Robustness (HDI): R² = {rob_model.rsquared:.4f}, "
          f"Adj-R² = {rob_model.rsquared_adj:.4f}, N = {int(rob_model.nobs):,}")

    rob_tab = pd.DataFrame({
        'Coef.': rob_model.params, 'SE': rob_model.bse,
        't': rob_model.tvalues, 'p': rob_model.pvalues,
    })
    save_table(rob_tab, 'ED_Table6_robustness_HDI')


# ═══════════════════════════════════════════════════════════════════════════════
# 13. SAVE DERIVED ANALYTICAL DATASET
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 72)
print(" PHASE 13 — Exporting derived analytical dataset")
print("=" * 72)

# Diagnostic: check key columns exist and have data
print("  Pre-export diagnostics:")
for check_col in ['_lat', '_lon', 'ln_co2_pc', 'ln_gdp_pc', 'ln_pop',
                   'archetype', 'income_group', 'pop_density', 're_index']:
    if check_col in df.columns:
        n_valid = df[check_col].notna().sum()
        print(f"    {check_col}: {n_valid:,} valid / {len(df):,}")
    else:
        print(f"    {check_col}: *** MISSING from df ***")

# Check for V-referenced columns
for key in ['co2_pec', 'gdp_pc', 'bh_avg', 'temp']:
    col = V.get(key)
    if col and col in df.columns:
        print(f"    V['{key}'] = '{col}': {df[col].notna().sum():,} valid")
    else:
        print(f"    V['{key}'] = '{col}': *** NOT IN df ***")

export_cols = [ID_COL, 'income_group', 'sdg_region', 'archetype', 'cluster']

# Always include coordinates
for c in ['_lat', '_lon']:
    if c in df.columns:
        export_cols.append(c)

for derived in ['pop_density', 'ln_co2_pc', 'ln_gdp_pc', 'ln_pop', 're_index',
                'res_vol_ratio']:
    if derived in df.columns:
        export_cols.append(derived)

for key in ['bh_avg', 'bh_max', 'bh_std', 'co2_pec', 'co2_tot', 'ghg_tot',
            'gdp_pc', 'pop', 'area', 'pm25_con', 'pv_out', 'wind', 'hdi',
            'cisi', 'road_den', 'lat', 'lon', 'temp', 'precip', 'temp_seas',
            'elev']:
    col = V.get(key)
    if col and col in df.columns and col not in export_cols:
        export_cols.append(col)

# Add sector columns
for label, col in V['sectors'].items():
    if col in df.columns and col not in export_cols:
        export_cols.append(col)
for label, col in V['sec_shares'].items():
    if col in df.columns and col not in export_cols:
        export_cols.append(col)

export = df[export_cols].copy()
export.to_csv(os.path.join(DAT_DIR, 'analytical_dataset.csv'), index=False)
print(f"  Exported: {len(export):,} rows × {len(export_cols)} columns")
print(f"  Path: {os.path.join(DAT_DIR, 'analytical_dataset.csv')}")


# ═══════════════════════════════════════════════════════════════════════════════
# 14. FINAL SUMMARY
# ═══════════════════════════════════════════════════════════════════════════════

summary = f"""
{'=' * 72}
 ANALYSIS COMPLETE — Urban Morphology × Carbon Intensity
{'=' * 72}

Output directory: {OUT_DIR}

MAIN FIGURES:
  Fig1  Global morphological typology map           (png, pdf)
  Fig2  Morphology–carbon intensity relationship    (png, pdf)
  Fig3  Sectoral emission decomposition             (png, pdf)
  Fig4  Temporal trajectories 1990–2020             (png, pdf)
  Fig5  Decarbonisation feasibility typology         (png, pdf)
  Fig6  Policy summary heatmap                       (png, pdf)

EXTENDED DATA FIGURES:
  ED_Fig1  Cluster validation (silhouette + BIC)
  ED_Fig2  Quantile regression coefficients

TABLES:
  Table1  Archetype summary statistics
  Table2  OLS baseline regression
  Table3  Sectoral regression diagnostics
  Table4  Feasibility quadrant profiles
  Table5  Policy summary (all archetypes)
  ED_Table1  Sectoral CO₂ shares
  ED_Table2  Quantile regression coefficients
  ED_Table3  Panel data summary
  ED_Table4  Threshold sensitivity analysis
  ED_Table5  Variance Inflation Factors
  ED_Table6  Robustness check (HDI specification)

DATA:
  analytical_dataset.csv  ({len(export):,} cities × {len(export_cols)} cols)

KEY RESULTS:
  Morphological archetypes: {k_best}
  OLS R²: {ols_model.rsquared:.4f} (N = {int(ols_model.nobs):,})
  Cities analysed: {df.shape[0]:,}

{'=' * 72}
"""
print(summary)
