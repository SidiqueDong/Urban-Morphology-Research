#!/usr/bin/env python3
"""
================================================================================
Supplementary Information — Analysis Script
================================================================================
Urban Morphology Predicts Carbon Intensity Across 11,000 Global Cities
Nature Sustainability

Run AFTER: urban_morphology_carbon_analysis.py (main results script)
Reads    : analytical_dataset.csv + GHS-UCDB GeoPackage (for GHG/NOx)
Produces : Supplementary Tables ST1–ST10, Figures SF1–SF8, Data SD1

================================================================================
"""

import os, sys, warnings, itertools
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors
import seaborn as sns
from scipy import stats
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import silhouette_score
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

warnings.filterwarnings('ignore')

# --- Colab mount -------------------------------------------------------------
try:
    from google.colab import drive
    drive.mount('/content/drive')
except ImportError:
    pass

# ═══════════════════════════════════════════════════════════════════════════════
# PATHS & CONSTANTS
# ═══════════════════════════════════════════════════════════════════════════════

GPKG_PATH    = '/content/drive/MyDrive/GHS_UCDB_GLOBE_R2024A.gpkg'
MAIN_OUT     = '/content/drive/MyDrive/urban_morphology_results'
MAIN_DATA    = os.path.join(MAIN_OUT, 'data', 'analytical_dataset.csv')
SI_DIR       = os.path.join(MAIN_OUT, 'supplementary')
SI_FIG       = os.path.join(SI_DIR, 'figures')
SI_TAB       = os.path.join(SI_DIR, 'tables')
SI_DAT       = os.path.join(SI_DIR, 'data')

for d in [SI_FIG, SI_TAB, SI_DAT]:
    os.makedirs(d, exist_ok=True)

ID_COL       = 'ID_UC_G0'
INCOME_ORDER = ['Low', 'Lower Middle', 'Upper Middle', 'High']

INCOME_COLORS = {
    'Low': '#D62728', 'Lower Middle': '#FF7F0E',
    'Upper Middle': '#2CA02C', 'High': '#1F77B4',
}
SECTOR_COLORS = {
    'Energy': '#E24A33', 'Industry': '#348ABD', 'Transport': '#988ED5',
    'Residential': '#FBC15E', 'Agriculture': '#8EBA42', 'Waste': '#FFB5B8',
}
ARCHETYPE_PAL = [
    '#E63946', '#457B9D', '#2A9D8F', '#E9C46A',
    '#F4A261', '#264653', '#6A0572', '#1D3557',
]

SDG_REGIONS = [
    'Central and Southern Asia', 'Eastern and South-Eastern Asia',
    'Europe', 'Latin America and the Caribbean',
    'Northern Africa and Western Asia', 'Northern America',
    'Sub-Saharan Africa', 'Australia and New Zealand', 'Oceania',
]

INCOME_MAP = {
    'Low': 'Low', 'Low Income': 'Low', 'Low income': 'Low',
    'Lower Middle': 'Lower Middle', 'Lower Middle Income': 'Lower Middle',
    'Lower middle income': 'Lower Middle', 'Lower-middle income': 'Lower Middle',
    'Upper Middle': 'Upper Middle', 'Upper Middle Income': 'Upper Middle',
    'Upper middle income': 'Upper Middle', 'Upper-middle income': 'Upper Middle',
    'High': 'High', 'High Income': 'High', 'High income': 'High',
}

HEADER_COLS = [
    'GC_UCN_MAI_2025', 'GC_CNT_GAD_2025', 'GC_UCA_KM2_2025',
    'GC_POP_TOT_2025', 'GC_DEV_WIG_2025', 'GC_DEV_USR_2025',
]

MM = 1 / 25.4
FIG_1COL = 88 * MM
FIG_2COL = 180 * MM

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 7, 'axes.titlesize': 8, 'axes.labelsize': 7,
    'xtick.labelsize': 6, 'ytick.labelsize': 6, 'legend.fontsize': 6,
    'figure.dpi': 150, 'savefig.dpi': 300, 'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.05, 'axes.linewidth': 0.5,
    'xtick.major.width': 0.5, 'ytick.major.width': 0.5,
    'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
    'lines.linewidth': 0.8, 'axes.spines.top': False,
    'axes.spines.right': False,
})


# ═══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def strip_bom(text):
    return text.replace('\ufeff', '').strip() if isinstance(text, str) else text

def load_layer(path, layer_name, keep_geometry=False):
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
    for c in sorted(df.columns, reverse=True):
        if pattern.upper() in c.upper():
            if exclude and any(e.upper() in c.upper() for e in exclude):
                continue
            return c
    return None

def to_num(df, pattern, exclude=None):
    c = find_col(df, pattern, exclude)
    if c:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    return c

def save_fig(fig, name):
    fig.savefig(os.path.join(SI_FIG, f'{name}.png'), dpi=300)
    fig.savefig(os.path.join(SI_FIG, f'{name}.pdf'))
    plt.show()
    plt.close(fig)
    print(f"    ✓ {name}.png / .pdf")

def save_table(df_t, name):
    df_t.to_csv(os.path.join(SI_TAB, f'{name}.csv'))
    print(f"    ✓ {name}.csv")

def panel_label(ax, label, x=-0.12, y=1.08):
    ax.text(x, y, label, transform=ax.transAxes,
            fontsize=9, fontweight='bold', va='top')


# ═══════════════════════════════════════════════════════════════════════════════
# 1. LOAD DATA
# ═══════════════════════════════════════════════════════════════════════════════
print("=" * 72)
print(" SI PHASE 1 — Loading data")
print("=" * 72)

# --- Load main analytical dataset --------------------------------------------
df = pd.read_csv(MAIN_DATA)
df['income_group'] = pd.Categorical(df['income_group'],
                                    categories=INCOME_ORDER, ordered=True)
arch_list = sorted(df['archetype'].dropna().unique())
arch_color = {a: ARCHETYPE_PAL[i % len(ARCHETYPE_PAL)]
              for i, a in enumerate(arch_list)}

print(f"  Analytical dataset: {len(df):,} cities × {df.shape[1]} columns")
print(f"  Archetypes: {arch_list}")

# --- Load additional variables from GeoPackage (GHG, NOx, morphology) --------
print("\n  Loading supplementary layers from GeoPackage …")

# Emissions layer (for GHG, NOx)
em_raw = load_layer(GPKG_PATH,
    'GHS_UCDB_THEME_EMISSIONS_GLOBE_R2024A')

# GHSL layer (for full morphological features)
ghsl_raw = load_layer(GPKG_PATH,
    'GHS_UCDB_THEME_GHSL_GLOBE_R2024A')

# Climate layer (for LCZ, renewable)
cl_raw = load_layer(GPKG_PATH,
    'GHS_UCDB_THEME_CLIMATE_GLOBE_R2024A')

# General characteristics (for geometry / coordinates)
gc_raw = load_layer(GPKG_PATH,
    'GHS_UCDB_THEME_GENERAL_CHARACTERISTICS_GLOBE_R2024A',
    keep_geometry=True)

# --- Harmonise ID types across all frames ------------------------------------
# Aggressively normalise: strip BOM, whitespace, convert to string
def normalise_id(series):
    return (series.astype(str)
            .str.replace('\ufeff', '', regex=False)
            .str.strip()
            .str.replace('.0', '', regex=False))  # handle float→str like "12345.0"

df[ID_COL] = normalise_id(df[ID_COL])
em_raw[ID_COL] = normalise_id(em_raw[ID_COL])
ghsl_raw[ID_COL] = normalise_id(ghsl_raw[ID_COL])
cl_raw[ID_COL] = normalise_id(cl_raw[ID_COL])
gc_raw[ID_COL] = normalise_id(gc_raw[ID_COL])

common = set(df[ID_COL]).intersection(set(em_raw[ID_COL]))
print(f"  ID overlap (df ↔ emissions): {len(common):,}")
if len(common) < 100:
    print(f"    ⚠ Low overlap! Sample df IDs: {list(df[ID_COL].head(3))}")
    print(f"    ⚠ Sample em IDs: {list(em_raw[ID_COL].head(3))}")

# --- Extract GHG and NOx per capita -----------------------------------------
ghg_pec_col = find_col(em_raw, 'EM_GHG_TOT')
nox_pec_col = find_col(em_raw, 'EM_NOX_TOT')
pop_col_em  = find_col(em_raw, 'GH_POP_TOT')

if ghg_pec_col:
    em_raw[ghg_pec_col] = pd.to_numeric(em_raw[ghg_pec_col], errors='coerce')
if nox_pec_col:
    em_raw[nox_pec_col] = pd.to_numeric(em_raw[nox_pec_col], errors='coerce')
if pop_col_em:
    em_raw[pop_col_em] = pd.to_numeric(em_raw[pop_col_em], errors='coerce')

em_merge = em_raw[[ID_COL]].copy()
em_merge = em_merge.loc[:, ~em_merge.columns.duplicated()]
if ghg_pec_col and pop_col_em:
    em_merge['ghg_pc'] = em_raw[ghg_pec_col] / em_raw[pop_col_em].replace(0, np.nan)
if nox_pec_col and pop_col_em:
    em_merge['nox_pc'] = em_raw[nox_pec_col] / em_raw[pop_col_em].replace(0, np.nan)

# NOx total for sectoral analysis
for code in ['ENE', 'IND', 'TRA', 'RES']:
    c = find_col(em_raw, f'EM_NOX_{code}')
    if c:
        em_raw[c] = pd.to_numeric(em_raw[c], errors='coerce')
        em_merge[f'nox_{code.lower()}'] = em_raw[c]

df = df.merge(em_merge, on=ID_COL, how='left')

# Defensive: create columns with NaN if merge produced nothing
for col in ['ghg_pc', 'nox_pc']:
    if col not in df.columns:
        df[col] = np.nan
        print(f"  ⚠ {col} not created — column set to NaN")

# Log transforms for alternative DVs (safe with missing data)
df['ln_ghg_pc'] = np.log(df['ghg_pc'].replace(0, np.nan))
df['ln_nox_pc'] = np.log(df['nox_pc'].replace(0, np.nan))

print(f"  GHG per capita valid: {df['ghg_pc'].notna().sum():,}")
print(f"  NOx per capita valid: {df['nox_pc'].notna().sum():,}")

# --- Extract full morphological feature set for correlation matrix -----------
btype_codes = ['P11', 'P12', 'P13', 'P21', 'P22', 'P23']
btype_labels = ['Enc. low-rise', 'Enc. mid-rise', 'Enc. high-rise',
                'Ltwt. low-rise', 'Ltwt. mid-rise', 'Ltwt. high-rise']

morph_merge = ghsl_raw[[ID_COL]].copy()
# Ensure single ID column
morph_merge = morph_merge.loc[:, ~morph_merge.columns.duplicated()]

for pat, name in [('GH_BUH_AVG', 'bh_avg'), ('GH_BUH_MAX', 'bh_max'),
                   ('GH_BUH_STD', 'bh_std'), ('GH_BPC_TOT', 'bpc_tot'),
                   ('GH_BPC_RES', 'bpc_res'), ('GH_BPC_NRE', 'bpc_nre')]:
    c = find_col(ghsl_raw, pat)
    if c:
        morph_merge[name] = pd.to_numeric(ghsl_raw[c], errors='coerce')

for code, label in zip(btype_codes, btype_labels):
    c = find_col(ghsl_raw, f'GH_BUT_{code}')
    if c:
        morph_merge[label] = pd.to_numeric(ghsl_raw[c], errors='coerce')

# Merge — skip columns already in df to avoid duplicates
existing = set(df.columns) - {ID_COL}
new_cols = [c for c in morph_merge.columns if c not in existing and c != ID_COL]
if new_cols:
    df = df.merge(morph_merge[[ID_COL] + new_cols], on=ID_COL, how='left')
print(f"  Morphology merge: added {len(new_cols)} new columns")

# --- Extract LCZ shares for correlation -------------------------------------
lcz_merge = cl_raw[[ID_COL]].copy()
lcz_merge = lcz_merge.loc[:, ~lcz_merge.columns.duplicated()]
lcz_names = {}
lcz_class_labels = {
    1: 'Compact high-rise', 2: 'Compact mid-rise', 3: 'Compact low-rise',
    4: 'Open high-rise', 5: 'Open mid-rise', 6: 'Open low-rise',
    7: 'Lightweight low-rise', 8: 'Large low-rise', 9: 'Sparsely built',
    10: 'Heavy industry', 11: 'Dense trees', 12: 'Scattered trees',
    13: 'Bush/scrub', 14: 'Low plants', 15: 'Bare rock/paved',
    16: 'Bare soil/sand', 17: 'Water',
}
for i in range(1, 18):
    c = find_col(cl_raw, f'CL_LCZ_A{i:02d}')
    if c:
        short = f'LCZ {i}'
        lcz_merge[short] = pd.to_numeric(cl_raw[c], errors='coerce')
        lcz_names[short] = lcz_class_labels.get(i, f'LCZ {i}')

# Merge — skip columns already in df
existing_lcz = set(df.columns) - {ID_COL}
new_lcz = [c for c in lcz_merge.columns if c not in existing_lcz and c != ID_COL]
if new_lcz:
    df = df.merge(lcz_merge[[ID_COL] + new_lcz], on=ID_COL, how='left')
print(f"  LCZ merge: added {len(new_lcz)} new columns")

# --- Coordinates from gc geometry --------------------------------------------
n_existing = df['_lat'].notna().sum() if '_lat' in df.columns else 0
print(f"  Coordinates from analytical_dataset.csv: {n_existing:,} valid")

if n_existing < 100:
    print("  Attempting extraction from gc geometry …")
    if hasattr(gc_raw, 'geometry') and gc_raw.geometry is not None:
        try:
            # Reproject to WGS84 if needed
            gc_for_coords = gc_raw
            if gc_raw.crs is not None and not gc_raw.crs.is_geographic:
                print(f"  Reprojecting from {gc_raw.crs} to EPSG:4326 …")
                gc_for_coords = gc_raw.to_crs(epsg=4326)

            _cents = gc_for_coords.geometry.centroid
            gc_lat = _cents.y.values.copy()
            gc_lon = _cents.x.values.copy()

            # Sanity check
            if np.nanmax(np.abs(gc_lat)) > 90:
                print("  ⚠ Still in projected CRS — forcing reproject")
                gc_for_coords = gc_raw.to_crs(epsg=4326)
                gc_lat = gc_for_coords.geometry.centroid.y.values.copy()
                gc_lon = gc_for_coords.geometry.centroid.x.values.copy()

            gc_ids_raw = gc_for_coords.iloc[:, 0].values
            gc_ids = [str(x).replace('\ufeff','').strip().replace('.0','')
                      for x in gc_ids_raw]

            coord_dict = {}
            for gid, lat, lon in zip(gc_ids, gc_lat, gc_lon):
                if np.isfinite(lat) and np.isfinite(lon):
                    coord_dict[gid] = (lat, lon)

            print(f"  Coord dict size: {len(coord_dict):,}")
            print(f"  Lat range: {min(v[0] for v in coord_dict.values()):.2f} to "
                  f"{max(v[0] for v in coord_dict.values()):.2f}")
            print(f"  Sample IDs in dict: {list(coord_dict.keys())[:3]}")
            print(f"  Sample IDs in df: {list(df[ID_COL].head(3))}")

            df['_lat'] = df[ID_COL].map(lambda x: coord_dict.get(x, (np.nan,))[0])
            df['_lon'] = df[ID_COL].map(
                lambda x: coord_dict.get(x, (np.nan, np.nan))[1])
            print(f"  After lookup: {df['_lat'].notna().sum():,} cities with coords")
        except Exception as e:
            print(f"  ⚠ Coordinate extraction failed: {e}")
            df['_lat'] = np.nan
            df['_lon'] = np.nan
    else:
        df['_lat'] = np.nan
        df['_lon'] = np.nan
        print("  ⚠ No geometry available")
else:
    print(f"  Using existing coordinates: {n_existing:,} cities")

print(f"\n  Final SI dataset: {len(df):,} cities × {df.shape[1]} columns")

# ═══════════════════════════════════════════════════════════════════════════════
# 2. SUPPLEMENTARY TABLES
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 72)
print(" SI PHASE 2 — Supplementary Tables")
print("=" * 72)

# ── ST1: Full cluster centroid statistics ─────────────────────────────────────
print("\n  ST1: Full cluster centroid statistics")

# Identify numeric columns available for centroid summary
morph_cols = [c for c in ['bh_avg', 'bh_max', 'bh_std', 'bpc_tot', 'bpc_res',
                           'bpc_nre'] + btype_labels
              if c in df.columns]

st1_rows = []
for arch in arch_list:
    s = df[df['archetype'] == arch]
    row = {'Archetype': arch, 'N': len(s)}
    for col in morph_cols:
        row[f'{col} (median)'] = s[col].median()
        row[f'{col} (IQR_lo)'] = s[col].quantile(0.25)
        row[f'{col} (IQR_hi)'] = s[col].quantile(0.75)
    # Add LCZ top-3 shares
    lcz_cols_avail = [c for c in df.columns if c.startswith('LCZ ')]
    if lcz_cols_avail:
        medians = s[lcz_cols_avail].median().sort_values(ascending=False)
        for rank, (lcz, val) in enumerate(medians.head(3).items()):
            row[f'Top LCZ {rank+1}'] = f'{lcz} ({val:.1f}%)'
    st1_rows.append(row)

st1 = pd.DataFrame(st1_rows).set_index('Archetype')
save_table(st1, 'ST1_full_centroid_statistics')


# ── ST2: Morphological feature correlation matrix ─────────────────────────────
print("  ST2: Morphological feature correlation matrix")

corr_cols = [c for c in morph_cols if c in df.columns and df[c].notna().sum() > 100]
if corr_cols:
    st2 = df[corr_cols].corr(method='spearman').round(3)
    save_table(st2, 'ST2_morphological_correlations')

# ── ST3: Robustness — GHG as dependent variable ──────────────────────────────
print("  ST3: Robustness — GHG per capita")


def run_ols(df_in, y_col, label):
    """Run the baseline OLS specification and return results DataFrame."""
    rd = df_in.dropna(subset=[y_col, 'ln_gdp_pc', 'ln_pop', 'archetype']).copy()

    if len(rd) < 50:
        print(f"    {label}: ⚠ Only {len(rd)} valid obs — skipping")
        return None, None

    # Temperature control
    temp_col = [c for c in rd.columns if 'CL_B01' in str(c).upper() or c == 'temp']
    if temp_col:
        rd['_temp'] = pd.to_numeric(rd[temp_col[0]], errors='coerce')
        rd.dropna(subset=['_temp'], inplace=True)

    if len(rd) < 50:
        print(f"    {label}: ⚠ Only {len(rd)} valid obs after temp filter — skipping")
        return None, None

    arch_dum = pd.get_dummies(rd['archetype'], prefix='arch', drop_first=True).astype(int)
    reg_dum = pd.get_dummies(rd['sdg_region'], prefix='reg', drop_first=True).astype(int)

    controls = ['ln_gdp_pc', 'ln_pop']
    if '_temp' in rd.columns:
        controls.append('_temp')

    X = pd.concat([rd[controls].reset_index(drop=True),
                    arch_dum.reset_index(drop=True),
                    reg_dum.reset_index(drop=True)], axis=1)
    X.index = rd.index
    X = sm.add_constant(X)
    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors='coerce')
    X = X.dropna()
    y = rd.loc[X.index, y_col].astype(float)
    mask = y.notna()
    X, y = X.loc[mask], y.loc[mask]

    if len(y) < 50:
        print(f"    {label}: ⚠ Only {len(y)} valid obs for OLS — skipping")
        return None, None

    model = sm.OLS(y, X).fit(cov_type='HC3')
    print(f"    {label}: R²={model.rsquared:.4f}, N={int(model.nobs):,}")

    res = pd.DataFrame({
        'Coef.': model.params, 'SE': model.bse,
        't': model.tvalues, 'p': model.pvalues,
        'CI_lo': model.conf_int()[0], 'CI_hi': model.conf_int()[1],
    })
    res['Model'] = label
    return res, model


st3_ghg, model_ghg = run_ols(df, 'ln_ghg_pc', 'GHG per capita')
if st3_ghg is not None:
    save_table(st3_ghg, 'ST3_robustness_GHG')


# ── ST4: Robustness — NOx as dependent variable ──────────────────────────────
print("  ST4: Robustness — NOx per capita")

st4_nox, model_nox = run_ols(df, 'ln_nox_pc', 'NOx per capita')
if st4_nox is not None:
    save_table(st4_nox, 'ST4_robustness_NOx')


# ── ST5: Comparison of coefficients across DVs ───────────────────────────────
print("  ST5: Coefficient comparison (CO₂ vs GHG vs NOx)")

st5_co2, model_co2 = run_ols(df, 'ln_co2_pc', 'CO2 per capita')

# Only build comparison if at least CO2 worked
if st5_co2 is not None:
    arch_vars_ghg = [c for c in st5_co2.index if c.startswith('arch_')]
    comparison_rows = []
    models_to_compare = [('CO2', st5_co2)]
    if st3_ghg is not None:
        models_to_compare.append(('GHG', st3_ghg))
    if st4_nox is not None:
        models_to_compare.append(('NOx', st4_nox))

    for var in arch_vars_ghg:
        label = var.replace('arch_', '').replace('_', ' ')
        row = {'Variable': label}
        for name, res_df in models_to_compare:
            if var in res_df.index:
                row[f'{name}_coef'] = res_df.loc[var, 'Coef.']
                row[f'{name}_se'] = res_df.loc[var, 'SE']
                row[f'{name}_p'] = res_df.loc[var, 'p']
        comparison_rows.append(row)

    st5 = pd.DataFrame(comparison_rows).set_index('Variable')
    save_table(st5, 'ST5_coefficient_comparison')
else:
    print("    ⚠ CO₂ regression failed — skipping ST5")


# ── ST6: Subgroup analysis by SDG region ──────────────────────────────────────
print("  ST6: Subgroup analysis by SDG region")

st6_rows = []
for region in sorted(df['sdg_region'].dropna().unique()):
    rd = df[df['sdg_region'] == region]
    n = len(rd)
    if n < 50:
        continue
    try:
        sub_res, sub_mod = run_ols(rd, 'ln_co2_pc', region)
        if sub_res is None or sub_mod is None:
            continue
        arch_vars_sub = [c for c in sub_res.index if c.startswith('arch_')]
        row = {
            'Region': region, 'N': n,
            'R²': sub_mod.rsquared,
            'Adj R²': sub_mod.rsquared_adj,
        }
        # Joint F-test for archetype significance
        try:
            f_test = sub_mod.f_test(' = '.join([f'{v} = 0' for v in arch_vars_sub])
                                    if len(arch_vars_sub) > 1
                                    else f'{arch_vars_sub[0]} = 0')
            row['Arch F-stat'] = float(f_test.fvalue)
            row['Arch p'] = float(f_test.pvalue)
        except Exception:
            row['Arch F-stat'] = np.nan
            row['Arch p'] = np.nan
        st6_rows.append(row)
    except Exception as e:
        print(f"    ⚠ {region}: {e}")

if st6_rows:
    st6 = pd.DataFrame(st6_rows).set_index('Region')
    save_table(st6, 'ST6_subgroup_by_region')
else:
    print("    ⚠ No regions had sufficient data for ST6")


# ── ST7: Archetype summary by SDG region ─────────────────────────────────────
print("  ST7: Archetype distribution × SDG region")

st7 = pd.crosstab(df['sdg_region'], df['archetype'])
st7['Total'] = st7.sum(axis=1)
st7_pct = pd.crosstab(df['sdg_region'], df['archetype'], normalize='index').round(3) * 100
st7_pct.columns = [f'{c} (%)' for c in st7_pct.columns]
st7_full = pd.concat([st7, st7_pct], axis=1)
save_table(st7_full, 'ST7_archetype_by_region')


# ── ST8: VIF for all model variables ─────────────────────────────────────────
print("  ST8: Variance Inflation Factors (full model)")

try:
    rd = df.dropna(subset=['ln_co2_pc', 'ln_gdp_pc', 'ln_pop', 'archetype']).copy()
    arch_dum = pd.get_dummies(rd['archetype'], prefix='arch', drop_first=True).astype(int)
    vif_cols = ['ln_gdp_pc', 'ln_pop']
    temp_c = [c for c in rd.columns if 'CL_B01' in str(c).upper()]
    if temp_c:
        rd['_t'] = pd.to_numeric(rd[temp_c[0]], errors='coerce')
        vif_cols.append('_t')

    vif_X = pd.concat([rd[vif_cols].reset_index(drop=True),
                        arch_dum.reset_index(drop=True)], axis=1)
    for col in vif_X.columns:
        vif_X[col] = pd.to_numeric(vif_X[col], errors='coerce')
    vif_X = vif_X.dropna()

    vif_vals = [variance_inflation_factor(vif_X.values, i) for i in range(vif_X.shape[1])]
    st8 = pd.DataFrame({'Variable': vif_X.columns, 'VIF': vif_vals})
    st8 = st8.sort_values('VIF', ascending=False)
    save_table(st8, 'ST8_VIF')
    print(f"    Max VIF: {st8['VIF'].max():.1f}")
except Exception as e:
    print(f"    ⚠ VIF failed: {e}")


# ── ST9: Pairwise archetype emission tests ───────────────────────────────────
print("  ST9: Pairwise Kruskal-Wallis & Dunn tests")

from itertools import combinations

co2_col = [c for c in df.columns if 'co2_pec' in c.lower() or 'EM_CO2_PEC' in c.upper()]
if not co2_col:
    co2_col = ['ln_co2_pc']
else:
    co2_col = co2_col[:1]

test_col = co2_col[0] if co2_col else 'ln_co2_pc'
groups = [df[df['archetype'] == a][test_col].dropna() for a in arch_list]
valid_groups = [(a, g) for a, g in zip(arch_list, groups) if len(g) >= 10]

if len(valid_groups) >= 2:
    kw_stat, kw_p = stats.kruskal(*[g for _, g in valid_groups])
    print(f"    Kruskal-Wallis: H={kw_stat:.2f}, p={kw_p:.2e}")

    dunn_rows = []
    for (a1, g1), (a2, g2) in combinations(valid_groups, 2):
        u_stat, u_p = stats.mannwhitneyu(g1, g2, alternative='two-sided')
        cohens_d = (g1.mean() - g2.mean()) / np.sqrt((g1.var() + g2.var()) / 2)
        dunn_rows.append({
            'Group 1': a1, 'Group 2': a2,
            'U': u_stat, 'p': u_p,
            'Cohen d': round(cohens_d, 3),
            'Significant (α=0.05)': u_p < 0.05,
        })

    st9 = pd.DataFrame(dunn_rows)
    # Bonferroni correction
    n_tests = len(st9)
    st9['p_bonferroni'] = (st9['p'] * n_tests).clip(upper=1.0)
    st9['Sig. (Bonferroni)'] = st9['p_bonferroni'] < 0.05
    save_table(st9, 'ST9_pairwise_tests')


# ── ST10: Descriptive statistics for all variables ───────────────────────────
print("  ST10: Descriptive statistics (full sample + by income)")

desc_cols = [c for c in ['bh_avg', 'bh_max', 'bh_std', 'bpc_tot', 'bpc_res',
                          'pop_density', 'ln_co2_pc', 'ln_gdp_pc',
                          'ghg_pc', 'nox_pc', 're_index']
             if c in df.columns]

# Full sample
full_desc = df[desc_cols].describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9]).T
full_desc['skewness'] = df[desc_cols].skew()
full_desc['kurtosis'] = df[desc_cols].kurtosis()
full_desc.columns = [f'Full_{c}' for c in full_desc.columns]

# By income
income_descs = []
for inc in INCOME_ORDER:
    sub = df[df['income_group'] == inc][desc_cols]
    d = sub.describe().T[['mean', '50%', 'std']].round(3)
    d.columns = [f'{inc}_{c}' for c in d.columns]
    income_descs.append(d)

st10 = pd.concat([full_desc] + income_descs, axis=1).round(4)
save_table(st10, 'ST10_descriptive_statistics')

# ═══════════════════════════════════════════════════════════════════════════════
# 3. SUPPLEMENTARY FIGURES
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 72)
print(" SI PHASE 3 — Supplementary Figures")
print("=" * 72)


# ── SF1: Global per capita CO₂ map ───────────────────────────────────────────
print("\n  SF1: Global per capita CO₂ map")

if '_lat' in df.columns and '_lon' in df.columns:
    fig, ax = plt.subplots(figsize=(FIG_2COL, FIG_2COL * 0.5))

    try:
        world = gpd.read_file(gpd.datasets.get_path('naturalearth_lowres'))
        world.plot(ax=ax, color='#FAFAFA', edgecolor='#CCCCCC', lw=0.2)
    except Exception:
        pass

    co2_col = [c for c in df.columns
               if 'co2_pec' in c.lower() or 'EM_CO2_PEC' in c.upper()]
    co2_map_col = co2_col[0] if co2_col else 'ln_co2_pc'
    plot_df = df.dropna(subset=['_lat', '_lon', co2_map_col]).copy()
    plot_df['_val'] = pd.to_numeric(plot_df[co2_map_col], errors='coerce')
    plot_df = plot_df.dropna(subset=['_val'])
    # Clip extremes
    vmin, vmax = plot_df['_val'].quantile(0.02), plot_df['_val'].quantile(0.98)
    plot_df['_val'] = plot_df['_val'].clip(vmin, vmax)

    sc = ax.scatter(plot_df['_lon'], plot_df['_lat'],
                    c=plot_df['_val'], s=1.5, alpha=0.6,
                    cmap='YlOrRd', vmin=vmin, vmax=vmax,
                    rasterized=True, linewidths=0)
    cb = plt.colorbar(sc, ax=ax, shrink=0.5, pad=0.02)
    cb.set_label('CO₂ per capita (t)', fontsize=6)
    cb.ax.tick_params(labelsize=5)
    ax.set(xlim=(-180, 180), ylim=(-60, 85), xlabel='', ylabel='')
    ax.set_facecolor('#E8F0FE')
    ax.tick_params(labelsize=5)

    save_fig(fig, 'SF1_global_co2_map')
else:
    print("    ⚠ No coordinates — skipping SF1")


# ── SF2: Global renewable energy potential map ────────────────────────────────
print("  SF2: Global renewable energy potential map")

if '_lat' in df.columns and 're_index' in df.columns:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(FIG_2COL, FIG_2COL * 0.35))

    for ax_i, col, cmap, title in [
        (ax1, [c for c in df.columns if 'pv' in c.lower() or 'REN_PVO' in c.upper()],
         'YlOrBr', 'Solar PV output (kWh/kWp)'),
        (ax2, ['re_index'], 'viridis', 'Combined RE index'),
    ]:
        try:
            world.plot(ax=ax_i, color='#FAFAFA', edgecolor='#CCCCCC', lw=0.15)
        except Exception:
            pass

        use_col = col[0] if col else None
        if use_col and use_col in df.columns:
            pdata = df.dropna(subset=['_lat', '_lon', use_col]).copy()
            pdata['_v'] = pd.to_numeric(pdata[use_col], errors='coerce')
            pdata = pdata.dropna(subset=['_v'])
            vlo, vhi = pdata['_v'].quantile(0.02), pdata['_v'].quantile(0.98)
            sc = ax_i.scatter(pdata['_lon'], pdata['_lat'],
                              c=pdata['_v'].clip(vlo, vhi), s=1.0, alpha=0.55,
                              cmap=cmap, rasterized=True, linewidths=0)
            cb = plt.colorbar(sc, ax=ax_i, shrink=0.6, pad=0.02)
            cb.ax.tick_params(labelsize=4)

        ax_i.set(xlim=(-180, 180), ylim=(-60, 85), xlabel='', ylabel='')
        ax_i.set_facecolor('#E8F0FE')
        ax_i.set_title(title, fontsize=6)
        ax_i.tick_params(labelsize=4)

    fig.tight_layout(w_pad=1)
    save_fig(fig, 'SF2_renewable_potential_maps')
else:
    print("    ⚠ Missing data — skipping SF2")


# ── SF3: OLS residual diagnostics ─────────────────────────────────────────────
print("  SF3: OLS residual diagnostics")

try:
    fig, axes = plt.subplots(2, 2, figsize=(FIG_2COL, FIG_2COL * 0.65))

    resid = model_co2.resid
    fitted = model_co2.fittedvalues

    # a) Residuals vs fitted
    ax = axes[0, 0]
    ax.scatter(fitted, resid, s=0.3, alpha=0.15, color='#2E75B6', rasterized=True)
    ax.axhline(0, color='k', lw=0.5)
    lowess = sm.nonparametric.lowess(resid, fitted, frac=0.1)
    ax.plot(lowess[:, 0], lowess[:, 1], color='#E07B39', lw=1)
    ax.set(xlabel='Fitted values', ylabel='Residuals')
    panel_label(ax, 'a')

    # b) Q-Q plot
    ax = axes[0, 1]
    sm.qqplot(resid, line='45', ax=ax, markersize=0.5, alpha=0.2,
              markerfacecolor='#2E75B6', markeredgecolor='none')
    ax.set(xlabel='Theoretical quantiles', ylabel='Sample quantiles')
    ax.get_lines()[0].set_color('#E07B39')
    panel_label(ax, 'b')

    # c) Histogram of residuals
    ax = axes[1, 0]
    ax.hist(resid, bins=80, color='#2E75B6', alpha=0.7, edgecolor='none', density=True)
    xr = np.linspace(resid.min(), resid.max(), 200)
    ax.plot(xr, stats.norm.pdf(xr, resid.mean(), resid.std()),
            color='#E07B39', lw=1, label='Normal fit')
    ax.set(xlabel='Residuals', ylabel='Density')
    ax.legend(fontsize=5)
    sw_stat, sw_p = stats.shapiro(resid.sample(min(5000, len(resid)), random_state=42))
    ax.text(0.95, 0.95, f'Shapiro-Wilk\nW={sw_stat:.4f}\np={sw_p:.2e}',
            transform=ax.transAxes, fontsize=5, ha='right', va='top',
            bbox=dict(boxstyle='round', fc='w', alpha=0.8, ec='none'))
    panel_label(ax, 'c')

    # d) Scale-location
    ax = axes[1, 1]
    std_resid = np.sqrt(np.abs(resid / resid.std()))
    ax.scatter(fitted, std_resid, s=0.3, alpha=0.15, color='#2E75B6', rasterized=True)
    lowess2 = sm.nonparametric.lowess(std_resid, fitted, frac=0.1)
    ax.plot(lowess2[:, 0], lowess2[:, 1], color='#E07B39', lw=1)
    ax.set(xlabel='Fitted values', ylabel='√|Standardised residuals|')
    panel_label(ax, 'd')

    fig.tight_layout(h_pad=2, w_pad=2)
    save_fig(fig, 'SF3_residual_diagnostics')

except Exception as e:
    print(f"    ⚠ Residual diagnostics failed: {e}")


# ── SF4: Morphological feature correlation heatmap ────────────────────────────
print("  SF4: Morphological feature correlation heatmap")

corr_all = [c for c in morph_cols + list(lcz_names.keys())
            if c in df.columns and df[c].notna().sum() > 100]

if len(corr_all) >= 4:
    corr_matrix = df[corr_all].corr(method='spearman')

    fig, ax = plt.subplots(figsize=(FIG_2COL * 0.85, FIG_2COL * 0.7))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
    sns.heatmap(corr_matrix, mask=mask, cmap='RdBu_r', center=0,
                vmin=-1, vmax=1, linewidths=0.3, linecolor='white',
                ax=ax, cbar_kws={'shrink': 0.6, 'label': 'Spearman ρ'},
                annot=False, square=True)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right', fontsize=4)
    ax.set_yticklabels(ax.get_yticklabels(), fontsize=4)

    save_fig(fig, 'SF4_morphological_correlation')


# ── SF5: Heterogeneity — coefficient by SDG region ───────────────────────────
print("  SF5: Heterogeneity across SDG regions")

region_coefs = []
for region in sorted(df['sdg_region'].dropna().unique()):
    rd = df[df['sdg_region'] == region]
    if len(rd) < 80:
        continue
    try:
        res, mod = run_ols(rd, 'ln_co2_pc', region)
        if res is None:
            continue
        arch_v = [c for c in res.index if c.startswith('arch_')]
        for v in arch_v:
            region_coefs.append({
                'Region': region,
                'Variable': v.replace('arch_', '').replace('_', ' '),
                'Coef': res.loc[v, 'Coef.'],
                'CI_lo': res.loc[v, 'CI_lo'],
                'CI_hi': res.loc[v, 'CI_hi'],
                'p': res.loc[v, 'p'],
            })
    except Exception:
        pass

if region_coefs:
    rc_df = pd.DataFrame(region_coefs)
    unique_vars = rc_df['Variable'].unique()
    n_vars = len(unique_vars)
    ncols = min(3, n_vars)
    nrows = int(np.ceil(n_vars / ncols))

    fig, axes = plt.subplots(nrows, ncols,
                              figsize=(FIG_2COL, FIG_1COL * 0.6 * nrows),
                              squeeze=False)

    for idx, var in enumerate(unique_vars):
        r, c = divmod(idx, ncols)
        ax = axes[r][c]
        sub = rc_df[rc_df['Variable'] == var].sort_values('Coef')
        y_pos = np.arange(len(sub))
        colors = ['#D62728' if p < 0.05 else '#AAAAAA' for p in sub['p']]
        ax.barh(y_pos, sub['Coef'],
                xerr=[sub['Coef'] - sub['CI_lo'], sub['CI_hi'] - sub['Coef']],
                color=colors, alpha=0.7, height=0.6,
                capsize=1.5, ecolor='#555', error_kw={'lw': 0.5})
        ax.axvline(0, color='k', lw=0.5)
        ax.set_yticks(y_pos)
        # Shorten long region names
        short_names = [r[:20] + '…' if len(r) > 22 else r
                       for r in sub['Region']]
        ax.set_yticklabels(short_names, fontsize=4)
        ax.set_title(var, fontsize=6)
        ax.set_xlabel('Coefficient', fontsize=5)

    for idx in range(n_vars, nrows * ncols):
        r, c = divmod(idx, ncols)
        axes[r][c].set_visible(False)

    fig.tight_layout(h_pad=2, w_pad=2)
    save_fig(fig, 'SF5_heterogeneity_by_region')

    save_table(rc_df, 'ST6b_region_coefficients')


# ── SF6: GHG & NOx coefficient comparison ────────────────────────────────────
print("  SF6: Robustness — CO₂ vs GHG vs NOx coefficients")

arch_vars_comp = [c for c in st5_co2.index if c.startswith('arch_')] if st5_co2 is not None else []
if arch_vars_comp:
    fig, ax = plt.subplots(figsize=(FIG_1COL * 1.3, FIG_1COL * 0.8))

    labels = [v.replace('arch_', '').replace('_', ' ') for v in arch_vars_comp]
    y_pos = np.arange(len(labels))
    offsets = [-0.2, 0, 0.2]
    model_results = [('CO₂', st5_co2, '#1B3A5C')]
    if st3_ghg is not None:
        model_results.append(('GHG', st3_ghg, '#2E75B6'))
    if st4_nox is not None:
        model_results.append(('NOx', st4_nox, '#E07B39'))

    # Adjust offsets for number of models
    n_models = len(model_results)
    if n_models == 1:
        offsets = [0]
    elif n_models == 2:
        offsets = [-0.12, 0.12]
    else:
        offsets = [-0.2, 0, 0.2]

    for (name, res_df, color), offset in zip(model_results, offsets):
        coefs, errs_lo, errs_hi = [], [], []
        for v in arch_vars_comp:
            if v in res_df.index:
                coefs.append(res_df.loc[v, 'Coef.'])
                errs_lo.append(res_df.loc[v, 'Coef.'] - res_df.loc[v, 'CI_lo'])
                errs_hi.append(res_df.loc[v, 'CI_hi'] - res_df.loc[v, 'Coef.'])
            else:
                coefs.append(np.nan)
                errs_lo.append(0)
                errs_hi.append(0)

        ax.barh(y_pos + offset, coefs, xerr=[errs_lo, errs_hi],
                height=0.18, color=color, alpha=0.75,
                capsize=1.5, ecolor='#555', error_kw={'lw': 0.4},
                label=name)

    ax.axvline(0, color='k', lw=0.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=5)
    ax.set_xlabel('Coefficient (95% CI)')
    ax.legend(fontsize=6, frameon=True, edgecolor='none')

    save_fig(fig, 'SF6_robustness_coefficient_comparison')


# ── SF7: Income-stratified morphology–emission scatter ────────────────────────
print("  SF7: Income-stratified scatter (height vs CO₂)")

co2_col_name = [c for c in df.columns
                if 'co2_pec' in c.lower() or 'EM_CO2_PEC' in c.upper()]
bh_col_name = 'bh_avg'

if co2_col_name and bh_col_name in df.columns:
    co2_use = co2_col_name[0]

    fig, axes = plt.subplots(1, 4, figsize=(FIG_2COL, FIG_1COL * 0.65),
                              sharey=True)

    for i, inc in enumerate(INCOME_ORDER):
        ax = axes[i]
        sub = df[df['income_group'] == inc].dropna(subset=[bh_col_name, co2_use])
        sub_co2 = pd.to_numeric(sub[co2_use], errors='coerce')
        sub_bh = pd.to_numeric(sub[bh_col_name], errors='coerce')
        valid = sub_co2.notna() & sub_bh.notna() & (sub_co2 > 0)

        ax.scatter(sub_bh[valid], np.log(sub_co2[valid]),
                   s=1.0, alpha=0.3, color=INCOME_COLORS[inc],
                   rasterized=True, linewidths=0)

        # Fit line
        if valid.sum() > 30:
            sl, ic, r, pv, se = stats.linregress(sub_bh[valid], np.log(sub_co2[valid]))
            xr = np.linspace(sub_bh[valid].quantile(0.05),
                             sub_bh[valid].quantile(0.95), 50)
            ax.plot(xr, ic + sl * xr, color='k', lw=0.8)
            ax.text(0.05, 0.95, f'r = {r:.2f}\nN = {valid.sum():,}',
                    transform=ax.transAxes, fontsize=5, va='top',
                    bbox=dict(fc='w', alpha=0.8, ec='none', boxstyle='round'))

        ax.set_xlabel('Mean building height (m)')
        if i == 0:
            ax.set_ylabel('ln(CO₂ per capita)')
        ax.set_title(inc, fontsize=7, color=INCOME_COLORS[inc])

    fig.tight_layout(w_pad=1)
    save_fig(fig, 'SF7_income_stratified_scatter')


# ── SF8: Archetype stability — bootstrap Jaccard ─────────────────────────────
print("  SF8: Cluster stability (bootstrap Jaccard)")

# Reconstruct clustering features from available columns
clust_feats = [c for c in ['bh_avg', 'bh_max', 'bh_std', 'bpc_tot', 'bpc_res',
                            'bpc_nre'] + btype_labels
               if c in df.columns]

if len(clust_feats) >= 4:
    clust_df = df.dropna(subset=clust_feats).copy()
    X_clust = StandardScaler().fit_transform(clust_df[clust_feats].values)
    n_clusters = len(arch_list)

    # Bootstrap: 200 iterations (lighter than 1000 for runtime)
    n_boot = 200
    n_samples = len(X_clust)
    km_ref = KMeans(n_clusters=n_clusters, n_init=20, random_state=42)
    ref_labels = km_ref.fit_predict(X_clust)

    jaccard_scores = {a: [] for a in range(n_clusters)}

    for b in range(n_boot):
        idx = np.random.choice(n_samples, size=n_samples, replace=True)
        X_boot = X_clust[idx]
        boot_labels_raw = KMeans(n_clusters=n_clusters, n_init=10,
                                  random_state=b).fit_predict(X_boot)

        # Map bootstrap clusters to reference via max overlap
        ref_sub = ref_labels[idx]
        mapping = {}
        for bc in range(n_clusters):
            overlaps = {}
            boot_mask = boot_labels_raw == bc
            for rc in range(n_clusters):
                ref_mask = ref_sub == rc
                intersection = (boot_mask & ref_mask).sum()
                union = (boot_mask | ref_mask).sum()
                overlaps[rc] = intersection / max(union, 1)
            mapping[bc] = max(overlaps, key=overlaps.get)

        boot_labels = np.array([mapping.get(l, l) for l in boot_labels_raw])

        for c in range(n_clusters):
            ref_set = set(np.where(ref_sub == c)[0])
            boot_set = set(np.where(boot_labels == c)[0])
            inter = len(ref_set & boot_set)
            union = len(ref_set | boot_set)
            jaccard_scores[c].append(inter / max(union, 1))

    # Plot
    fig, ax = plt.subplots(figsize=(FIG_1COL * 1.2, FIG_1COL * 0.7))
    positions = np.arange(n_clusters)
    bp_data = [jaccard_scores[c] for c in range(n_clusters)]
    bp = ax.boxplot(bp_data, positions=positions, widths=0.5,
                     patch_artist=True, showfliers=False)
    for patch, color in zip(bp['boxes'],
                             [ARCHETYPE_PAL[i % len(ARCHETYPE_PAL)]
                              for i in range(n_clusters)]):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)

    ax.axhline(0.75, color='#2CA02C', ls='--', lw=0.6, alpha=0.6,
               label='Stable threshold (0.75)')
    ax.axhline(0.60, color='#D62728', ls='--', lw=0.6, alpha=0.6,
               label='Minimum threshold (0.60)')
    ax.set_xticks(positions)
    ax.set_xticklabels(arch_list, fontsize=5, rotation=25, ha='right')
    ax.set(ylabel='Jaccard similarity', ylim=(0, 1.05))
    ax.legend(fontsize=5, frameon=True, edgecolor='none')

    save_fig(fig, 'SF8_cluster_stability_jaccard')

    # Save stats
    stability_stats = pd.DataFrame({
        'Archetype': arch_list[:n_clusters],
        'Mean Jaccard': [np.mean(jaccard_scores[c]) for c in range(n_clusters)],
        'SD Jaccard': [np.std(jaccard_scores[c]) for c in range(n_clusters)],
        'Min Jaccard': [np.min(jaccard_scores[c]) for c in range(n_clusters)],
    })
    save_table(stability_stats, 'ST1b_cluster_stability')
else:
    print("    ⚠ Insufficient features for bootstrap — skipping SF8")

# ═══════════════════════════════════════════════════════════════════════════════
# 4. SUPPLEMENTARY DATA
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 72)
print(" SI PHASE 4 — Supplementary Data (SD1)")
print("=" * 72)

# --- SD1: Full city-level replication dataset --------------------------------

# Assemble comprehensive export
sd1_cols = [ID_COL]

# City identifiers
for c in df.columns:
    if 'UCN_MAI' in c.upper():
        sd1_cols.append(c)
        break
for c in df.columns:
    if 'CNT_GAD' in c.upper():
        sd1_cols.append(c)
        break

# Core classifications
sd1_cols += ['income_group', 'sdg_region', 'archetype', 'cluster']

# Coordinates
if '_lat' in df.columns:
    sd1_cols += ['_lat', '_lon']

# Morphological features
for c in ['bh_avg', 'bh_max', 'bh_std', 'bpc_tot', 'bpc_res', 'bpc_nre',
          'res_vol_ratio', 'pop_density']:
    if c in df.columns:
        sd1_cols.append(c)

# Building types
for c in btype_labels:
    if c in df.columns:
        sd1_cols.append(c)

# LCZ shares
for c in df.columns:
    if c.startswith('LCZ '):
        sd1_cols.append(c)

# Emissions
for c in df.columns:
    if any(pat in c.upper() for pat in ['EM_CO2', 'EM_GHG', 'EM_NOX', 'EM_PM2']):
        if c not in sd1_cols:
            sd1_cols.append(c)

# Derived emission variables
for c in ['ln_co2_pc', 'ln_gdp_pc', 'ln_pop', 'ghg_pc', 'nox_pc']:
    if c in df.columns:
        sd1_cols.append(c)

# Socioeconomic controls
for pat in ['SC_GDP_AVG', 'SC_SEC_HDI', 'GH_POP_TOT', 'GC_UCA_KM2']:
    for c in df.columns:
        if pat.upper() in c.upper() and c not in sd1_cols:
            sd1_cols.append(c)
            break

# Climate
for pat in ['CL_B01_CUR', 'CL_B12_CUR', 'CL_B04_CUR']:
    for c in df.columns:
        if pat.upper() in c.upper() and c not in sd1_cols:
            sd1_cols.append(c)
            break

# Renewable energy
for c in df.columns:
    if 'REN_PVO' in c.upper() or 'REN_W' in c.upper():
        if c not in sd1_cols:
            sd1_cols.append(c)
if 're_index' in df.columns:
    sd1_cols.append('re_index')

# Infrastructure
for pat in ['IN_CIS_ALL', 'IN_ROA_DEN']:
    for c in df.columns:
        if pat.upper() in c.upper() and c not in sd1_cols:
            sd1_cols.append(c)
            break

# NOx sectoral
for c in ['nox_ene', 'nox_ind', 'nox_tra', 'nox_res']:
    if c in df.columns:
        sd1_cols.append(c)

# Geography
for pat in ['GE_ELV_AVG']:
    for c in df.columns:
        if pat.upper() in c.upper() and c not in sd1_cols:
            sd1_cols.append(c)
            break

# Remove any that don't exist
sd1_cols = [c for c in sd1_cols if c in df.columns]
# Remove duplicates preserving order
seen = set()
sd1_cols_unique = []
for c in sd1_cols:
    if c not in seen:
        seen.add(c)
        sd1_cols_unique.append(c)

sd1 = df[sd1_cols_unique].copy()

# Rename columns for clarity
rename_map = {
    '_lat': 'latitude', '_lon': 'longitude',
    'bh_avg': 'building_height_mean_m',
    'bh_max': 'building_height_max_m',
    'bh_std': 'building_height_std_m',
    'bpc_tot': 'builtup_pc_total_m2',
    'bpc_res': 'builtup_pc_residential_m2',
    'bpc_nre': 'builtup_pc_nonresidential_m2',
    'pop_density': 'population_density_per_km2',
    'res_vol_ratio': 'residential_volume_ratio',
    'ln_co2_pc': 'ln_co2_per_capita',
    'ln_gdp_pc': 'ln_gdp_per_capita',
    'ln_pop': 'ln_population',
    'ghg_pc': 'ghg_per_capita_t',
    'nox_pc': 'nox_per_capita_t',
    're_index': 'renewable_potential_index',
}
sd1.rename(columns={k: v for k, v in rename_map.items() if k in sd1.columns},
           inplace=True)

# Save as CSV (main format) and compressed
sd1_path = os.path.join(SI_DAT, 'SD1_city_level_replication_dataset.csv')
sd1.to_csv(sd1_path, index=False)
print(f"  SD1: {len(sd1):,} cities × {sd1.shape[1]} columns")
print(f"  Path: {sd1_path}")

# Also save compressed version
sd1_gz_path = os.path.join(SI_DAT, 'SD1_city_level_replication_dataset.csv.gz')
sd1.to_csv(sd1_gz_path, index=False, compression='gzip')
print(f"  Compressed: {sd1_gz_path}")

# --- SD1 metadata (data dictionary) ------------------------------------------
meta_rows = []
for col in sd1.columns:
    meta_rows.append({
        'Column': col,
        'Type': str(sd1[col].dtype),
        'Non-null': sd1[col].notna().sum(),
        'Pct valid': round(sd1[col].notna().mean() * 100, 1),
        'Example': str(sd1[col].dropna().iloc[0]) if sd1[col].notna().any() else 'NaN',
    })

meta = pd.DataFrame(meta_rows)
save_table(meta, 'SD1_data_dictionary')


# ═══════════════════════════════════════════════════════════════════════════════
# 5. FINAL SUMMARY
# ═══════════════════════════════════════════════════════════════════════════════

summary = f"""
{'=' * 72}
 SUPPLEMENTARY INFORMATION — COMPLETE
{'=' * 72}

Output directory: {SI_DIR}

SUPPLEMENTARY TABLES:
  ST1   Full cluster centroid statistics (median, IQR, top LCZ)
  ST1b  Cluster stability (bootstrap Jaccard indices)
  ST2   Morphological feature correlation matrix (Spearman)
  ST3   Robustness — GHG per capita regression
  ST4   Robustness — NOx per capita regression
  ST5   Coefficient comparison (CO₂ vs GHG vs NOx)
  ST6   Subgroup analysis by SDG region (R², F-test)
  ST6b  Regional archetype coefficients (full detail)
  ST7   Archetype distribution × SDG region
  ST8   Variance Inflation Factors
  ST9   Pairwise significance tests (Mann-Whitney, Bonferroni)
  ST10  Descriptive statistics (full sample + by income)

SUPPLEMENTARY FIGURES:
  SF1   Global per capita CO₂ map
  SF2   Renewable energy potential maps (solar + combined)
  SF3   OLS residual diagnostics (4-panel)
  SF4   Morphological feature correlation heatmap
  SF5   Heterogeneity — archetype coefficients by SDG region
  SF6   Robustness — CO₂ vs GHG vs NOx coefficient comparison
  SF7   Income-stratified building height vs CO₂ scatter
  SF8   Cluster stability (bootstrap Jaccard box plots)

SUPPLEMENTARY DATA:
  SD1   City-level replication dataset ({len(sd1):,} × {sd1.shape[1]} cols)
        + Data dictionary
        + Compressed (.csv.gz)

{'=' * 72}
"""
print(summary)
