"""Archetypal analysis (AA) of the 129 algorithms: grid of 4 feature sets x k = 4..10.

Usage:  python archetypal_analysis.py   (run in the folder that contains viz_csv/)

Input   viz_csv/ecdf_features_normalized_new.csv (see README.md)
For each feature set, the normalized features are averaged over the functions of each of
the 15 function groups -> X_raw (129 algorithms x 15 groups x 6 dimensions x #features).
The mean of each row (overall level of the algorithm) is subtracted and every column is
z-scored -> X_shape, so the archetypes describe the shape of the profile, not its level.
AA runs on X_shape: 100 restarts (seed 42 + 17 r), the restart with the lowest RSS is kept.

Outputs (CSV in results_AA_csv/, the same tables as sheets in results_AA_excel/)
  AA_Algorithms_<features>_k<k>.csv      weights of every algorithm, dominant archetype
  AA_Archetypes_Dim_<features>_k<k>.csv  archetypes in X_shape, mean per dimension
  AA_Archetypes_FID_<features>_k<k>.csv  archetypes in X_shape, mean per function group
  AA_Summary_Metrics.csv                 RVE and share of dominant algorithms (weight > 0.5)
"""
import re
import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import StandardScaler
from scipy.optimize import nnls

# ==========================================
# 1. SETTINGS AND FUNCTIONS
# ==========================================
INPUT_CSV = 'viz_csv/ecdf_features_normalized_new.csv'
CSV_DIR = 'results_AA_csv'
EXCEL_DIR = 'results_AA_excel'

FUNCTION_GROUPS = {
    'SepxSep': [1,2,11], 'SepxLow': [3,4,12,13], 'SepxHigh': [5,6,14,15],
    'SepxMGlob': [7,8,16,17], 'SepxMWeak': [9,10,18,19],
    'LowxLow': [20,21,28], 'LowxHigh': [22,23,29,30],
    'LowxMGlob': [24,25,31,32], 'LowxMWeak': [26,27,33,34],
    'HighxHigh': [35,36,41], 'HighxMGlob': [37,38,42,43],
    'HighxMWeak': [39,40,44,45], 'MGlobxMGlob': [46,47,50],
    'MGlobxMWeak': [48,49,51,52], 'MWeakxMWeak': [53,54,55]
}

# AUC_cumX = AUC on the budget [1, 10^(X+2) D], i.e. AUC1, AUC2, AUC3 in the paper.
# The paper uses AUC_cum2 + AUC_cum3 with k = 5.
FEATURE_SETS = [
    ['AUC_cum1', 'AUC_cum3'],
    ['AUC_cum1', 'AUC_cum2'],
    ['AUC_cum2', 'AUC_cum3'],
    ['AUC_cum1', 'AUC_cum2', 'AUC_cum3'],
]
K_RANGE = range(4, 11)

def get_group(func_name):
    m = re.search(r'f(\d+)', str(func_name).lower())
    if m:
        f_num = int(m.group(1))
        for grp, funcs in FUNCTION_GROUPS.items():
            if f_num in funcs:
                return grp
    return 'Unknown'

def solve_simplex(A, b, lam=None):
    """Weights w >= 0 with sum(w) = 1 minimizing ||A w - b|| (NNLS with a penalty row for the sum)."""
    d, m = A.shape
    if lam is None: lam = np.sqrt(d)
    A_aug = np.vstack([A, np.ones((1, m)) * lam])
    b_aug = np.concatenate([b, [lam]])
    try:
        coef, _ = nnls(A_aug, b_aug, maxiter=5000)
    except RuntimeError:
        coef = np.ones(m) / m
    s = coef.sum()
    return coef / s if s > 1e-12 else np.ones(m) / m

def archetypal_analysis(X, k, n_iter=100, n_restarts=5, seed=42):
    """Alternating NNLS: X ~ W @ arch, arch = B @ X, rows of W and B on the simplex.
    Each restart starts from a random row of X plus the k-1 farthest-first rows.
    Returns the archetypes, the weights W and the raw variance explained 1 - RSS / TSS."""
    n, d = X.shape
    best_rss = np.inf
    best_arch, best_W = None, None

    for restart in range(n_restarts):
        rng = np.random.RandomState(seed + 17 * restart)
        idx = [rng.randint(n)]
        for _ in range(k - 1):
            dists = np.min(np.vstack([np.sum((X - X[i]) ** 2, axis=1) for i in idx]), axis=0)
            idx.append(np.argmax(dists))

        arch = X[idx].copy()

        for _ in range(n_iter):
            W = np.array([solve_simplex(arch.T, X[i]) for i in range(n)])
            B = np.array([solve_simplex(X.T, arch[j]) for j in range(k)])
            arch_new = B @ X
            if np.allclose(arch, arch_new, atol=1e-6, rtol=1e-5):
                arch = arch_new
                break
            arch = arch_new

        W = np.array([solve_simplex(arch.T, X[i]) for i in range(n)])
        rss = np.sum((X - W @ arch) ** 2)

        if rss < best_rss:
            best_rss, best_arch, best_W = rss, arch.copy(), W.copy()

    tss = np.sum((X - X.mean(axis=0)) ** 2)
    varexpl = 1 - best_rss / tss if tss > 1e-12 else np.nan
    return best_arch, best_W, varexpl

def apply_excel_formatting(writer, sheet_name, df, is_archetype_table=False, index_included=False):
    """Autofilter on the header; colour scale on the archetype tables."""
    worksheet = writer.sheets[sheet_name]

    max_row = len(df)
    max_col = len(df.columns) if index_included else len(df.columns) - 1

    worksheet.autofilter(0, 0, max_row, max_col)

    if is_archetype_table:
        worksheet.conditional_format(1, 2, max_row, max_col, {
            'type': '2_color_scale',
            'min_color': "#FFFF00",
            'max_color': "#00B050"
        })

# ==========================================
# 2. DATA PREPARATION AND EXPORTS
# ==========================================
print("Loading data...")
df_full = pd.read_csv(INPUT_CSV)
df_full['Group'] = df_full['Function'].apply(get_group)
df_full = df_full[df_full['Group'] != 'Unknown']

os.makedirs(EXCEL_DIR, exist_ok=True)
os.makedirs(CSV_DIR, exist_ok=True)

algo_writer = pd.ExcelWriter(f'{EXCEL_DIR}/AA_Algorithms.xlsx', engine='xlsxwriter')
dim_writer = pd.ExcelWriter(f'{EXCEL_DIR}/AA_Archetypes_Dim.xlsx', engine='xlsxwriter')
fid_writer = pd.ExcelWriter(f'{EXCEL_DIR}/AA_Archetypes_FID.xlsx', engine='xlsxwriter')

summary_metrics = []

# ==========================================
# 3. MAIN LOOP ACROSS FEATURE SETS AND k
# ==========================================
for FEATURES in FEATURE_SETS:
    pair_name = "_".join(FEATURES)
    short_pair_name = pair_name.replace("AUC_cum", "c")
    print("\n=====================================")
    print(f"Processing features: {pair_name}")
    print("=====================================")

    df_wide = df_full.groupby(['Algorithm','Group','Dimension'])[FEATURES].mean().reset_index()
    pivot_df = df_wide.pivot_table(index='Algorithm', columns=['Group','Dimension'], values=FEATURES)
    pivot_df.columns = [f'{f}_{g}_D{d}' for f,g,d in pivot_df.columns]
    pivot_df = pivot_df.fillna(0)

    X_raw = pivot_df.values.astype(float)
    algo_names = np.array(pivot_df.index.tolist())

    X_shape = StandardScaler().fit_transform(X_raw - X_raw.mean(axis=1, keepdims=True))

    algo_overall = df_full.groupby('Algorithm')['AUC_overall'].mean()
    overall_scores = np.array([algo_overall[a] for a in algo_names])

    for k in K_RANGE:
        arch, W, ve = archetypal_analysis(X_shape, k, n_iter=2000, n_restarts=100, seed=42)

        dominant = W.argmax(axis=1)
        dominance_pct = (W.max(axis=1) > 0.5).mean() * 100

        print(f"  -> k={k:2d} | VarExpl: {ve * 100:5.1f} % | Dominant (>0.5): {dominance_pct:4.1f} %")

        summary_metrics.append({
            'Features': pair_name,
            'k': k,
            'Raw_Variance_Explained_%': round(ve * 100, 2),
            'Dominant_Algorithms_%': round(dominance_pct, 2)
        })

        sheet_title = f"{short_pair_name}_k{k}"
        file_suffix = f"{pair_name}_k{k}"

        # ------------------------------------------
        # EXPORT ALGORITHMS
        # ------------------------------------------
        export = pd.DataFrame({
            'Algorithm': algo_names,
            'AUC_overall': overall_scores.round(4),
            'Dominant_Archetype': dominant
        })
        for c in range(k):
            export[f'Weight_Arch{c}'] = W[:, c].round(3)

        export.to_excel(algo_writer, sheet_name=sheet_title, index=False)
        apply_excel_formatting(algo_writer, sheet_title, export, is_archetype_table=False, index_included=False)
        export.to_csv(f'{CSV_DIR}/AA_Algorithms_{file_suffix}.csv', index=False)

        # ------------------------------------------
        # ARCHETYPE TABLES (X_shape units, averaged per dimension and per function group)
        # ------------------------------------------
        pat = re.compile(rf'^({"|".join(FEATURES)})_(.+)_D(\d+)$')

        rows = []
        for c in range(k):
            for col, val in zip(pivot_df.columns, arch[c]):
                m = pat.match(col)
                if m:
                    feat, fid, dim = m.groups()
                    rows.append((c, feat, fid, int(dim), float(val)))

        arch_long = pd.DataFrame(rows, columns=['Archetype', 'Feature', 'Group_FID', 'Dim', 'ShapeZ'])

        all_dim_tables = []
        all_fid_tables = []

        for c in range(k):
            sub = arch_long[arch_long['Archetype'] == c]

            tab_dim = sub.groupby(['Feature', 'Dim'])['ShapeZ'].mean().unstack().reindex(index=FEATURES)
            tab_dim.insert(0, 'Archetype', f"Arch_{c}")
            all_dim_tables.append(tab_dim)

            tab_fid = sub.groupby(['Feature', 'Group_FID'])['ShapeZ'].mean().unstack().reindex(index=FEATURES)
            tab_fid.insert(0, 'Archetype', f"Arch_{c}")
            all_fid_tables.append(tab_fid)

        final_dim_df = pd.concat(all_dim_tables)
        final_fid_df = pd.concat(all_fid_tables)

        final_dim_df.to_excel(dim_writer, sheet_name=sheet_title)
        apply_excel_formatting(dim_writer, sheet_title, final_dim_df, is_archetype_table=True, index_included=True)
        final_dim_df.to_csv(f'{CSV_DIR}/AA_Archetypes_Dim_{file_suffix}.csv')

        final_fid_df.to_excel(fid_writer, sheet_name=sheet_title)
        apply_excel_formatting(fid_writer, sheet_title, final_fid_df, is_archetype_table=True, index_included=True)
        final_fid_df.to_csv(f'{CSV_DIR}/AA_Archetypes_FID_{file_suffix}.csv')

# ==========================================
# 4. SAVE SUMMARY METRICS AND CLOSE
# ==========================================
df_summary = pd.DataFrame(summary_metrics)
df_summary.to_csv(f'{CSV_DIR}/AA_Summary_Metrics.csv', index=False)

with pd.ExcelWriter(f'{EXCEL_DIR}/AA_Summary_Metrics.xlsx', engine='xlsxwriter') as sw:
    df_summary.to_excel(sw, index=False, sheet_name='Summary')
    apply_excel_formatting(sw, 'Summary', df_summary, is_archetype_table=False, index_included=False)

algo_writer.close()
dim_writer.close()
fid_writer.close()

print("\nFinished!")
print(f"- Combined Excel files are in '{EXCEL_DIR}/'.")
print(f"- Individual CSV files are in '{CSV_DIR}/'.")
