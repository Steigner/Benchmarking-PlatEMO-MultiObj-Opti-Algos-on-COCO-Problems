"""Wins and means per function group for the 10 best algorithms (Table 1 of the paper).

Usage:  python wins_heatmap.py   (run in the folder that contains viz_csv/)

A win: the algorithm is among the TOP_K = 3 best of the 129 algorithms on one
(function, dimension) pair; wins are summed over the pairs of each function group
(at most 24 per cell, 18 for groups with 3 functions). Left heatmap = wins, right
heatmap = mean normalized value over the group. Done for AUC_overall (= AUC3) and
frac_solved; rows = 10 algorithms with the most wins.

Outputs: results_plots/wins_heatmap_auc.{png,pdf}, results_plots/wins_heatmap_frac.{png,pdf}
"""
import re
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# ==========================================
# SETTINGS
# ==========================================
FUNCTION_GROUPS = {
    'SepxSep': [1,2,11], 'SepxLow': [3,4,12,13], 'SepxHigh': [5,6,14,15],
    'SepxMGlob': [7,8,16,17], 'SepxMWeak': [9,10,18,19],
    'LowxLow': [20,21,28], 'LowxHigh': [22,23,29,30],
    'LowxMGlob': [24,25,31,32], 'LowxMWeak': [26,27,33,34],
    'HighxHigh': [35,36,41], 'HighxMGlob': [37,38,42,43],
    'HighxMWeak': [39,40,44,45], 'MGlobxMGlob': [46,47,50],
    'MGlobxMWeak': [48,49,51,52], 'MWeakxMWeak': [53,54,55]
}
GROUP_ORDER = list(FUNCTION_GROUPS.keys())
TOP_K = 3

INPUT_CSV = 'viz_csv/ecdf_features_normalized_new.csv'
OUT_DIR = 'results_plots'
os.makedirs(OUT_DIR, exist_ok=True)

# ==========================================
# HELPERS
# ==========================================
def get_group(func_name):
    m = re.search(r'f(\d+)', str(func_name).lower())
    if m:
        f_num = int(m.group(1))
        for grp, funcs in FUNCTION_GROUPS.items():
            if f_num in funcs:
                return grp
    return 'Unknown'

def topk_wins_per_group(df, metric, k=TOP_K):
    """For every (Function, Dimension) in each group, top-k algos get +1."""
    all_algos = sorted(df['Algorithm'].unique())
    wins = pd.DataFrame(0, index=all_algos, columns=GROUP_ORDER, dtype=int)
    for (func, dim), sub in df.groupby(['Function', 'Dimension']):
        grp = sub['Group'].iloc[0]
        if grp not in wins.columns:
            continue
        top = sub.nlargest(k, metric)['Algorithm']
        for a in top:
            wins.at[a, grp] += 1
    return wins

def mean_per_group(df, metric):
    all_algos = sorted(df['Algorithm'].unique())
    return (df.groupby(['Algorithm', 'Group'])[metric].mean()
              .unstack()
              .reindex(index=all_algos, columns=GROUP_ORDER))

# ==========================================
# PLOTTING
# ==========================================
def plot_heatmap(wins_df, mean_df, out_basename):
    algos = wins_df.index.tolist()
    groups = wins_df.columns.tolist()
    n_rows = len(algos)
    n_cols = len(groups)

    fig, axes = plt.subplots(
        1, 2,
        figsize=(max(10, n_cols * 1.1), max(6, n_rows * 0.45)),
        gridspec_kw={'wspace': 0.03}
    )

    # --- Left: Wins (viridis) ---
    ax = axes[0]
    W = wins_df.values.astype(float)
    ax.imshow(W, aspect='auto', cmap='viridis')
    ax.set_xticks(range(n_cols))
    ax.set_xticklabels(groups, rotation=45, ha='right')
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels(algos)
    ax.set_title('')
    vmin, vmax = W.min(), W.max()
    thresh = (vmin + vmax) / 2
    for i in range(n_rows):
        for j in range(n_cols):
            val = int(W[i, j])
            color = 'white' if W[i, j] < thresh else 'black'
            ax.text(j, i, f'{val}', ha='center', va='center',
                    color=color, fontsize=9)

    # --- Right: Mean (yellow -> green) ---
    ax = axes[1]
    M = mean_df.values.astype(float)
    cmap_mean = LinearSegmentedColormap.from_list(
        'yl_gn', ['#FFFF66', '#1B7837']
    )
    ax.imshow(M, aspect='auto', cmap=cmap_mean)
    ax.set_xticks(range(n_cols))
    ax.set_xticklabels(groups, rotation=45, ha='right')
    ax.set_yticks([])
    ax.set_title('')
    m_vmin = np.nanmin(M)
    m_vmax = np.nanmax(M)
    m_thresh = (m_vmin + m_vmax) / 2
    for i in range(n_rows):
        for j in range(n_cols):
            v = M[i, j]
            if np.isnan(v):
                continue
            color = 'black' if v < m_thresh else 'white'
            ax.text(j, i, f'{v:.2f}', ha='center', va='center',
                    color=color, fontsize=9)

    fig.tight_layout()

    png_path = os.path.join(OUT_DIR, f'{out_basename}.png')
    pdf_path = os.path.join(OUT_DIR, f'{out_basename}.pdf')
    fig.savefig(png_path, dpi=200, bbox_inches='tight')
    fig.savefig(pdf_path, bbox_inches='tight')
    plt.close(fig)
    print(f'  -> {png_path}')
    print(f'  -> {pdf_path}')

# ==========================================
# MAIN
# ==========================================
print('Loading data...')
df = pd.read_csv(INPUT_CSV)
df['Group'] = df['Function'].apply(get_group)
df = df[df['Group'] != 'Unknown']

for col in ['AUC_overall', 'frac_solved']:
    if col not in df.columns:
        raise ValueError(f"Missing required column '{col}' in {INPUT_CSV}")

# Sort algos by total wins (per metric) for a nice ordering
for metric, label, base in [
    ('AUC_overall', 'AUC_overall', 'wins_heatmap_auc'),
    ('frac_solved', 'frac_solved', 'wins_heatmap_frac'),
]:
    print(f'\nProcessing {label}...')
    wins = topk_wins_per_group(df, metric)
    means = mean_per_group(df, metric).round(2)

    # Order rows by total wins (descending), keep top 10
    order = wins.sum(axis=1).sort_values(ascending=False).index[:10]
    wins = wins.loc[order]
    means = means.loc[order]

    plot_heatmap(wins, means, base)

print('\nDone.')