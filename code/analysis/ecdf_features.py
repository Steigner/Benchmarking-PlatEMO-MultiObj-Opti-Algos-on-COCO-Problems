"""ECDF features of every (algorithm, function, dimension) from the COCO bbob-biobj data.

Usage:  python ecdf_features.py [COCO_DATA_DIR]      (default: ./coco_data)

COCO_DATA_DIR contains one sub-folder per algorithm with its COCO output.
For every (algorithm, function, dimension), the runtimes of all (target x instance)
pairs are pooled into one ECDF (58 bbob-biobj targets x 10 instances = 580 pairs) on
the axis log10(#f-evals / dimension), budget 10^5 * D; unsolved pairs are censored at 5.

Outputs
  viz_csv/ecdf_features.csv             raw features (input of the archetypal analysis)
  viz_csv/ecdf_features_normalized.csv  min-max per (function, dimension) over all
                                        algorithms, 1 = best, 0 = worst
  viz_data/profile_<f>_<D>D.png         runtime profiles drawn by cocoviz (not used in the paper)
"""
import sys
import polars as pl
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from collections import defaultdict

import cocopp
from cocoviz import ProblemDescription, Result, ResultSet, Indicator
from cocoviz.rtp import runtime_profiles

# --- Configuration ---
BASE_DATA_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("coco_data")
ALGORITHM_NAMES = [d.name for d in BASE_DATA_DIR.iterdir() if d.is_dir()]

VIZ_CSV_DIR = Path("./viz_csv")
VIZ_DATA_DIR = Path("./viz_data")
VIZ_CSV_DIR.mkdir(parents=True, exist_ok=True)
VIZ_DATA_DIR.mkdir(parents=True, exist_ok=True)

MAX_EVALS_NORM = 10**5          # actual experiment budget: 10⁵ fevals/dim
MAX_LOG = np.log10(MAX_EVALS_NORM)  # 5.0

LARGER_IS_BETTER = False
INDICATOR = Indicator("value", larger_is_better=LARGER_IS_BETTER)

# 58 bbob-biobj targets on ΔI: 51 positive (1 ... 1e-5, step 10^-0.1), zero, 6 negative (-1e-5 ... -1e-4)
COCO_BIOBJ_TARGETS = np.append(
    np.append(10 ** np.arange(0, -5.1, -0.1), [0]),
    -(10 ** np.arange(-5, -3.9, 0.2))
)
assert len(COCO_BIOBJ_TARGETS) == 58

# Zone boundaries for budget-axis AUCs
ZONES = (0, 3, 4, 5)  # [1,10³), [10³,10⁴), [10⁴,10⁵)

# Features where lower = better (inverted in normalization)
LOWER_IS_BETTER = {'aRT_log'}

FEATURE_COLS = [
    'AUC_overall',                             # Feature 1: Overall AUC [0, 10^5]
    'AUC_z1', 'AUC_z2', 'AUC_z3',            # Feature 2: Partial AUC per zone
    'AUC_cum1', 'AUC_cum2', 'AUC_cum3',      # Feature 3: Cumulative AUC [0,10^3], [0,10^4], [0,10^5]
    'aRT_log',                                 # Feature 4: cRT (censored mean runtime)
    'frac_solved',                             # Feature 5: Asymptotic success rate
]

def read_coco_dataset(alg_name, base_dir):
    resultset = ResultSet()
    alg_dir = base_dir / alg_name
    data = cocopp.load2(str(alg_dir))
    for result in data:
        evals = result.evals
        func_name = f"bbob-biobj_f{result.funcId}"
        for i in range(1, evals.shape[1]):
            problem = ProblemDescription(
                func_name, result.instancenumbers[i - 1], result.dim, 2
            )
            df = pl.DataFrame({
                "value": evals[:, 0], "fevals": evals[:, i]
            }).drop_nans().drop_nulls()
            r = Result(result.algId, problem, df)
            resultset.append(r)
    return resultset


def build_coco_targets_dict(global_rs, coco_targets):
    return {prob: coco_targets.copy() for prob in global_rs.problems}


# --- Runtime Extraction ---
def extract_runtimes(result_set, targets_dict, max_evals_norm,
                     larger_is_better=False):
    """Extract sorted log₁₀(RT/dim) for all (target × instance) pairs."""
    max_log = np.log10(max_evals_norm)
    solved = []
    censored_count = 0

    # Float tolerance: COCO data files and our COCO_BIOBJ_TARGETS may
    # represent the same mathematical value with ~1e-15 relative error.
    # 1e-11 is safely above float64 noise but far below the spacing
    # between adjacent targets (~0.2 on log scale).
    EPS = 1e-11

    for res in result_set:
        prob = res.problem
        if prob not in targets_dict:
            continue

        targets = targets_dict[prob]
        vals = res._data["value"].to_numpy()
        fevals = res._data["__fevals"].to_numpy()
        dim = prob.number_of_variables

        if larger_is_better:
            vals = np.maximum.accumulate(vals)
        else:
            vals = np.minimum.accumulate(vals)

        for target in targets:
            if larger_is_better:
                hit = vals >= (target - EPS)
            else:
                hit = vals <= (target + EPS)

            if np.any(hit):
                idx = np.argmax(hit)
                rt_raw = fevals[idx] / dim
                if rt_raw <= max_evals_norm:
                    solved.append(np.log10(max(1.0, rt_raw)))
                else:
                    # Target reached AFTER budget — must be censored
                    censored_count += 1
            else:
                censored_count += 1

    n_solved = len(solved)
    n_total = n_solved + censored_count
    all_sorted = np.sort(np.array(solved + [max_log] * censored_count))

    return {
        'all_sorted': all_sorted,
        'n_total': n_total,
        'n_solved': n_solved,
    }


def _zone_auc(s, log_start, log_end):
    n = len(s)
    width = log_end - log_start
    if n == 0 or width <= 0:
        return 0.0
    in_zone = s[(s >= log_start) & (s <= log_end)]
    pts = np.unique(np.concatenate([[log_start], in_zone, [log_end]]))
    integral = 0.0
    for j in range(len(pts) - 1):
        ecdf = np.searchsorted(s, pts[j], side='right') / n
        integral += ecdf * (pts[j + 1] - pts[j])
    return float(integral / width)


# --- Compute All Features ---
def compute_all_features(global_rs, targets_dict, max_evals_norm,
                         larger_is_better=False):
    """Features per (algorithm, function, dimension).

    Core features (from the analysis table):
      1. AUC_overall  – integral of ECDF over full budget range [0, max_log]
      2. AUC_z1/z2/z3 – partial AUC per budget zone
      3. aRT_log       – log₁₀ of censored mean runtime (cRT, area above ECDF)
      4. frac_solved   – asymptotic success rate ρ_s*
    """
    max_log = np.log10(max_evals_norm)
    records = []

    groups = defaultdict(ResultSet)
    for res in global_rs:
        key = (res.algorithm, res.problem.name, res.problem.number_of_variables)
        groups[key].append(res)

    for (algo, func_name, dim), res_set in groups.items():
        rt = extract_runtimes(res_set, targets_dict, max_evals_norm,
                              larger_is_better)
        s = rt['all_sorted']
        nt = rt['n_total']
        if nt == 0:
            continue

        # ===========================================================
        # cRT_log — censored mean runtime (NOT true COCO aRT/ERT).
        #
        # True aRT(t) = Σ(fevals_all) / n_successful(t)  [per target]
        #   - can be ∞ when no instance solves the target
        #   - is a per-target quantity → needs further aggregation
        #     across 58 targets, but any aggregate containing ∞ breaks
        #
        # cRT = arithmetic mean of runtimes across ALL (target × instance)
        # pairs, with unsolved pairs censored at max_budget (10⁵ fevals/dim):
        #   - always finite, bounded by max_budget
        #   - correctly ranks algorithms (A better → cRT(A) < cRT(B))
        #   - suitable for normalization and clustering
        #
        # NOTE: cRT lives on the LINEAR budget axis, while AUC_overall
        # integrates ECDF on the LOG budget axis. They are NOT
        # complementary (cRT_norm + AUC_overall ≠ 1). Both capture
        # algorithm quality but with different axis weighting.
        # ===========================================================
        if len(s) > 0:
            aRT_log = np.log10(np.mean(10.0 ** s))
        else:
            aRT_log = np.inf

        auc_overall = _zone_auc(s, 0, max_log)

        rec = {
            'Algorithm': algo,
            'Function': func_name,
            'Dimension': dim,
            'AUC_overall': round(auc_overall, 4),
            'aRT_log': round(aRT_log, 4) if np.isfinite(aRT_log) else np.inf,
            'frac_solved': round(rt['n_solved'] / nt, 4),
        }
        for i in range(len(ZONES) - 1):
            rec[f'AUC_z{i+1}'] = round(
                _zone_auc(s, ZONES[i], ZONES[i+1]), 4
            )
        # Cumulative AUC: [0, 10^3], [0, 10^4], [0, 10^5]
        for i in range(1, len(ZONES)):
            rec[f'AUC_cum{i}'] = round(
                _zone_auc(s, 0, ZONES[i]), 4
            )
        records.append(rec)

    return pd.DataFrame(records)


# --- Min-Max Normalization per (Function, Dimension) ---
def normalize_features(df):
    """1 = best, 0 = worst within each (function, dimension) group."""
    fcols = [c for c in FEATURE_COLS if c in df.columns]
    result = df.copy()

    for (func, dim), grp in df.groupby(['Function', 'Dimension']):
        idx = grp.index
        for col in fcols:
            vals = grp[col].values.astype(float)
            finite_mask = np.isfinite(vals)
            finite = vals[finite_mask]

            if len(finite) == 0:
                # No finite values at all — all equally bad
                result.loc[idx, col] = 0.0
                continue

            if len(finite) == 1:
                # One finite value among infs: finite = best (1.0), inf = worst (0.0)
                result.loc[idx, col] = np.where(finite_mask, 1.0, 0.0)
                continue

            vmin, vmax = finite.min(), finite.max()
            if vmax - vmin < 1e-15:
                # All finite values identical — tied, inf is worst
                result.loc[idx, col] = np.where(finite_mask, 0.5, 0.0)
                continue

            if col in LOWER_IS_BETTER:
                normed = (vmax - vals) / (vmax - vmin)
            else:
                normed = (vals - vmin) / (vmax - vmin)
            normed = np.where(finite_mask, normed, 0.0)
            result.loc[idx, col] = normed

    return result


# --- MAIN ---
if __name__ == '__main__':
    print(f"Loading {len(ALGORITHM_NAMES)} algorithms...")

    global_rs = ResultSet()
    failed_algs = []
    for alg_name in ALGORITHM_NAMES:
        print(f" - Loading {alg_name}...")
        try:
            alg_rs = read_coco_dataset(alg_name, BASE_DATA_DIR)
            global_rs.extend(alg_rs)
        except Exception as e:
            print(f"   Error: {e}")
            failed_algs.append(alg_name)

    if failed_algs:
        print(f"\n WARNING: {len(failed_algs)} algorithm(s) failed to load: "
              f"{failed_algs}")
        print(f"  Loaded {len(ALGORITHM_NAMES) - len(failed_algs)}"
              f"/{len(ALGORITHM_NAMES)} algorithms.")

    TARGETS_DICT = build_coco_targets_dict(global_rs, COCO_BIOBJ_TARGETS)

    # === Features ===
    print("\n=== Computing ECDF features ===")
    df_features = compute_all_features(global_rs, TARGETS_DICT,
                                       MAX_EVALS_NORM, LARGER_IS_BETTER)

    if not df_features.empty:
        df_features['fn_num'] = df_features['Function'].str.extract(r'(\d+)').astype(int)
        df_features = df_features.sort_values(
            by=['fn_num', 'Dimension', 'Algorithm']
        ).drop(columns=['fn_num'])

        csv_path = VIZ_CSV_DIR / "ecdf_features.csv"
        df_features.to_csv(csv_path, index=False)
        print(f"Features saved to {csv_path}")

        # Normalized version for clustering
        df_norm = normalize_features(df_features)
        csv_norm = VIZ_CSV_DIR / "ecdf_features_normalized.csv"
        df_norm.to_csv(csv_norm, index=False)
        print(f"Normalized features saved to {csv_norm}")
    else:
        print("No data. Exiting.")
        raise SystemExit(1)

    # === ECDF Plots ===
    # NOTE: Plots use cocoviz.runtime_profiles() for ECDF curves, while
    # CSV features use our custom extract_runtimes(). These are two
    # independent runtime definitions — if their semantics differ even
    # slightly, plots and CSV features may disagree for the same algorithm.
    print("\n=== Plotting ECDF profiles ===")

    grouped_results = defaultdict(ResultSet)
    for res in global_rs:
        key = (res.problem.name, res.problem.number_of_variables)
        grouped_results[key].append(res)

    for (func_name, dim), res_set in grouped_results.items():
        fig, ax = plt.subplots(figsize=(10, 6))

        group_targets = {
            prob: TARGETS_DICT[prob]
            for prob in res_set.problems if prob in TARGETS_DICT
        }
        if not group_targets:
            plt.close(fig)
            continue

        n_instances = len(res_set.problems) // max(len(res_set.algorithms), 1)

        try:
            profiles = runtime_profiles(res_set, INDICATOR, targets=group_targets)
            for algo, (fevals_dim, proportions) in profiles.items():
                row = df_features[
                    (df_features['Algorithm'] == algo) &
                    (df_features['Function'] == func_name) &
                    (df_features['Dimension'] == dim)
                ]
                if not row.empty:
                    r = row.iloc[0]
                    label = (f"{algo}  "
                             f"solved={r['frac_solved']:.2f}  "
                             f"AUC={r['AUC_overall']:.2f}")
                else:
                    label = algo

                ax.step(fevals_dim, proportions, label=label, where='post')

        except Exception as e:
            print(f"  Error: {func_name} {dim}D: {e}")
            plt.close(fig)
            continue

        # Zone boundaries as vertical lines
        for zb in ZONES[1:]:
            ax.axvline(10**zb, color='gray', ls=':', alpha=0.4, lw=0.8)

        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Fraction of function, target pairs")
        ax.set_xscale('log')
        ax.set_xlim(1, MAX_EVALS_NORM)
        ax.set_title(f"{func_name}, {dim}D "
                      f"({len(COCO_BIOBJ_TARGETS)} targets, {n_instances} instances)")
        ax.set_xlabel("# f-evals / dimension")
        ax.grid(True, which="both", ls="-", alpha=0.5)
        ax.legend(loc='lower right', fontsize=7)

        plt.tight_layout()
        plot_filename = VIZ_DATA_DIR / f"profile_{func_name}_{dim}D.png"
        plt.savefig(plot_filename, dpi=300)
        plt.close(fig)

    print("Done.")