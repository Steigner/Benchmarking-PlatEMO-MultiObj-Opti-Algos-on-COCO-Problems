# A Data-Driven Characterization of Multiobjective Optimization Algorithms from the PlatEMO Library: code

## 1. Experiments (MATLAB, MetaCentrum / OpenPBS)

Build the COCO MATLAB interface once with `PLATEMO_BBOB/setup_BBOB.m`, then submit one job array
(92 functions × 6 dimensions × 15 instances = 8280 sub-jobs) per algorithm:

```bash
./submit_array.sh NSGAII        # COCO output -> data_results/NSGAII/
```

## 2. Analysis (Python, `uv sync` installs the dependencies)

Run from this folder:

```bash
uv sync
uv run python analysis/ecdf_features.py data_results          # -> viz_csv/
uv run python -c "import pandas as pd; d = pd.read_csv('viz_csv/ecdf_features_normalized.csv'); d[d.Algorithm != 'TriMOEATAR'].to_csv('viz_csv/ecdf_features_normalized_new.csv', index=False)"
uv run python aa_analysis/wins_heatmap.py                     # Table 1 -> results_plots/
uv run python aa_analysis/archetypal_analysis.py              # Tables 2-4, RVE, DA -> results_AA_csv/, results_AA_excel/
matlab -batch "addpath('aa_analysis'); aa_indicators"         # ADNE, ARS min, MTW
```
