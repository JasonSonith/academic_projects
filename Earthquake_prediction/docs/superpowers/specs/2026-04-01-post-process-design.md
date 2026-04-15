# Post-Process Design: NLPSA Results Analysis Workflow

## Context

After running NLPSA training with 500 random parameter sets, the algorithm produces a training summary CSV (one row per parameter set) and individual dmanalysis files (16,383 feature combinations each). The current analysis workflow is manual Excel work documented in the Obsidian vault. This script automates that workflow, modifying the existing Excel files in place.

## Input Files

- **Training summary:** `nlpsa_results/fdsn-corrected/log/<timestamp>.training.summary.csv` (and its `.xlsx` counterpart)
- **DM analysis:** `nlpsa_results/fdsn-corrected/analytics/<param>-dmanalysis.csv` (and `.xlsx`)

## Output

Modifies the existing `.xlsx` files in place by adding new sheets with sorted data, pivot tables, conditional formatting, and embedded charts.

## CLI Interface

```bash
python src/post_process.py                                    # auto-select best param
python src/post_process.py --param b8n1024w29s3d4l34m33gF     # specific param
```

Auto-select logic: lowest PD, then lowest SOAT, then highest NOTIFYTIME.

## Libraries

- pandas (data manipulation, sorting, pivoting)
- openpyxl (Excel read/write, charts, conditional formatting)

## Part 1: Training Summary Analysis

Modifies: `fdsn-corrected/log/<timestamp>.training.summary.xlsx`

### Sheet: "Sorted by PD"
- All rows sorted by PD ascending
- Embedded **line chart**: X=row index, Y=PD value

### Sheet: "Sorted by SOAT"
- All rows sorted by SOAT ascending
- Embedded **line chart**: X=row index, Y=SOAT value

### Sheet: "Sorted by NOTIFYTIME"
- All rows sorted by NOTIFYTIME descending

### Sheet: "SOAT vs NOTIFYTIME"
- Sorted by SOAT ascending
- Embedded **dual-line chart**: SOAT and NOTIFYTIME on same chart

### Sheet: "Pivot"
- Row labels: PD values
- Values: Max NOTIFYTIME, Min SOAT, Count of parameter sets

### Sheet: "PD Distribution"
- PD values vs count of parameter sets
- Embedded **bar chart**: X=PD, Y=count

## Part 2: DM Analysis (Individual Parameter)

Modifies: `fdsn-corrected/analytics/<param>-dmanalysis.xlsx`

### Sheet: "Sorted by PD"
- All 16,383 rows sorted by PD ascending

### Sheet: "PD Distribution"
- Pivot: PD values vs count of feature combinations
- Embedded **bar chart**: X=PD, Y=count

### Sheet: "Best PD Features"
- Filtered to rows with minimum PD only
- Added "Feature Count" column (sum of 14 binary feature columns)
- Sorted by Feature Count ascending
- **Conditional formatting**: green fill for 1 (ON), red fill for 0 (OFF) on the 14 feature columns

### Sheet: "Feature Importance"
- Summary table: each of 14 features with status (Always ON / Always OFF / Sometimes ON) among best-PD rows
- Count of how many best-PD rows have that feature ON

## Feature Columns (14 graph dissimilarity features)

AdjSymEig, Determinant, Entropy, LinkDirected, LapEig, TriEig, ACDiff, NormLap, NodeDirected, LinkInverted, SVD, Triangles, AdjEig, NodeInverted

## Notes

- The `~$` prefixed xlsx file in log/ is an Excel temp lock file, not real data — skip it
- The dmanalysis.csv has no header row issues — columns are the 14 features + PD, min-FW, TP, TN, FP, FN
- Training summary CSV columns: param, B, N, W, S, D, L, M, g, runtime(ms), runtime, SOAT, NOTIFYTIME, NUMDM, TN, TP, FN, FP, TR, PD, HRS, DM
