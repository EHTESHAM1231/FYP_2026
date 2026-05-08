# ADRF — Automated Dataset Diagnostics & Repair Framework

> A full-stack web application that automatically analyses, diagnoses, repairs, and evaluates CSV datasets using machine learning. Built as a Final Year Project (FYP 2026).

---

## Table of Contents

- [Overview](#overview)
- [System Architecture](#system-architecture)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
  - [Prerequisites](#prerequisites)
  - [Clone & Install](#clone--install)
  - [Running the App](#running-the-app)
- [Application Pipeline](#application-pipeline)
- [Module Reference](#module-reference)
  - [app.py — Flask Server](#apppy--flask-server)
  - [diagnostics.py — Dataset Diagnostics](#diagnosticspy--dataset-diagnostics)
  - [repair.py — Auto Repair Engine](#repairpy--auto-repair-engine)
  - [model_evaluator.py — ML Evaluation](#model_evaluatorpy--ml-evaluation)
  - [visualizer.py — Chart Generation](#visualizerpy--chart-generation)
- [API Reference](#api-reference)
- [Frontend UI](#frontend-ui)
- [Health Scoring System](#health-scoring-system)
- [Repair Pipeline — Detailed](#repair-pipeline--detailed)
- [Model Evaluation — Detailed](#model-evaluation--detailed)
- [Session Management](#session-management)
- [Configuration](#configuration)

---

## Overview

ADRF is a browser-based tool that takes a raw CSV file and walks it through a four-stage pipeline:

1. **Upload** — parse and preview the dataset
2. **Diagnose** — run 10 automated quality checks and produce a health score
3. **Repair** — apply targeted fixes in a strict, column-safe order
4. **Evaluate** — train ML models before and after repair to measure improvement

Everything runs locally. No data leaves your machine.

---

## System Architecture

```mermaid
graph TD
    Browser["Browser (index.html)"]
    Flask["Flask Server (app.py)"]
    Diag["DatasetDiagnostics\n(diagnostics.py)"]
    Repair["DatasetRepair\n(repair.py)"]
    Eval["ModelEvaluator\n(model_evaluator.py)"]
    Viz["Visualizer\n(visualizer.py)"]
    FS["File System\nuploads/ · versions/"]

    Browser -->|"POST /api/upload"| Flask
    Browser -->|"POST /api/diagnose"| Flask
    Browser -->|"POST /api/repair"| Flask
    Browser -->|"POST /api/evaluate"| Flask
    Browser -->|"GET /api/download_repaired"| Flask

    Flask --> Diag
    Flask --> Repair
    Flask --> Eval
    Flask --> Viz
    Flask --> FS

    Diag -->|"results + severity scores"| Flask
    Viz -->|"base64 PNG charts"| Flask
    Repair -->|"repaired DataFrame + log"| Flask
    Eval -->|"metrics + comparison"| Flask
```

---

## Project Structure

```
dataset_diagnostics/
├── app.py                  # Flask entry point, all API routes
├── requirements.txt        # Python dependencies
├── sample_dataset.csv      # Demo CSV for testing
├── generate_sample_data.py # Script to regenerate sample data
├── .gitignore
│
├── modules/
│   ├── __init__.py
│   ├── diagnostics.py      # 10-check diagnostic engine
│   ├── repair.py           # 7-step auto repair engine
│   ├── model_evaluator.py  # ML training & before/after comparison
│   └── visualizer.py       # Matplotlib chart generation
│
└── templates/
    └── index.html          # Single-page frontend UI
```

> `uploads/`, `versions/`, and `reports/` are created automatically at runtime and are excluded from version control.

---

## Getting Started

### Prerequisites

| Requirement | Minimum Version |
|-------------|----------------|
| Python | 3.9 |
| pip | 21.0 |

No Docker, no database, no external services required.

---

### Clone & Install

```bash
# 1. Clone the repository
git clone https://github.com/EHTESHAM1231/FYP_2026.git
cd FYP_2026

# 2. Create a virtual environment
python -m venv .venv

# 3. Activate it
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

# 4. Install all dependencies
pip install -r requirements.txt
```

**What gets installed:**

| Package | Purpose |
|---------|---------|
| `flask` | Web server and routing |
| `pandas` | DataFrame operations throughout |
| `numpy` | Numerical computations |
| `scikit-learn` | ML models, encoders, scalers, metrics |
| `matplotlib` | Chart rendering (headless via `Agg` backend) |
| `seaborn` | Correlation heatmap styling |
| `scipy` | Statistical tests (skewness, t-test, Pearson/pointbiserial) |
| `werkzeug` | Flask dependency, file handling |

---

### Running the App

```bash
python app.py
```

Then open your browser at:

```
http://localhost:5000
```

The server binds to `0.0.0.0:5000` so it's also accessible on your local network.

To test immediately with the included sample data, upload `sample_dataset.csv` from the root of the repo.

---

## Application Pipeline

The UI enforces a strict left-to-right pipeline. Each step unlocks the next.

```mermaid
flowchart LR
    A([📁 Upload CSV]) --> B([🔬 Diagnose])
    B --> C([🔧 Repair])
    C --> D([📊 Evaluate])
    D --> E([⬇️ Download])

    style A fill:#1a2337,stroke:#00d4ff,color:#f8fafc
    style B fill:#1a2337,stroke:#7c3aed,color:#f8fafc
    style C fill:#1a2337,stroke:#10b981,color:#f8fafc
    style D fill:#1a2337,stroke:#f59e0b,color:#f8fafc
    style E fill:#1a2337,stroke:#22c55e,color:#f8fafc
```

| Step | API Endpoint | What Happens |
|------|-------------|--------------|
| Upload | `POST /api/upload` | CSV parsed, session created, preview returned |
| Diagnose | `POST /api/diagnose` | 10 quality checks run, health score computed, charts generated |
| Repair | `POST /api/repair` | 7-step repair pipeline applied, repaired CSV saved |
| Evaluate | `POST /api/evaluate` | ML models trained on original and repaired data, metrics compared |
| Download | `GET /api/download_repaired` | Repaired CSV streamed from in-memory DataFrame |

---

## Module Reference

### [`app.py`](app.py) — Flask Server

The entry point. Handles all HTTP routing, session state, and orchestrates calls to the four modules.

**Key design decisions:**

- Sessions are stored **in-memory** as a Python dict (`sessions = {}`). Each upload gets a UUID as its session key.
- Sessions expire after **1 hour** via `_expire_sessions()`, called on every upload.
- The `_serialize()` helper recursively converts all numpy/pandas types to JSON-safe Python types, including handling `NaN → None` and `np.integer → int`.
- The `MAX_CONTENT_LENGTH` is set to **50 MB** to cap upload size.
- `uploads/`, `versions/`, and `reports/` folders are created with `os.makedirs(..., exist_ok=True)` on startup — no manual setup needed.

```python
# app.py line 26 — session store
sessions = {}
SESSION_TTL_SECONDS = 3600
```

> ⚠️ The `SECRET_KEY` is currently hardcoded. For any deployment beyond local use, replace it with an environment variable: `os.environ.get('SECRET_KEY')`.

---

### [`modules/diagnostics.py`](modules/diagnostics.py) — Dataset Diagnostics

The `DatasetDiagnostics` class runs 10 independent quality checks on a DataFrame and produces a structured results dict plus a numeric health score.

**Instantiation:**
```python
from modules.diagnostics import DatasetDiagnostics

diag = DatasetDiagnostics(df)
results = diag.run_full_diagnostics()
```

**The 10 checks, in order:**

```mermaid
flowchart TD
    A[run_full_diagnostics] --> B[_extract_metadata]
    A --> C[_check_missing_values]
    A --> D[_check_class_imbalance]
    A --> E[_check_outliers]
    A --> F[_check_duplicates]
    A --> G[_check_feature_correlation]
    A --> H[_check_data_leakage]
    A --> I[_check_distribution_skew]
    A --> J[_check_constant_features]
    A --> K[_estimate_label_noise]
    A --> L[_summarise_issues]
    A --> M[_compute_health_score]
```

| Check | Method | Severity Logic |
|-------|--------|---------------|
| Missing Values | `_check_missing_values` | `>30%` → high, `>10%` → medium, `>0%` → low |
| Class Imbalance | `_check_class_imbalance` | ratio `>10x` → high, `>3x` → medium, `>1.5x` → low |
| Outliers (IQR) | `_check_outliers` | `>10%` of data → high, `>3%` → medium |
| Duplicate Rows | `_check_duplicates` | `>20%` → high, `>5%` → medium |
| Feature Correlation | `_check_feature_correlation` | `>5` pairs above 0.85 → high |
| Data Leakage | `_check_data_leakage` | any feature with `|r| > 0.95, p < 0.001` → high |
| Distribution Skew | `_check_distribution_skew` | `|skewness| > 1.0` per column |
| Constant Features | `_check_constant_features` | `nunique ≤ 1` → high, `unique_ratio < 1%` → low |
| Label Noise | `_estimate_label_noise` | KNN-based estimate, `>15%` → high |
| Metadata | `_extract_metadata` | informational only |

**Target column detection** (`_detect_target_column`) uses a three-tier heuristic:
1. Name match against a known list (`target`, `label`, `churn`, `fraud`, `promoted`, etc.)
2. Low-cardinality column (2–20 unique values), preferring binary columns
3. Last column if it has fewer than 20 unique values

---

### [`modules/repair.py`](modules/repair.py) — Auto Repair Engine

The `DatasetRepair` class applies fixes in a strict 7-step order. The core constraint is **column integrity** — no column is ever dropped or added. This is enforced by `_assert_columns_preserved()` which raises a `RuntimeError` if the column list changes at any point.

**Instantiation:**
```python
from modules.repair import DatasetRepair

engine = DatasetRepair(df, diagnostics_results)
repaired_df, repair_log, versions = engine.run_auto_repair()
```

**The 7-step repair pipeline:**

```mermaid
flowchart TD
    S([Start]) --> S0A

    S0A["Step 0a\n_convert_textual_numbers\nword numbers → float\ne.g. 'two hundred' → 200.0"]
    S0B["Step 0b\n_normalise_categoricals\nstrip whitespace · unify casing"]
    S1["Step 1\n_enforce_column_consistency\ncoerce mixed-type columns to numeric\nthreshold ≥ 40% numeric strings"]
    S2["Step 2\n_standardize_dates\nvote-based DD/MM vs MM/DD detection\noutput: YYYY-MM-DD"]
    S3["Step 3\n_impute_missing_hierarchical\nL1: group-median/mode\nL2: global median/mode\nL3: sentinel"]
    S4["Step 4\n_remove_duplicates\nexact row deduplication"]
    S5["Step 5\n_cap_outliers_adaptive\nIQR-based capping\nonly on medium/high severity"]
    S6["Step 6\n_fix_skewed_distributions\nlog1p transform\nre-checks skewness live before applying"]
    S7["Step 7\n_balance_classes\noversampling only\nno column changes"]
    GUARD["_assert_columns_preserved\nRaises RuntimeError if any column lost/added"]
    E([End])

    S0A --> S0B --> S1 --> S2 --> S3 --> S4 --> S5 --> S6 --> S7 --> GUARD --> E

    style GUARD fill:#3d1a1a,stroke:#ff6b6b,color:#ff6b6b
```

**Step 0a — Textual Number Conversion** is the most nuanced step. It runs *before* categorical normalisation to prevent `str.title()` from mangling `"two hundred"` into `"Two Hundred"` before parsing. The word-to-number map covers zero through million. A column is only converted if ≥ 40% of its non-null values are parseable as numbers. If conversion introduces more than 20% new NaN values, it is **rolled back** automatically.

**Step 2 — Date Standardisation** uses a vote-based format detector. For each date value, if the first component is `> 12` it votes for `DD/MM/YYYY`; if the second component is `> 12` it votes for `MM/DD/YYYY`. If all values are ambiguous (both components ≤ 12), the column is left unchanged rather than risk silent misinterpretation. After conversion, four post-checks run: regex validation, re-parse check, slash-remaining check, and temporal shift detection. Any failure triggers a rollback.

**Step 3 — Hierarchical Imputation** uses three levels per column:

```mermaid
flowchart LR
    L1["L1: Group median/mode\nusing best categorical grouping column\nconfidence: 0.82–0.85"]
    L2["L2: Global median/mode\nconfidence: 0.68–0.70"]
    L3["L3: Sentinel\nNaN for numeric · 'MISSING' for text\nconfidence: 0.10–0.15"]

    L1 -->|"still missing"| L2
    L2 -->|"still missing"| L3
```

---

### [`modules/model_evaluator.py`](modules/model_evaluator.py) — ML Evaluation

The `ModelEvaluator` class trains multiple models on the original and repaired datasets and produces a side-by-side comparison with statistical significance testing.

**Instantiation:**
```python
from modules.model_evaluator import ModelEvaluator

evaluator = ModelEvaluator()
before = evaluator.train_and_evaluate(df_original, label='Before Repair')
after  = ModelEvaluator().train_and_evaluate(df_repaired, label='After Repair')
comparison = evaluator.compare_results(before, after)
```

**Task auto-detection:**
- `classification` — target is `object`/`category` dtype, or has ≤ 20 unique values
- `regression` — everything else

**Classification models trained:**

| Model | Input | CV Strategy |
|-------|-------|-------------|
| Random Forest (100 trees) | Raw features | StratifiedKFold (5-fold) |
| Logistic Regression | StandardScaler output | StratifiedKFold (5-fold) |
| Gradient Boosting (100 trees, lr=0.1) | Raw features | StratifiedKFold (5-fold) |

**Metrics reported (classification):**

| Metric | Description |
|--------|-------------|
| Accuracy | Overall correct predictions |
| Precision (weighted) | Weighted by class support |
| Recall (weighted) | Weighted by class support |
| F1 Weighted | Harmonic mean, weighted |
| F1 Macro | Unweighted average across classes |
| F1 Micro | Global TP/FP/FN counts |
| ROC-AUC | Binary: standard; Multi-class: OvR macro |
| Cohen's Kappa | Agreement beyond chance |
| Confusion Matrix | Full N×N matrix |
| Class-wise report | Per-class precision/recall/F1 |

**Statistical significance** is tested using a **paired t-test** on the cross-validation accuracy arrays from before and after repair. A `p_value < 0.05` with a positive t-statistic is reported as a statistically significant improvement.

```mermaid
flowchart LR
    A["CV scores before repair\n[0.81, 0.83, 0.80, 0.82, 0.84]"]
    B["CV scores after repair\n[0.87, 0.89, 0.86, 0.88, 0.90]"]
    C["scipy.stats.ttest_rel\nt-statistic, p-value"]
    D{"p < 0.05\nand t > 0?"}
    E["Statistically significant\nimprovement"]
    F["No significant\ndifference"]

    A --> C
    B --> C
    C --> D
    D -->|Yes| E
    D -->|No| F
```

---

### [`modules/visualizer.py`](modules/visualizer.py) — Chart Generation

All charts are rendered server-side using Matplotlib with a dark theme and returned as **base64-encoded PNG strings** embedded directly in the JSON response. This means no static file serving is needed.

```python
# How charts are encoded — visualizer.py
def fig_to_b64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=110, bbox_inches='tight')
    return base64.b64encode(buf.read()).decode('utf-8')
```

**Charts generated:**

| Function | Chart Type | Triggered By |
|----------|-----------|--------------|
| `plot_missing_values` | Horizontal bar | Missing values check |
| `plot_class_distribution` | Vertical bar | Class imbalance check |
| `plot_correlation_heatmap` | Seaborn heatmap | Feature correlation check |
| `plot_outlier_summary` | Horizontal bar | Outlier check |
| `plot_skewness` | Horizontal bar (diverging) | Distribution skew check |
| `plot_health_radar` | Polar radar chart | Health score |
| `plot_model_comparison` | Grouped bar | Before vs after evaluation |

The Matplotlib backend is set to `Agg` (non-interactive) so charts render correctly in a headless server environment with no display attached.

---

## API Reference

All endpoints accept and return JSON. The `session_id` returned from `/api/upload` must be passed to all subsequent calls.

### `POST /api/upload`

```
Content-Type: multipart/form-data
Body: file=<csv file>
```

**Response:**
```json
{
  "session_id": "uuid-string",
  "filename": "data.csv",
  "rows": 500,
  "columns": 12,
  "column_names": ["age", "salary", ...],
  "preview": [{...}, ...],
  "dtypes": {"age": "int64", ...}
}
```

---

### `POST /api/diagnose`

```json
{ "session_id": "uuid-string" }
```

**Response:**
```json
{
  "success": true,
  "results": {
    "metadata": {...},
    "missing_values": {"total_missing": 42, "severity": "medium", ...},
    "class_imbalance": {"imbalance_ratio": 4.0, "severity": "medium", ...},
    "outliers": {"total_outliers": 15, "severity": "low", ...},
    "health_score": {"score": 72.5, "grade": "B", ...}
  },
  "charts": {
    "missing_values": "base64string...",
    "correlation": "base64string...",
    "health_radar": "base64string..."
  }
}
```

---

### `POST /api/repair`

```json
{
  "session_id": "uuid-string",
  "preserve_columns": true,
  "column_specific_processing": {
    "enforce_column_consistency": true,
    "standardize_column_formats": true
  }
}
```

**Response:**
```json
{
  "success": true,
  "repair_log": [
    {"action": "Textual Number Conversion", "details": "...", "status": "success", "confidence": 0.95},
    {"action": "Date Standardisation", "details": "...", "status": "success", "confidence": 0.87}
  ],
  "repaired_shape": {"rows": 498, "columns": 12},
  "original_shape": {"rows": 500, "columns": 12},
  "columns_preserved": true
}
```

---

### `POST /api/evaluate`

```json
{ "session_id": "uuid-string" }
```

**Response:**
```json
{
  "success": true,
  "before": {"accuracy": 0.81, "f1_weighted": 0.79, ...},
  "after":  {"accuracy": 0.88, "f1_weighted": 0.87, ...},
  "comparison": {
    "improvement": {
      "accuracy": {"before": 0.81, "after": 0.88, "delta": 0.07, "improved": true}
    },
    "statistical_significance": {
      "Random Forest": {"p_value": 0.012, "significant_at_0.05": true}
    }
  }
}
```

---

### `GET /api/download_repaired?session_id=<uuid>`

Returns the repaired CSV as a file download. Served directly from the in-memory DataFrame (not from disk) to guarantee freshness. Includes cache-busting headers.

---

### `GET /api/session_status?session_id=<uuid>`

```json
{
  "exists": true,
  "filename": "data.csv",
  "has_diagnostics": true,
  "has_repair": true,
  "has_evaluation": false
}
```

---

## Frontend UI

The entire frontend lives in [`templates/index.html`](templates/index.html) — a single self-contained file with no build step, no npm, no bundler.

**Tech used:**
- Vanilla JavaScript (ES6+) — all API calls, DOM updates, state management
- Google Fonts — Space Mono, Syne, Inter
- CSS custom properties for theming (dark/light mode toggle)
- Inline base64 chart images from the server

**UI features:**
- Drag-and-drop CSV upload zone
- Live data preview table (first 5 rows)
- Animated pipeline navigation (steps lock/unlock as you progress)
- Splash screen on load
- Toast notifications for success/error feedback
- Progress overlay with step-by-step status during long operations
- Full dark/light theme toggle
- Responsive layout down to 480px

---

## Health Scoring System

The health score is a 0–100 number computed from the severity scores of all 10 diagnostic checks.

```mermaid
flowchart LR
    A["Each check produces\na severity score\nnone=0 · low=1 · medium=2 · high=3"]
    B["Sum all severity scores\n÷ (num_checks × 3)\n= penalty ratio"]
    C["score = 100 − (penalty_ratio × 100)"]
    D{"Score range"}
    E["A ≥ 80"]
    F["B ≥ 65"]
    G["C ≥ 50"]
    H["D ≥ 35"]
    I["F < 35"]

    A --> B --> C --> D
    D --> E
    D --> F
    D --> G
    D --> H
    D --> I
```

The radar chart in the UI visualises each check's severity as an inverted axis (higher on the chart = healthier).

---

## Repair Pipeline — Detailed

The repair order is not arbitrary. Each step depends on the previous:

```mermaid
sequenceDiagram
    participant App as app.py
    participant R as DatasetRepair

    App->>R: run_auto_repair(df, diagnostics)
    Note over R: Snapshot original column list

    R->>R: Step 0a — convert_textual_numbers()
    Note over R: Must run BEFORE title-casing<br/>or "two hundred" becomes "Two Hundred"

    R->>R: Step 0b — normalise_categoricals()
    Note over R: strip() + title() on all object cols

    R->>R: Step 1 — enforce_column_consistency()
    Note over R: Coerce mixed-type cols to numeric<br/>if ≥40% values are numeric strings

    R->>R: Step 2 — standardize_dates()
    Note over R: Vote-based DD/MM vs MM/DD<br/>4 post-checks before applying

    R->>R: Step 3 — impute_missing_hierarchical()
    Note over R: L1 group → L2 global → L3 sentinel

    R->>R: Step 4 — remove_duplicates()
    Note over R: Exact row deduplication only

    R->>R: Step 5 — cap_outliers_adaptive()
    Note over R: IQR capping, only if severity medium/high

    R->>R: Step 6 — fix_skewed_distributions()
    Note over R: log1p, re-checks skewness live<br/>skips columns already stable

    R->>R: Step 7 — balance_classes()
    Note over R: Oversampling only, no column changes

    R->>R: _assert_columns_preserved()
    Note over R: Raises RuntimeError if column list changed

    R-->>App: repaired_df, repair_log, versions
```

---

## Model Evaluation — Detailed

```mermaid
flowchart TD
    A["Upload original df"] --> B["prepare_data()\nEncode categoricals\nFill NaN with median"]
    B --> C{"Task type?"}
    C -->|classification| D["StratifiedKFold 5-fold CV\non RF · LR · GB"]
    C -->|regression| E["KFold 5-fold CV\non RF · Linear Regression"]
    D --> F["Select best model by CV accuracy"]
    E --> G["Select best model by CV R²"]
    F --> H["80/20 train-test split\nFit best model\nCompute full metrics"]
    G --> H
    H --> I["before_results"]

    J["Upload repaired df"] --> K["Same pipeline\n→ after_results"]

    I --> L["compare_results()\nDelta per metric\nPaired t-test on CV arrays"]
    K --> L
    L --> M["comparison dict\n+ comparison chart"]
```

---

## Session Management

Sessions are stored in a module-level dict in `app.py`. Each session holds:

```python
sessions[session_id] = {
    'filepath':     str,           # path to uploaded CSV on disk
    'filename':     str,           # original filename
    'df':           pd.DataFrame,  # original parsed DataFrame
    'uploaded_at':  str,           # ISO timestamp
    'created_ts':   float,         # Unix timestamp for TTL
    # added after diagnose:
    'diagnostics':  dict,
    'charts':       dict,
    # added after repair:
    'repaired_df':  pd.DataFrame,
    'repair_log':   list,
    'repaired_path': str,
    # added after evaluate:
    'evaluation':   dict,
}
```

Sessions expire after 1 hour. Expiry is checked lazily on each new upload via `_expire_sessions()`.

> For production use, replace the in-memory dict with Redis or a database-backed session store.

---

## Configuration

| Setting | Location | Default | Notes |
|---------|----------|---------|-------|
| `SECRET_KEY` | `app.py` line 26 | `'adrf-fyp-2024-secret'` | Replace with env var for any deployment |
| `MAX_CONTENT_LENGTH` | `app.py` line 25 | `50 MB` | Max CSV upload size |
| `SESSION_TTL_SECONDS` | `app.py` line 29 | `3600` (1 hour) | In-memory session lifetime |
| Port | `app.py` last line | `5000` | Change via `app.run(port=XXXX)` |
| Debug mode | `app.py` last line | `True` | Set to `False` for production |
