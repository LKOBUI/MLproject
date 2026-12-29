# Feature Engineering Pipeline Generation System: Final Architecture

The pipeline turns one raw dataset into a set of model-ready datasets. Each dataset is described by one schema in `PipelineSchemas.json`. Every dataset must follow this implementation.

**Formula:** total datasets = M × E × T = 3 × 1 × 3 = **9**

- M = missing value treatment methods
- E = encoding methods
- T = feature transformation variants

---

## 1. Steps and dataset count

| Step | What happens | Datasets |
|---|---|---|
| 0. Config (user) | Write `configs/<dataset>.yaml`. List the categorical variables in `categorical_columns`, or write `[]` if there are none. If the key is missing, the run stops (`CategoricalConfigError`). | – |
| 1. Data validation + type identification | Basic cleaning: invalid values (e.g. `?`) and placeholders become missing; types are converted; each column gets a role (continuous regressor, categorical regressor, target, excluded). | **1** |
| 2. Duplicate detection | Exact duplicate rows are found and reported (the target is ignored when comparing). If any exist, the first copy is kept and the others are removed (R2.2). No new dataset. | **1** |
| 3. Categorical cleaning + train/test split | Your category mappings are applied. The rows are split into train and test. No new dataset. | **1** |
| 4. Missing value treatment | **Mean, median and mode** are each applied to the same cleaned dataset. Fill values come from the train rows only. | **3** (M01, M02, M03) |
| 5. Encoding | **One-Hot Encoding** (`drop='first'`, `sparse_output=False`, `handle_unknown='ignore'`) is applied once to each dataset from step 4. Ordinal and Label encoding are on hold. | **3** (×1) |
| 6. Feature transformation | Each encoded dataset gets 3 Box-Cox variants (see table below). Box-Cox goes on the continuous columns only, never on the one-hot columns. | **9** (3 × 3) |
| 7. Pipeline schema | `combiner.py` reads `planner.json` and `profile.json` and writes `PipelineSchemas.json`, one schema per dataset. | **9 schemas** |

### Feature transformation variants (step 6)

| ID | Regressors (X) | Target (y) |
|---|---|---|
| T11 | Box-Cox | none |
| T10 | none | Box-Cox |
| T01 | none | none (baseline) |

- **T12** (Box-Cox on both X and y) is **on hold** (R8.21). The tools are kept.
- **Box-Cox LLF** is **on hold** (R8.6). The tools are kept.
- The lambdas are fitted on the train rows only. Missing cells are left out of the fit, so the same lambdas are used for mean, median and mode.
- Each lambda is named `<variable>_lambda` (e.g. `horsepower_lambda`, `mpg_lambda`).

---

## 2. Data flow diagram

```
 configs/<dataset>.yaml   (categorical_columns: [...] or [])
            │
            ▼
 ┌─────────────────────────────────────┐
 │ 1 Data validation + Type identif.   │ ── 1 dataset
 └─────────────────────────────────────┘
            │
            ▼
 ┌─────────────────────────────────────┐
 │ 2 Duplicate detection               │ ── 1 dataset (report; exact copies dropped)
 └─────────────────────────────────────┘
            │
            ▼
 ┌─────────────────────────────────────┐
 │ 3 Categorical cleaning + train/test │ ── 1 dataset
 └─────────────────────────────────────┘
            │
            ▼
 ┌─────────────────────────────────────┐
 │ 4 Missing value treatment           │
 └─────────────────────────────────────┘
      ┌─────────┼─────────┐                 (no missing value → M00 only)
      ▼         ▼         ▼
     M01       M02       M03               ── 3 datasets
     mean     median     mode
      │         │         │
      ▼         ▼         ▼
 ┌─────────────────────────────────────┐
 │ 5 Encoding: One-Hot (drop='first')  │ ── 3 datasets (×1)
 └─────────────────────────────────────┘
      │         │         │
      ▼         ▼         ▼
 ┌─────────────────────────────────────┐
 │ 6 Box-Cox on continuous columns     │
 │   T11 = X only   T10 = y only       │
 │   T01 = none                        │ ── 3 × 3 = 9 datasets
 └─────────────────────────────────────┘
            │
            ▼
   PipelineSchemas.json  (9 schemas: M01-E01-T01 … M03-E01-T11)
```

---

## 3. Architecture diagram (files and scripts)

```
 configs/<dataset>.yaml          rules/rules.json + thresholds.json + registry.json
          │                                     │
          ▼                                     ▼
 ┌──────────────────────── run_pipeline.py (stages 1-5) ───────────────────────┐
 │                                                                              │
 │   profiler.py ──► profile.json   (FACTS: types, missing, duplicates,        │
 │                                   categories, positivity, skewness before)  │
 │                                                                              │
 │   executor.py ──► data B1, B2, B3, B5 (cleaned rows, train/test split)      │
 │                                                                              │
 │   planner.py  ──► planner.json   (CHOICES: M01-M03, E01, T01/T10/T11,       │
 │                                   <variable>_lambda, skewness/kurtosis       │
 │                                   before and after, plots)                   │
 └──────────────────────────────────────────────────────────────────────────────┘
          │  profile.json + planner.json
          ▼
     combiner.py (step 12, runs once) ──► PipelineSchemas.json (M × E × T)
          │
          ▼
     Executor / Models agent  (builds and trains the datasets)
```

| File | Role |
|---|---|
| `PipelineGenerator/configs/<dataset>.yaml` | Written by the user: file, target, categorical columns, read settings |
| `PipelineGenerator/rules/rules.json` | Every rule (R1.x … R12.x): what each step decides |
| `PipelineGenerator/rules/registry.json` | Every tool and its status (READY, TODO, ON HOLD) |
| `PipelineGenerator/rules/thresholds.json` | Numeric limits (e.g. UVR, normality alpha) |
| `PipelineGenerator/profiler.py` → `profile.json` | Facts measured on the data only; no choices, no lambdas |
| `PipelineGenerator/planner.py` → `planner.json` | Choices: methods, schema IDs, lambdas, metrics, plots |
| `PipelineGenerator/executor.py` | Applies the shared cleaning steps (B1 … B5) |
| `PipelineGenerator/combiner.py` → `PipelineSchemas.json` | Combines facts + choices into one schema per dataset; reads only, never changes planner.json or profile.json |
| `FeatureEngAgent/` | The tools: imputers, Box-Cox (`ApplyBoxCoxLambda`, `InverseBoxCox`), statistical validation, plots |

---

## 4. Schema structure

Schema ID: `M<missing>-E<encoding>-T<transformation>`, e.g. `M02-E01-T11` = median + One-Hot + Box-Cox on X.

Every schema has the same 6 steps, in Executor order:

| Order | Stage | Source |
|---|---|---|
| 1 | data_validation | shared |
| 2 | duplicates | shared |
| 3 | categorical_cleaning | shared |
| 4 | missing_treatment | M01 / M02 / M03 (fit on train, apply to test) |
| 5 | encoding | E01 One-Hot (fit on train, apply to test) |
| 6 | transformation | T01 / T10 / T11 (fixed lambdas on train and test; the one-hot columns are listed in `untouched_encoded_columns`) |

When y is transformed (T10), the step names `InverseBoxCox` and `mpg_lambda`, so predictions can be brought back to the original scale.

---

## 5. When the count is not 9

| Case | Effect | Total |
|---|---|---|
| No missing value | M00 only (no treatment) | 1 × 1 × 3 = **3** |
| No categorical regressor (`categorical_columns: []`) | E00 only (no encoding) | 3 × 1 × 3 = 9 |
| No regressor > 0 (Box-Cox needs positive values) | T11 removed | 3 × 1 × 2 = 6 |
| Target not continuous, or not > 0 | T10 removed | 3 × 1 × 2 = 6 |
| No eligible variable at all | T01 only | 3 × 1 × 1 = 3 |

---

## 6. Example: Auto MPG

- **Raw data:** 398 rows × 9 columns; 6 `?` in horsepower become missing; car_name is excluded; 0 duplicates.
- **Categorical:** cylinders, origin. One-Hot gives 6 columns (cylinders_4/5/6/8, origin_2/3); the reference categories are cylinders = 3 and origin = 1.
- **Continuous regressors:** displacement, horsepower, weight, acceleration, model_year. **Target:** mpg.
- **Datasets:** 3 × 1 × 3 = **9**, all distinct, `problems: []`.
- **End-to-end test:** all 172 checks passed.

---

## 7. Not implemented yet / on hold

- **On hold:** Ordinal and Label encoding; Box-Cox X + y (T12); Box-Cox LLF; KNN and regression imputation.
- **Not built:** Log, Square Root and Reciprocal transformations; outliers, multicollinearity and scaling in the schema; `validator.py`; an Executor stage that builds the 9 datasets.
- **Other datasets:** the other 5 configs need `categorical_columns` and a rerun to follow this implementation.
