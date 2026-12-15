# Predicting the Non-Commencement of Irish Housing Developments Using Open Data and Machine Learning

Programming for AI project, National College of Ireland.

**Research question:** can open data predict, at the moment of grant, which Irish residential planning permissions will lapse without construction starting? How long do the others take to start, and which data sources carry the signal?

The pipeline links five open datasets (planning applications, building commencement notices, Census 2022 small areas, small-area boundaries and the house price index). It stores the raw data in SQLite, cleans and links it in code, writes processed tables back to the database, and trains and evaluates classification and survival models.

## Environment

| Item | Value |
|---|---|
| Runtime | Python 3 in Google Colab (also tested locally with pandas 3.0 and scikit-learn 1.9) |
| Dependencies | `requirements.txt`: requests, pandas, NumPy, Matplotlib, scikit-learn, openpyxl |
| Database | SQLite (Python `sqlite3`, no server) |
| Storage | Google Drive folder `Colab Notebooks/Programming for AI Project/` |
| Random seed | 42 |

Installation (done automatically by each notebook):

```bash
pip install -r requirements.txt
```

## Configuration

Each notebook looks for the project folder at `MyDrive/Colab Notebooks/Programming for AI Project` (or `MyDrive/Programming for AI Project`). There are no other settings. The project owner creates the folder once by setting `CREATE_PROJECT_FOLDER = True` in notebook 01; teammates add a shortcut to the shared folder in their My Drive.

## Where the data lives

The code is in this repository. The data is not: the raw files, the SQLite database (`pai_project.db`, about 1.1 GB) and the figures are kept in the project owner's Google Drive folder `Colab Notebooks/Programming for AI Project/`, because they are too big for Git. That folder is private, so the raw data is included in the submission ZIP instead.

To rerun the project from the ZIP:

1. Create the folder `Colab Notebooks/Programming for AI Project/` in your own My Drive.
2. Copy the raw data folder from the ZIP into it as `data/raw/`, keeping the dataset subfolders and their `manifest.json` files.
3. Run notebooks 03 → 06 in Colab. They rebuild `data/database/pai_project.db` and all result tables from the raw files (about four minutes). Notebooks 01 and 02 are only needed to download fresh data.

Without Colab, point `DATA` and `DB` at local paths instead (see "Running without Colab" below).

## Execution order

Open each notebook in Colab from GitHub and click **Runtime → Run all**, in this order:

| # | Notebook | Inputs | Outputs | Time |
|---|---|---|---|---|
| 01 | `notebooks/01_data_collection.ipynb` | Public APIs and files | `data/raw/<dataset>/` + `manifest.json` (source, licence, retrieval time, SHA-256) | < 10 min |
| 02 | `notebooks/02_data_checks.ipynb` | `data/raw/` | `outputs/data_checks/data_check_report.md`, samples; optional `outputs/transfer/` split copies | ~5 min |
| 03 | `notebooks/03_load_raw_to_sqlite.ipynb` | `data/raw/` | `data/database/pai_project.db`: `raw_*` tables, `ingestion_log` | ~5 min |
| 04 | `notebooks/04_clean_and_match.ipynb` | raw tables | `clean_*`, `planning_bcms_links`, `council_coverage`, `permission_outcomes`, `data_quality_log` | ~5 min |
| 05 | `notebooks/05_build_features.ipynb` | clean tables | `model_features` table + `data/processed/model_features.csv.gz` | ~2 min |
| 06 | `notebooks/06_models_and_error_analysis.ipynb` | `model_features` | result tables (below) + `outputs/figures/*.png` | ~2 min |
| 07 | `notebooks/07_demo_walkthrough.ipynb` | database (read-only) | Demo for the video: live API calls, live reference parsing and new-homes rule, traces one permission from raw API row to prediction, retrains the models live and checks they reproduce the stored results; saves nothing | ~2 min |
| 08 | `notebooks/08_web_app.ipynb` | database (read-only copy) | Web app (Gradio 6) with the same four tabs, opened through a temporary public link for presenting; code in `scripts/demo/app.py`; run locally with `pip install "gradio>=6,<7"` then `python scripts/demo/app.py --db $DB`; saves nothing | ~2 min |

Each notebook pulls the latest code, reads its inputs from Drive or SQLite and writes its outputs back, so any stage can be rerun on its own. Only one person should write to the database at a time.

### Running without Colab

```bash
pip install -r requirements.txt
export DATA=/path/to/raw DB=/path/to/pai_project.db
PFAI_DATA_DIR=$DATA python scripts/data_collection/run_all.py
python scripts/data_quality/check_raw_data.py --data-dir $DATA --out-dir outputs/data_checks
python scripts/cleaning/load_raw.py --data-dir $DATA --db $DB
python scripts/cleaning/clean_and_match.py --db $DB
python scripts/features/build_features.py --db $DB --csv data/processed/model_features.csv.gz
python scripts/models/train_models.py --db $DB --figures outputs/figures
```

## Database

| Table | Key | Content |
|---|---|---|
| `raw_planning_applications`, `raw_bcms_notices`, `raw_census_small_areas`, `raw_small_area_boundaries`, `raw_property_price_index` | `raw_row_id` | Source files loaded unchanged (all text) |
| `ingestion_log` | `id` | Source, licence, retrieval time, rows, checksum per load |
| `clean_planning_applications` | `application_id` | Standard council, parsed reference, decision/type categories, dates, units, ITM coordinates, `sa_code` |
| `clean_bcms_notices` | `notice_number` | One row per commencement notice, dates, units, coordinates, `sa_code` |
| `clean_bcms_references` | `notice_number` | Each planning or appeal reference found in a notice |
| `planning_bcms_links` | `notice_number` + `application_id` | Matches with method and grant-date confidence |
| `council_coverage` | `council_key` | First year covered by each council's planning data |
| `permission_outcomes` | `application_id` | Every granted application: first commencement, `activated`, months to commencement or censoring, `in_cohort`, exclusion reason |
| `clean_census_small_areas` | `sa_code` | Census 2022 statistics (national total row removed) |
| `clean_property_price_index` | `month`, `series_code` | Monthly index and % changes |
| `model_features` | `application_id` | 48 grant-time features, target, survival time, `split` |
| `data_quality_log` | – | Every cleaning rule, rows affected, action |

Join keys are indexed. The cleaning and matching rules are documented in `scripts/cleaning/README.md`.

## Reproducing the report's results

All tables and figures in the report are read from tables written by notebook 06 (`scripts/models/train_models.py`):

| Report item | Database table / file |
|---|---|
| Model comparison (baselines, RF, gradient boosting) | `model_metrics` (split = 'test'), `model_tuning` |
| Bootstrap CIs, paired differences, top-risk lift, label sensitivity | `robustness_results` |
| Ablation by feature group | `ablation_results`, `outputs/figures/ablation_pr_auc.png` |
| Survival models | `survival_metrics`, `km_curves`, `outputs/figures/km_activation_by_size.png` |
| Error and subgroup analysis | `error_breakdown`, `error_examples`, `test_predictions` |
| Feature importance | `feature_importance`, `outputs/figures/feature_importance.png` |
| Calibration | `outputs/figures/calibration_gradient_boosting.png` |
| Cleaning rules and counts | `data_quality_log` |
| Cohort selection | `permission_outcomes` (`exclusion_reason`) |

Example query:

```sql
SELECT model, roc_auc, pr_auc, brier, precision, recall FROM model_metrics WHERE split = 'test';
```

Re-running notebook 01 downloads the current version of each dataset, so counts can change. The manifests in `data/<dataset>/manifest.json` record the checksums of the files behind the report (retrieved 9 December 2026).

## Data and licences

All five datasets are published under CC BY 4.0; sources and access details are in `data/README.md`. Data files stay on Google Drive, not in Git. Applicant names and addresses are dropped at download, and contact details in free text are masked during cleaning.

## Commit messages

```
message : {what was added, max 150 characters}
pushed By : {name}
email : {student email}
student Number : {student number}
```
