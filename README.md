# ProgrammingForAI
Programming For AI

## Notebooks (run in Google Colab)

| Notebook | What it does |
|---|---|
| `notebooks/01_data_collection.ipynb` | Downloads the five raw datasets to the shared Drive folder `data/raw/` |
| `notebooks/02_data_checks.ipynb` | Checks the raw data and writes a report to `outputs/data_checks/` on Drive |
| `notebooks/03_load_raw_to_sqlite.ipynb` | Loads the raw data unchanged into `data/database/pai_project.db` on Drive |
| `notebooks/04_clean_and_match.ipynb` | Cleans the data, matches planning permissions to commencement notices and writes processed tables back to the database |
| `notebooks/05_build_features.ipynb` | Builds the model features, target and train/valid/test split (`model_features` table and `data/processed/model_features.csv.gz`) |
| `notebooks/06_models_and_error_analysis.ipynb` | Baselines, random forest, gradient boosting, survival models, ablation, error analysis and figures (`outputs/figures/`) |

Data stays on Google Drive; see `data/README.md` for sources and licences.
