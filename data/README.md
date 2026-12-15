# Data

Raw datasets for the project "Predicting the Non-Commencement of Irish Housing Developments Using Open Data and Machine Learning".

| Folder | Dataset | Publisher | Access | Licence |
|---|---|---|---|---|
| `planning_applications/` | National Planning Application Database (NPAD) | Department of Housing, Local Government and Heritage | ArcGIS REST API | CC BY 4.0 |
| `bcms_commencements/` | Building Commencement and Completion Data 2014 - Present | National Building Control Office | Bulk CSV | CC BY 4.0 |
| `census_small_areas/` | Census 2022 Small Area Population Statistics | Central Statistics Office | Bulk CSV | CC BY 4.0 |
| `small_area_boundaries/` | CSO Small Areas 2022, Generalised 20m | Tailte Eireann | GeoJSON / ArcGIS REST API | CC BY 4.0 |
| `property_price_index/` | HPM09 Residential Property Price Index | Central Statistics Office | PxStat REST API | CC BY 4.0 |

## Where the data lives

The data files are stored in the shared Google Drive folder `Programming for AI Project/data/raw/<dataset>/`, not in Git. This repository keeps only each dataset's `README.md` and `manifest.json` (source, licence, retrieval time, row count, file checksums).

## Download

In Google Colab: open `notebooks/01_data_collection.ipynb` and run all cells. It downloads into the Drive folder and copies the manifests back into this repository.

Locally (saves into `data/` in this repository, ignored by Git):

```bash
pip install -r requirements.txt
python scripts/data_collection/run_all.py
```

To save somewhere else, set `PFAI_DATA_DIR`, for example `PFAI_DATA_DIR=/path/to/data/raw`.

A single dataset: `python scripts/data_collection/run_all.py fetch_bcms_commencements`

Each folder gets a `manifest.json` with the source URL, licence, retrieval time, row count, SHA-256 of every file and any columns removed.

## Notes

- Applicant and owner names, addresses and contact details are removed at download, before anything is saved, so no personal data is committed to this public repository.
- Large files are gzip-compressed. Files over 95 MB are split into `.partNN` pieces to stay under GitHub's 100 MB limit. Rejoin with `common.join_parts()`.
- NPAD date fields are milliseconds since 1970-01-01 UTC. NPAD coordinates are ITM (EPSG:2157); BCMS coordinates are latitude/longitude.
