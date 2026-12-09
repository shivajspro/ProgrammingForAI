# Data

Raw datasets for the project "Which planning permissions never get built?".

| Folder | Dataset | Publisher | Access | Licence |
|---|---|---|---|---|
| `planning_applications/` | National Planning Application Database (NPAD) | Department of Housing, Local Government and Heritage | ArcGIS REST API | CC BY 4.0 |
| `bcms_commencements/` | Building Commencement and Completion Data 2014 - Present | National Building Control and Market Surveillance Office | Bulk CSV | CC BY 4.0 |
| `census_small_areas/` | Census 2022 Small Area Population Statistics | Central Statistics Office | Bulk CSV | CC BY 4.0 |
| `small_area_boundaries/` | CSO Small Areas 2022, Generalised 20m | Tailte Eireann | GeoJSON / ArcGIS REST API | CC BY 4.0 |
| `property_price_index/` | HPM09 Residential Property Price Index | Central Statistics Office | PxStat REST API | CC BY 4.0 |

## Download

```bash
pip install -r requirements.txt
python scripts/data_collection/run_all.py
```

A single dataset: `python scripts/data_collection/run_all.py fetch_bcms_commencements`

Each folder gets a `manifest.json` with the source URL, licence, retrieval time, row count, SHA-256 of every file and any columns removed.

## Notes

- Applicant and owner names, addresses and contact details are removed at download, before anything is saved, so no personal data is committed to this public repository.
- Large files are gzip-compressed. Files over 95 MB are split into `.partNN` pieces to stay under GitHub's 100 MB limit. Rejoin with `common.join_parts()`.
- NPAD date fields are milliseconds since 1970-01-01 UTC. NPAD coordinates are ITM (EPSG:2157); BCMS coordinates are latitude/longitude.
