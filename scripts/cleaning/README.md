# Cleaning and matching

Run by `notebooks/03_load_raw_to_sqlite.ipynb` and `notebooks/04_clean_and_match.ipynb`.

| File | Purpose |
|---|---|
| `load_raw.py` | Loads the raw files unchanged (all text) into `raw_*` tables and records each load in `ingestion_log` |
| `clean_and_match.py` | Cleans the raw tables, matches planning applications to BCMS notices, builds `permission_outcomes`, writes `data_quality_log` |
| `refs.py` | Council name and planning reference parsing |
| `spatial.py` | WGS84 to ITM conversion and point-in-polygon assignment of small areas |

## Rules

| Problem | Rule |
|---|---|
| Planning references written in different formats | Parsed to council + series letters + year + sequence: leading zeros dropped, Dublin City read as sequence/year, 8-digit Wexford numbers read as four-digit year + sequence, "P", "PL", "PD", "Reg Ref" prefixes removed |
| Several references in one BCMS field | Split on commas, semicolons, "&", "and" and spaced lists |
| BCMS cites An Bord Pleanala appeals | Appeal numbers matched to the planning `AppealRefNumber` |
| Same reference without the series letter | Matched only when unique within the council |
| Wrong matches | BCMS grant date compared with the planning grant date: within 60 days = high confidence; more = low (excluded from outcomes); commencement over 30 days before grant = low |
| Decisions written about 195 ways | Categorised as GRANTED, REFUSED, SPLIT, INVALID, WITHDRAWN, EXEMPT, OTHER |
| Application types written about 79 ways | Categorised as PERMISSION, RETENTION, PERMISSION_AND_RETENTION, OUTLINE, EXTENSION_OF_DURATION, PERMISSION_CONSEQUENT, SECTION_5, OTHER |
| Granted by the council but refused on appeal | Not a permission: `is_granted = 0` |
| Granted on appeal | Appeal decision date used as the final grant date; links checked against both the council and the appeal date |
| Granted but no grant date | Decision date used |
| No or invalid expiry date | Grant date + 5 years |
| Impossible dates | Before 1990 or more than a year after retrieval set to NULL (expiry allowed up to 12 years) |
| Duplicates | Exact duplicate rows dropped; same council + reference keeps the latest received |
| BCMS has one row per building type | Aggregated to one row per notice (`CN_Number`) |
| BCMS coordinates swapped or outside Ireland | Swapped back, or set to NULL |
| Emails and phone numbers in descriptions | Masked as `[email]` and `[phone]` |
| Census national total row ("Ireland") | Dropped |

## Analysis cohort (`permission_outcomes.in_cohort = 1`)

Granted applications that:

1. were granted from 2015 (BCMS started in March 2014) and from the first year the council's planning data covers (`council_coverage`);
2. were granted up to 2021, so the standard five-year window can have closed;
3. are buildable permissions (PERMISSION, PERMISSION_AND_RETENTION, PERMISSION_CONSEQUENT);
4. have at least one residential unit recorded, and a description that describes new homes (`describes_new_homes`): references to an existing, owned or served home are removed first, a home word must remain, and if works such as an extension or retention are also mentioned a new home must be named explicitly;
5. have an expiry date before the data was retrieved.

`activated` = a matched, high-confidence commencement notice on or before expiry (+30 days).
`months_to_commencement_or_censor` = months from grant to commencement, or to expiry for permissions never activated.

Councils that do not record residential units (Cork County, Dun Laoghaire-Rathdown, and most of Dublin City and South Dublin) are largely outside the cohort.
