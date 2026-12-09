import argparse
import gzip
import hashlib
import json
import os
import sqlite3
import sys
from datetime import datetime, timezone

import pandas as pd

RAW_TABLES = {
    "raw_planning_applications": ("planning_applications", "planning_applications.csv.gz"),
    "raw_bcms_notices": ("bcms_commencements", "bcms_commencements_completions.csv.gz"),
    "raw_census_small_areas": ("census_small_areas", "saps_2022_small_areas.csv.gz"),
    "raw_property_price_index": ("property_price_index", "hpm09.csv"),
}
BOUNDARY_TABLE = ("raw_small_area_boundaries", "small_area_boundaries", "small_areas_2022_generalised_20m.geojson.gz")


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve(directory, name):
    path = os.path.join(directory, name)
    if os.path.exists(path):
        return path
    parts = sorted(p for p in os.listdir(directory) if p.startswith(name + ".part"))
    if not parts:
        raise FileNotFoundError(path)
    joined = os.path.join("/tmp", name)
    with open(joined, "wb") as out:
        for part in parts:
            with open(os.path.join(directory, part), "rb") as handle:
                out.write(handle.read())
    return joined


def manifest_for(directory):
    path = os.path.join(directory, "manifest.json")
    return json.load(open(path)) if os.path.exists(path) else {}


def log_load(con, table, dataset, path, manifest, rows):
    expected = next((f["sha256"] for f in manifest.get("files", []) if f["file"] == os.path.basename(path)), None)
    actual = sha256(path)
    con.execute(
        "INSERT INTO ingestion_log (table_name, dataset, source_url, licence, retrieved_at_utc, file, sha256, "
        "sha256_matches_manifest, rows_loaded, loaded_at_utc) VALUES (?,?,?,?,?,?,?,?,?,?)",
        (table, manifest.get("dataset", dataset), manifest.get("source"), manifest.get("licence"),
         manifest.get("retrieved_at_utc"), os.path.basename(path), actual,
         None if expected is None else int(expected == actual), rows, utc_now()))
    if expected is not None and expected != actual:
        print(f"WARNING: {path} does not match its manifest checksum", file=sys.stderr)


def load_csv(con, table, path):
    con.execute(f"DROP TABLE IF EXISTS {table}")
    rows = 0
    for chunk in pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""], chunksize=50000):
        chunk.insert(0, "raw_row_id", range(rows + 1, rows + 1 + len(chunk)))
        chunk.to_sql(table, con, if_exists="append", index=False)
        rows += len(chunk)
    con.execute(f"CREATE UNIQUE INDEX idx_{table}_row ON {table}(raw_row_id)")
    return rows


def load_boundaries(con, table, path):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        data = json.load(handle)
    records = []
    for i, feature in enumerate(data["features"], start=1):
        record = {"raw_row_id": i}
        record.update({k: None if v is None else str(v) for k, v in (feature.get("properties") or {}).items()})
        record["geometry_geojson"] = json.dumps(feature.get("geometry"))
        records.append(record)
    frame = pd.DataFrame(records)
    con.execute(f"DROP TABLE IF EXISTS {table}")
    frame.to_sql(table, con, index=False)
    con.execute(f"CREATE UNIQUE INDEX idx_{table}_row ON {table}(raw_row_id)")
    crs = (data.get("crs") or {}).get("properties", {}).get("name")
    return len(frame), crs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--db", required=True)
    args = parser.parse_args()

    con = sqlite3.connect(args.db)
    con.execute("""CREATE TABLE IF NOT EXISTS ingestion_log (
        id INTEGER PRIMARY KEY AUTOINCREMENT, table_name TEXT, dataset TEXT, source_url TEXT, licence TEXT,
        retrieved_at_utc TEXT, file TEXT, sha256 TEXT, sha256_matches_manifest INTEGER, rows_loaded INTEGER,
        loaded_at_utc TEXT)""")

    for table, (folder, filename) in RAW_TABLES.items():
        directory = os.path.join(args.data_dir, folder)
        path = resolve(directory, filename)
        rows = load_csv(con, table, path)
        log_load(con, table, folder, path, manifest_for(directory), rows)
        con.commit()
        print(f"{table}: {rows:,} rows")

    table, folder, filename = BOUNDARY_TABLE
    directory = os.path.join(args.data_dir, folder)
    path = resolve(directory, filename)
    rows, crs = load_boundaries(con, table, path)
    log_load(con, table, folder, path, manifest_for(directory), rows)
    con.execute("CREATE TABLE IF NOT EXISTS dataset_notes (table_name TEXT PRIMARY KEY, note TEXT)")
    con.execute("INSERT OR REPLACE INTO dataset_notes VALUES (?, ?)", (table, f"geometry_geojson in {crs}"))
    con.commit()
    print(f"{table}: {rows:,} features ({crs})")
    con.execute("VACUUM")
    con.close()
    print(f"Raw database written: {args.db} ({os.path.getsize(args.db) / 1e6:,.0f} MB)")


if __name__ == "__main__":
    main()
