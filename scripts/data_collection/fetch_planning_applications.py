import csv
import os
import sys

from common import (dataset_dir, get, gzip_file, personal_columns, split_if_large,
                    utc_now, write_manifest)

NAME = "planning_applications"
LAYER_URL = ("https://services.arcgis.com/NzlPQPKn5QF9v2US/arcgis/rest/services/"
             "IrishPlanningApplications/FeatureServer/0")
PAGE_SIZE = 2000
OUT_SR = 2157


def fetch_fields():
    meta = get(LAYER_URL, params={"f": "json"}).json()
    return [field["name"] for field in meta["fields"]]


def fetch_count():
    params = {"where": "1=1", "returnCountOnly": "true", "f": "json"}
    return get(LAYER_URL + "/query", params=params).json()["count"]


def fetch_page(last_object_id):
    params = {
        "where": f"OBJECTID > {last_object_id}",
        "outFields": "*",
        "orderByFields": "OBJECTID ASC",
        "resultRecordCount": PAGE_SIZE,
        "returnGeometry": "true",
        "outSR": OUT_SR,
        "f": "json",
    }
    payload = get(LAYER_URL + "/query", params=params).json()
    if "error" in payload:
        raise RuntimeError(payload["error"])
    records = []
    for feature in payload.get("features", []):
        record = feature["attributes"]
        x, y = point_from_geometry(feature.get("geometry"))
        if x is not None and not record.get("ITMEasting"):
            record["ITMEasting"], record["ITMNorthing"] = round(x, 2), round(y, 2)
        records.append(record)
    return records


def point_from_geometry(geometry):
    if not geometry:
        return None, None
    if "x" in geometry and "y" in geometry and geometry["x"] is not None:
        return geometry["x"], geometry["y"]
    points = geometry.get("points") or [p for ring in geometry.get("rings", []) for p in ring]
    points = [p for p in points if p and len(p) >= 2]
    if not points:
        return None, None
    return sum(p[0] for p in points) / len(points), sum(p[1] for p in points) / len(points)


def main():
    out_dir = dataset_dir(NAME)
    retrieved_at = utc_now()
    fields = fetch_fields()
    dropped = personal_columns(fields)
    kept = [f for f in fields if f not in dropped]
    expected = fetch_count()

    csv_path = os.path.join(out_dir, "planning_applications.csv")
    rows, last_id, with_xy = 0, -1, 0
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=kept, extrasaction="ignore")
        writer.writeheader()
        while True:
            page = fetch_page(last_id)
            if not page:
                break
            writer.writerows(page)
            rows += len(page)
            with_xy += sum(1 for record in page if record.get("ITMEasting"))
            last_id = max(record["OBJECTID"] for record in page)
            print(f"{NAME}: {rows:,}/{expected:,}", end="\r", flush=True)
    print()
    print(f"{NAME}: {with_xy:,} of {rows:,} rows have coordinates")

    parts = split_if_large(gzip_file(csv_path))
    write_manifest(out_dir, {
        "dataset": "National Planning Application Database (NPAD)",
        "publisher": "Department of Housing, Local Government and Heritage",
        "source": LAYER_URL,
        "access": "ArcGIS REST API, paged by OBJECTID",
        "licence": "CC BY 4.0",
        "retrieved_at_utc": retrieved_at,
        "rows": rows,
        "rows_reported_by_api": expected,
        "dropped_personal_columns": dropped,
        "date_fields_format": "milliseconds since 1970-01-01 UTC",
        "coordinates": "ITMEasting / ITMNorthing (EPSG:2157), filled from the feature geometry",
        "rows_with_coordinates": with_xy,
        "output_parts": [os.path.basename(p) for p in parts],
    })
    if rows != expected:
        print(f"WARNING: downloaded {rows} rows but API reported {expected}", file=sys.stderr)


if __name__ == "__main__":
    main()
