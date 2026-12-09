import json
import os

from common import dataset_dir, download_file, get, gzip_file, split_if_large, utc_now, write_manifest

NAME = "small_area_boundaries"
HUB_URL = ("https://data-osi.opendata.arcgis.com/api/download/v1/items/"
           "9472cff586d74f2ba3c240d4344c5720/geojson?layers=0")
LAYER_URL = ("https://services-eu1.arcgis.com/BuS9rtTsYEV5C0xh/arcgis/rest/services/"
             "SMALL_AREA_2022_Genralised_20m_view/FeatureServer/0")
PAGE_SIZE = 1000


def fetch_from_layer(path):
    features, offset = [], 0
    while True:
        params = {
            "where": "1=1",
            "outFields": "*",
            "outSR": 4326,
            "resultOffset": offset,
            "resultRecordCount": PAGE_SIZE,
            "orderByFields": "OBJECTID ASC",
            "f": "geojson",
        }
        page = get(LAYER_URL + "/query", params=params).json()
        batch = page.get("features", [])
        if not batch:
            break
        features.extend(batch)
        offset += len(batch)
        print(f"{NAME}: {offset:,}", end="\r", flush=True)
    print()
    with open(path, "w", encoding="utf-8") as handle:
        json.dump({"type": "FeatureCollection", "features": features}, handle)
    return len(features), LAYER_URL


def main():
    out_dir = dataset_dir(NAME)
    retrieved_at = utc_now()
    path = os.path.join(out_dir, "small_areas_2022_generalised_20m.geojson")
    try:
        download_file(HUB_URL, path)
        with open(path, encoding="utf-8") as handle:
            count, source = len(json.load(handle)["features"]), HUB_URL
    except Exception as error:
        print(f"Hub download failed ({error}); falling back to the FeatureServer API")
        count, source = fetch_from_layer(path)

    parts = split_if_large(gzip_file(path))
    write_manifest(out_dir, {
        "dataset": "CSO Small Areas - National Statistical Boundaries - 2022 - Generalised 20m",
        "publisher": "Tailte Eireann",
        "source": source,
        "access": "GeoJSON download (fallback: ArcGIS REST API)",
        "licence": "CC BY 4.0",
        "retrieved_at_utc": retrieved_at,
        "features": count,
        "join_key": "SA_GEOGID_2022 / SA_PUB2022 to census_small_areas; spatial join to planning and BCMS points",
        "output_parts": [os.path.basename(p) for p in parts],
    })
    print(f"{NAME}: {count:,} small area polygons")


if __name__ == "__main__":
    main()
