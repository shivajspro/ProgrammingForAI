import csv
import gzip
import os

from common import dataset_dir, download_file, gzip_file, split_if_large, utc_now, write_manifest

NAME = "census_small_areas"
SAPS_URL = "https://www.cso.ie/en/media/csoie/census/census2022/SAPS_2022_Small_Area_UR_171024.csv"
GLOSSARY_URL = ("https://www.cso.ie/en/media/csoie/census/census2022/"
                "Glossary_Saps_2022_REVISED_21102024.xlsx")


def main():
    out_dir = dataset_dir(NAME)
    retrieved_at = utc_now()

    csv_path = download_file(SAPS_URL, os.path.join(out_dir, "saps_2022_small_areas.csv"))
    download_file(GLOSSARY_URL, os.path.join(out_dir, "saps_2022_glossary.xlsx"))
    gz_path = gzip_file(csv_path)

    with gzip.open(gz_path, "rt", encoding="utf-8-sig", errors="replace", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        rows = sum(1 for _ in reader)

    parts = split_if_large(gz_path)
    write_manifest(out_dir, {
        "dataset": "Census 2022 Small Area Population Statistics (SAPS)",
        "publisher": "Central Statistics Office (CSO)",
        "source": SAPS_URL,
        "access": "Bulk CSV download",
        "licence": "CC BY 4.0",
        "retrieved_at_utc": retrieved_at,
        "rows": rows,
        "columns": len(header),
        "join_key": "Small area code (GEOGID) to small_area_boundaries SA_GEOGID_2022",
        "output_parts": [os.path.basename(p) for p in parts],
    })
    print(f"{NAME}: {rows:,} small areas, {len(header)} columns")


if __name__ == "__main__":
    main()
