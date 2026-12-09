import csv
import gzip
import os
import sys

from common import (dataset_dir, download_file, personal_columns, split_if_large,
                    utc_now, write_manifest)

NAME = "bcms_commencements"
BASE = "https://data.nbco.gov.ie/dataset/2704a333-874d-46f5-b3bc-3673766bf816/resource"
CSV_URL = f"{BASE}/0774e781-7af8-46da-b623-872e74cf541e/download/buildingscnscccs.csv"
DOCS = {
    "commencement_notice_fields.pdf": f"{BASE}/1c7bfa5a-1a08-4fbf-949d-a4a5014a7968/download/"
    "20211207-nbcmp-odp-data-collected-form-of-commencement-notice-and-online-assessment-f03.pdf",
    "completion_certificate_fields.pdf": f"{BASE}/89deb20c-cfe2-4c4d-8a6a-3f1e9315adfb/download/"
    "20211222-nbcmp-odp-data-collected-certificate-of-compliance-on-compeltion-d02.pdf",
}


def main():
    csv.field_size_limit(sys.maxsize)
    out_dir = dataset_dir(NAME)
    retrieved_at = utc_now()

    raw_path = os.path.join(out_dir, "_download.tmp")
    download_file(CSV_URL, raw_path)
    for filename, url in DOCS.items():
        download_file(url, os.path.join(out_dir, filename))

    gz_path = os.path.join(out_dir, "bcms_commencements_completions.csv.gz")
    rows = 0
    with open(raw_path, "r", encoding="utf-8-sig", errors="replace", newline="") as src:
        reader = csv.reader(src)
        header = next(reader)
        dropped = personal_columns(header)
        keep_idx = [i for i, col in enumerate(header) if col not in dropped]
        with gzip.open(gz_path, "wt", encoding="utf-8", newline="", compresslevel=9) as dst:
            writer = csv.writer(dst)
            writer.writerow([header[i] for i in keep_idx])
            for row in reader:
                writer.writerow([row[i] if i < len(row) else "" for i in keep_idx])
                rows += 1
    os.remove(raw_path)

    parts = split_if_large(gz_path)
    write_manifest(out_dir, {
        "dataset": "Building Commencement and Completion Data 2014 - Present (BCMS)",
        "publisher": "National Building Control and Market Surveillance Office",
        "source": CSV_URL,
        "access": "Bulk CSV download",
        "licence": "CC BY 4.0",
        "retrieved_at_utc": retrieved_at,
        "rows": rows,
        "columns_kept": len(keep_idx),
        "dropped_personal_columns": dropped,
        "join_key": "CN_Planning_Permission_Number + LocalAuthority (fallback: CN_LAT/CN_LNG)",
        "output_parts": [os.path.basename(p) for p in parts],
    })
    print(f"{NAME}: {rows:,} rows, dropped {len(dropped)} personal columns")


if __name__ == "__main__":
    main()
