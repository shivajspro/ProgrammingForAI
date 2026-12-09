import csv
import itertools
import json
import os

from common import dataset_dir, get, utc_now, write_manifest

NAME = "property_price_index"
TABLE = "HPM09"
URL = f"https://ws.cso.ie/public/api.restful/PxStat.Data.Cube_API.ReadDataset/{TABLE}/JSON-stat/2.0/en"


def flatten_jsonstat(dataset):
    dims = dataset["id"]
    labels = []
    for dim in dims:
        category = dataset["dimension"][dim]["category"]
        index = category["index"]
        codes = index if isinstance(index, list) else sorted(index, key=index.get)
        labels.append([(code, category.get("label", {}).get(code, code)) for code in codes])
    values = dataset["value"]
    if isinstance(values, dict):
        size = 1
        for n in dataset["size"]:
            size *= n
        values = [values.get(str(i)) for i in range(size)]
    header = []
    for dim in dims:
        header += [f"{dim}_code", dim]
    header.append("value")
    rows = []
    for combo, value in zip(itertools.product(*labels), values):
        row = []
        for code, label in combo:
            row += [code, label]
        row.append(value)
        rows.append(row)
    return header, rows


def main():
    out_dir = dataset_dir(NAME)
    retrieved_at = utc_now()
    payload = get(URL).json()
    with open(os.path.join(out_dir, f"{TABLE.lower()}_raw.json"), "w", encoding="utf-8") as handle:
        json.dump(payload, handle)

    header, rows = flatten_jsonstat(payload)
    with open(os.path.join(out_dir, f"{TABLE.lower()}.csv"), "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)

    write_manifest(out_dir, {
        "dataset": f"{TABLE} - Residential Property Price Index",
        "publisher": "Central Statistics Office (CSO)",
        "source": URL,
        "access": "CSO PxStat REST API (JSON-stat 2.0)",
        "licence": "CC BY 4.0",
        "retrieved_at_utc": retrieved_at,
        "rows": len(rows),
        "dimensions": payload.get("id"),
        "join_key": "Month and region to planning grant date and location",
    })
    print(f"{NAME}: {len(rows):,} rows")


if __name__ == "__main__":
    main()
