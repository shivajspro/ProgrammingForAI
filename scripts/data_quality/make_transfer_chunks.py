import argparse
import hashlib
import json
import os
import shutil
from datetime import datetime, timezone

CHUNK_BYTES = 9 * 1000 * 1000
DATA_EXTENSIONS = (".gz", ".csv", ".json", ".xlsx")


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def split(path, out_dir, chunk_bytes):
    name = os.path.basename(path)
    if os.path.getsize(path) <= chunk_bytes:
        shutil.copy(path, os.path.join(out_dir, name))
        return [name]
    parts = []
    with open(path, "rb") as handle:
        index = 1
        while True:
            block = handle.read(chunk_bytes)
            if not block:
                break
            part = f"{name}.part{index:02d}"
            with open(os.path.join(out_dir, part), "wb") as out:
                out.write(block)
            parts.append(part)
            index += 1
    return parts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--chunk-mb", type=float, default=CHUNK_BYTES / 1e6)
    parser.add_argument("datasets", nargs="*")
    args = parser.parse_args()
    chunk_bytes = int(args.chunk_mb * 1e6)

    entries = []
    for dataset in sorted(os.listdir(args.data_dir)):
        source_dir = os.path.join(args.data_dir, dataset)
        if not os.path.isdir(source_dir) or (args.datasets and dataset not in args.datasets):
            continue
        target_dir = os.path.join(args.out_dir, dataset)
        if os.path.exists(target_dir):
            shutil.rmtree(target_dir)
        os.makedirs(target_dir)
        for name in sorted(os.listdir(source_dir)):
            path = os.path.join(source_dir, name)
            if not os.path.isfile(path) or not name.endswith(DATA_EXTENSIONS):
                continue
            parts = split(path, target_dir, chunk_bytes)
            entries.append({"dataset": dataset, "file": name, "bytes": os.path.getsize(path),
                            "sha256": sha256(path), "parts": parts})
            print(f"{dataset}/{name}: {len(parts)} part(s)")

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "transfer_manifest.json"), "w") as handle:
        json.dump({"created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                   "chunk_bytes": chunk_bytes, "files": entries}, handle, indent=2)
    print(f"Wrote {sum(len(e['parts']) for e in entries)} parts to {args.out_dir}")


if __name__ == "__main__":
    main()
