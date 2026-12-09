import gzip
import hashlib
import json
import os
import re
import shutil
import time
from datetime import datetime, timezone

import requests

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA_DIR = os.environ.get("PFAI_DATA_DIR") or os.path.join(ROOT, "data")
MAX_PART_BYTES = 95 * 1024 * 1024
HEADERS = {"User-Agent": "NCI-ProgrammingForAI-student-project/1.0"}

PERSONAL_COLUMN_PATTERN = re.compile(
    r"(forename|surname|firstname|first_name|lastname|last_name|full_name|"
    r"applicantaddress|applicant_address|owner_?(name|address|email|phone)|"
    r"email|e_mail|phone|telephone|"
    r"mobile|contact|signature|registration_no|_name$|^name$)",
    re.IGNORECASE,
)


def dataset_dir(name):
    path = os.path.join(DATA_DIR, name)
    os.makedirs(path, exist_ok=True)
    return path


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def get(url, params=None, stream=False, retries=5, timeout=120):
    last_error = None
    for attempt in range(1, retries + 1):
        try:
            response = requests.get(url, params=params, headers=HEADERS, stream=stream, timeout=timeout)
            if response.status_code == 202:
                time.sleep(10 * attempt)
                continue
            response.raise_for_status()
            return response
        except requests.RequestException as error:
            last_error = error
            time.sleep(5 * attempt)
    raise RuntimeError(f"Failed to download {url}: {last_error}")


def download_file(url, destination, params=None):
    with get(url, params=params, stream=True) as response:
        with open(destination, "wb") as handle:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    handle.write(chunk)
    return destination


def gzip_file(source, destination=None, remove_source=True):
    destination = destination or source + ".gz"
    with open(source, "rb") as src, gzip.open(destination, "wb", compresslevel=9) as dst:
        shutil.copyfileobj(src, dst, length=1024 * 1024)
    if remove_source:
        os.remove(source)
    return destination


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def split_if_large(path, max_bytes=MAX_PART_BYTES):
    size = os.path.getsize(path)
    if size <= max_bytes:
        return [path]
    parts = []
    with open(path, "rb") as handle:
        index = 1
        while True:
            block = handle.read(max_bytes)
            if not block:
                break
            part_path = f"{path}.part{index:02d}"
            with open(part_path, "wb") as out:
                out.write(block)
            parts.append(part_path)
            index += 1
    os.remove(path)
    return parts


def join_parts(first_part_path, destination):
    base = first_part_path.rsplit(".part", 1)[0]
    directory = os.path.dirname(base) or "."
    prefix = os.path.basename(base) + ".part"
    parts = sorted(p for p in os.listdir(directory) if p.startswith(prefix))
    with open(destination, "wb") as out:
        for part in parts:
            with open(os.path.join(directory, part), "rb") as handle:
                shutil.copyfileobj(handle, out)
    return destination


def personal_columns(columns):
    return [c for c in columns if PERSONAL_COLUMN_PATTERN.search(str(c))]


def write_manifest(directory, payload):
    files = []
    for name in sorted(os.listdir(directory)):
        path = os.path.join(directory, name)
        if os.path.isfile(path) and name not in ("manifest.json", "README.md"):
            files.append({"file": name, "bytes": os.path.getsize(path), "sha256": sha256(path)})
    payload = dict(payload)
    payload["files"] = files
    payload["retrieved_at_utc"] = payload.get("retrieved_at_utc") or utc_now()
    with open(os.path.join(directory, "manifest.json"), "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
    return payload
