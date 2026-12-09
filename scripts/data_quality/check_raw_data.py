import argparse
import gzip
import hashlib
import json
import os
import re
import shutil
import sys
import unicodedata
from datetime import datetime, timezone

import numpy as np
import pandas as pd

DATASETS = {
    "planning": "planning_applications",
    "bcms": "bcms_commencements",
    "saps": "census_small_areas",
    "boundaries": "small_area_boundaries",
    "rppi": "property_price_index",
}
ITM_BOX = (400000, 800000, 490000, 980000)
LATLNG_BOX = (51.2, 55.6, -10.8, -5.2)
NOISE_WORDS = r"\b(PLANNING|PERMISSION|PERM|REG|REF|REFERENCE|NO|NUMBER|FILE|APPLICATION|APP)\b\.?"
EXEMPT_PATTERN = r"exempt|n/?a\b|none|not applicable|section ?5|no planning|pre.?63|pre.?1963|unknown|tbc"
GRANT_POSITIVE = r"GRANT|CONDITIONAL|APPROV|PERMISSION GRANTED"
GRANT_NEGATIVE = r"REFUS|INVALID|WITHDRAW|EXEMPT|NOT REQUIRED|DECLINE"
EMAIL_PATTERN = r"[\w.+-]+@[\w-]+\.[a-z]{2,}"
PHONE_PATTERN = r"(?:\+353|\b0)\s?\(?\d{1,2}\)?[\s-]?\d{3}[\s-]?\d{3,4}\b"


class Report:
    def __init__(self):
        self.lines = []
        self.issues = []
        self.summary = {}

    def h(self, level, text):
        self.lines += ["", "#" * level + " " + text, ""]

    def p(self, text):
        self.lines.append(text)

    def kv(self, key, value):
        self.lines.append(f"- **{key}:** {value}")

    def table(self, frame, max_rows=40):
        if frame is None or len(frame) == 0:
            self.lines.append("_(none)_")
            return
        frame = frame.head(max_rows)
        cols = [str(c) for c in frame.columns]
        self.lines.append("| " + " | ".join(cols) + " |")
        self.lines.append("|" + "---|" * len(cols))
        for row in frame.itertuples(index=False):
            cells = [fmt(v) for v in row]
            self.lines.append("| " + " | ".join(cells) + " |")
        self.lines.append("")

    def flag(self, level, dataset, message):
        self.issues.append({"level": level, "dataset": dataset, "message": message})
        self.lines.append(f"> **{level}** - {message}")

    def text(self):
        order = {"FAIL": 0, "WARN": 1, "INFO": 2}
        head = ["# Raw data check report", "", f"Generated {utc_now()}", "", "## Issues found", ""]
        if not self.issues:
            head.append("No issues found.")
        for issue in sorted(self.issues, key=lambda i: order[i["level"]]):
            head.append(f"- **{issue['level']}** [{issue['dataset']}] {issue['message']}")
        return "\n".join(head + self.lines) + "\n"


def fmt(value):
    if isinstance(value, (bool, np.bool_)):
        return "yes" if value else "no"
    if isinstance(value, float):
        if np.isnan(value):
            return ""
        return f"{value:,.2f}" if abs(value) < 1e6 else f"{value:,.0f}"
    if isinstance(value, (int, np.integer)):
        return f"{value:,}"
    text = str(value).replace("|", "/").replace("\n", " ")
    return text[:70] + ("..." if len(text) > 70 else "")


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def pct(part, whole):
    return round(100.0 * part / whole, 2) if whole else 0.0


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def find_col(frame, candidates=(), pattern=None, exclude=None):
    lower = {c.lower(): c for c in frame.columns}
    for cand in candidates:
        if cand.lower() in lower:
            return lower[cand.lower()]
    if pattern:
        for col in frame.columns:
            if re.search(pattern, col, re.IGNORECASE) and not (exclude and re.search(exclude, col, re.IGNORECASE)):
                return col
    return None


def read_csv(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""], low_memory=False)


def clean_str(series):
    return series.astype("string").str.strip().replace("", pd.NA)


def shape(value):
    if value is None or pd.isna(value):
        return ""
    text = re.sub(r"[A-Za-z]+", "A", str(value).strip())
    return re.sub(r"\d+", "9", text)


def norm_la(value):
    if value is None or pd.isna(value):
        return None
    text = unicodedata.normalize("NFKD", str(value)).encode("ascii", "ignore").decode().lower()
    text = re.sub(r"[^a-z ]", " ", text.replace("&", " and "))
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r" city and county council$| city and county$", "", text)
    text = re.sub(r" county council$| co council$| county$", "", text)
    text = re.sub(r" city council$", " city", text)
    text = re.sub(r" council$", "", text)
    text = re.sub(r"^county |^co ", "", text)
    return text.strip() or None


def split_refs(value):
    if value is None or pd.isna(value):
        return []
    parts = re.split(r"[,;&+\n]|\band\b|\s{2,}", str(value), flags=re.IGNORECASE)
    return [p.strip() for p in parts if re.search(r"\d", p)]


def key_alnum(ref):
    text = re.sub(NOISE_WORDS, " ", str(ref).upper())
    return re.sub(r"[^A-Z0-9]", "", text) or None


def key_digits(ref):
    digits = re.sub(r"\D", "", str(ref)).lstrip("0")
    return digits or None


def parse_epoch_ms(series):
    numbers = pd.to_numeric(series, errors="coerce")
    return pd.to_datetime(numbers, unit="ms", errors="coerce")


def parse_text_dates(series):
    values = clean_str(series)
    present = values.notna().sum()
    best = None
    for fmt_ in ["ISO8601", "%d/%m/%Y", "%d/%m/%Y %H:%M:%S", "%d/%m/%Y %H:%M", "%d-%m-%Y", "%Y%m%d"]:
        try:
            parsed = pd.to_datetime(values, errors="coerce", format=fmt_)
        except (TypeError, ValueError):
            continue
        if best is None or parsed.notna().sum() > best.notna().sum():
            best = parsed
        if parsed.notna().sum() >= 0.99 * present:
            return parsed
    rest = values[best.isna() & values.notna()] if best is not None else values
    try:
        extra = pd.to_datetime(rest, errors="coerce", dayfirst=True, format="mixed")
    except (TypeError, ValueError):
        extra = pd.to_datetime(rest, errors="coerce", dayfirst=True)
    if best is None:
        return extra
    return best.fillna(extra)


def date_summary(name, raw, parsed, retrieved):
    present = raw.notna().sum()
    valid = parsed.notna().sum()
    too_old = (parsed < pd.Timestamp("1960-01-01")).sum()
    future = (parsed > retrieved + pd.Timedelta(days=366)).sum()
    return {
        "column": name,
        "present": int(present),
        "parsed": int(valid),
        "unparsed": int(present - valid),
        "min": parsed.min(),
        "max": parsed.max(),
        "before_1960": int(too_old),
        "over_1y_future": int(future),
    }


def column_profile(frame, hide_values=r"descr|address|name|proposal|location"):
    rows = []
    total = len(frame)
    for col in frame.columns:
        series = frame[col]
        non_null = int(series.notna().sum())
        top = ""
        if not re.search(hide_values, col, re.IGNORECASE):
            counts = series.value_counts(dropna=True).head(3)
            top = "; ".join(f"{str(k)[:25]} ({v:,})" for k, v in counts.items())
        rows.append({
            "column": col,
            "filled_%": pct(non_null, total),
            "distinct": int(series.nunique(dropna=True)),
            "top values": top,
        })
    return pd.DataFrame(rows)


def personal_data_scan(frame, report, dataset):
    rows = []
    for col in frame.columns:
        series = frame[col].dropna().astype(str)
        if series.empty or not series.str.contains(r"[A-Za-z@]", regex=True).any():
            continue
        emails = int(series.str.contains(EMAIL_PATTERN, case=False, regex=True).sum())
        phones = int(series.str.contains(PHONE_PATTERN, regex=True).sum())
        if emails or phones:
            rows.append({"column": col, "rows_with_email": emails, "rows_with_phone_like": phones})
    scan = pd.DataFrame(rows)
    report.p("Counts only; matching values are not printed.")
    report.table(scan)
    if not scan.empty and scan["rows_with_email"].sum() > 0:
        report.flag("WARN", dataset, f"Email addresses found in free text ({int(scan['rows_with_email'].sum()):,} rows). Mask them during cleaning.")
    if not scan.empty and scan["rows_with_phone_like"].sum() > 0:
        report.flag("INFO", dataset, f"Phone-like numbers in free text ({int(scan['rows_with_phone_like'].sum()):,} rows); some may be references. Mask during cleaning.")


def check_integrity(data_dir, report):
    report.h(2, "1. File integrity (manifest vs files on Drive)")
    rows = []
    manifests = {}
    for key, folder in DATASETS.items():
        directory = os.path.join(data_dir, folder)
        manifest_path = os.path.join(directory, "manifest.json")
        if not os.path.exists(manifest_path):
            report.flag("FAIL", folder, "manifest.json missing - dataset not downloaded")
            continue
        manifest = json.load(open(manifest_path))
        manifests[key] = manifest
        for entry in manifest.get("files", []):
            path = os.path.join(directory, entry["file"])
            exists = os.path.exists(path)
            ok_size = exists and os.path.getsize(path) == entry["bytes"]
            ok_hash = ok_size and sha256(path) == entry["sha256"]
            rows.append({"dataset": folder, "file": entry["file"], "MB": entry["bytes"] / 1e6,
                         "exists": exists, "size_ok": ok_size, "sha256_ok": ok_hash})
            if not ok_hash:
                report.flag("FAIL", folder, f"{entry['file']} is missing or does not match its manifest checksum")
    report.table(pd.DataFrame(rows))
    return manifests


def resolve_data_file(directory, name):
    path = os.path.join(directory, name)
    if os.path.exists(path):
        return path
    parts = sorted(p for p in os.listdir(directory) if p.startswith(name + ".part"))
    if not parts:
        return None
    joined = os.path.join("/tmp", name)
    with open(joined, "wb") as out:
        for part in parts:
            with open(os.path.join(directory, part), "rb") as handle:
                shutil.copyfileobj(handle, out)
    return joined


def check_planning(data_dir, manifest, retrieved, report, samples_dir):
    name = "planning_applications"
    report.h(2, "2. Planning applications (NPAD)")
    path = resolve_data_file(os.path.join(data_dir, name), "planning_applications.csv.gz")
    if not path:
        report.flag("FAIL", name, "data file not found")
        return None
    df = read_csv(path)
    report.kv("Rows", f"{len(df):,} (manifest {manifest.get('rows', 0):,})")
    report.kv("Columns", f"{len(df.columns)}: {', '.join(df.columns)}")
    if len(df) != manifest.get("rows"):
        report.flag("FAIL", name, "row count differs from manifest")
    if len(df) < 1000:
        report.flag("FAIL", name, "fewer than 1,000 records")

    cols = {
        "id": find_col(df, ["OBJECTID"]),
        "la": find_col(df, ["PlanningAuthority"], r"authority"),
        "ref": find_col(df, ["ApplicationNumber"], r"applicationnum|app.*num"),
        "decision": find_col(df, ["Decision"], r"^decision$"),
        "status": find_col(df, ["ApplicationStatus"], r"status"),
        "type": find_col(df, ["ApplicationType"], r"applicationtype"),
        "received": find_col(df, ["ReceivedDate"], r"receiv.*date"),
        "decided": find_col(df, ["DecisionDate"], r"^decisiondate"),
        "granted": find_col(df, ["GrantDate"], r"grant.*date"),
        "expiry": find_col(df, ["ExpiryDate"], r"expir.*date"),
        "units": find_col(df, ["NumResidentialUnits"], r"resid.*unit"),
        "east": find_col(df, ["ITMEasting"], r"east"),
        "north": find_col(df, ["ITMNorthing"], r"north"),
        "one_off": find_col(df, ["OneOffHouse"], r"oneoff"),
    }
    report.kv("Columns used", ", ".join(f"{k}={v}" for k, v in cols.items()))
    missing = [k for k, v in cols.items() if v is None]
    if missing:
        report.flag("WARN", name, f"expected columns not found: {', '.join(missing)}")

    report.h(3, "2.1 Column profile")
    report.table(column_profile(df), max_rows=80)

    report.h(3, "2.2 Keys and duplicates")
    if cols["id"]:
        dup_ids = int(df[cols["id"]].duplicated().sum())
        report.kv("Duplicate OBJECTID", f"{dup_ids:,}")
        if dup_ids:
            report.flag("FAIL", name, f"{dup_ids:,} duplicate OBJECTID values (paging overlap?)")
    report.kv("Exact duplicate rows (all columns except OBJECTID)",
              f"{int(df.drop(columns=[c for c in [cols['id']] if c]).duplicated().sum()):,}")
    if cols["la"] and cols["ref"]:
        df["_la"] = df[cols["la"]].map(norm_la)
        df["_ref_alnum"] = df[cols["ref"]].map(lambda v: key_alnum(v) if pd.notna(v) else None)
        dup = df.duplicated(["_la", "_ref_alnum"], keep=False) & df["_ref_alnum"].notna()
        report.kv("Rows sharing authority + application number", f"{int(dup.sum()):,} ({pct(dup.sum(), len(df))}%)")
        if dup.sum():
            report.flag("WARN", name, f"{int(dup.sum()):,} rows share an authority + application number; deduplicate (keep latest) in cleaning")
        report.kv("Missing application number", f"{int(df[cols['ref']].isna().sum()):,}")

    if cols["la"]:
        report.h(3, "2.3 Planning authorities")
        counts = df[cols["la"]].value_counts(dropna=False).rename_axis("authority").reset_index(name="rows")
        report.kv("Distinct authorities", len(counts))
        report.table(counts, max_rows=40)
        if len(counts) < 31:
            report.flag("WARN", name, f"only {len(counts)} planning authorities (expected 31)")

    if cols["decision"]:
        report.h(3, "2.4 Decisions")
        report.table(df[cols["decision"]].value_counts(dropna=False).rename_axis("decision").reset_index(name="rows"), max_rows=30)
    if cols["status"]:
        report.table(df[cols["status"]].value_counts(dropna=False).rename_axis("status").reset_index(name="rows"), max_rows=15)
    if cols["type"]:
        report.table(df[cols["type"]].value_counts(dropna=False).rename_axis("application type").reset_index(name="rows"), max_rows=15)

    report.h(3, "2.5 Dates")
    date_cols = [c for c in df.columns if re.search(r"date", c, re.IGNORECASE)]
    summaries = []
    for col in date_cols:
        parsed = parse_epoch_ms(df[col])
        if parsed.notna().sum() == 0 and df[col].notna().sum() > 0:
            parsed = parse_text_dates(df[col])
        df["_d_" + col] = parsed
        summaries.append(date_summary(col, df[col], parsed, retrieved))
    report.table(pd.DataFrame(summaries))
    for s in summaries:
        if s["unparsed"]:
            report.flag("WARN", name, f"{s['column']}: {s['unparsed']:,} values could not be parsed as dates")
        future = 0 if re.search(r"expir", s["column"], re.IGNORECASE) else s["over_1y_future"]
        if future or s["before_1960"]:
            report.flag("WARN", name, f"{s['column']}: {s['before_1960']:,} dates before 1960, {s['over_1y_future']:,} over a year in the future")

    def d(key):
        return df.get("_d_" + cols[key]) if cols[key] else None

    order_rows = []
    pairs = [("received", "decided"), ("decided", "granted"), ("granted", "expiry"), ("received", "granted")]
    for a, b in pairs:
        da, db = d(a), d(b)
        if da is None or db is None:
            continue
        both = da.notna() & db.notna()
        bad = both & (db < da)
        gap = (db - da).dt.days[both]
        order_rows.append({"check": f"{a} <= {b}", "rows_with_both": int(both.sum()), "violations": int(bad.sum()),
                           "median_days": float(gap.median()) if len(gap) else np.nan,
                           "p95_days": float(gap.quantile(0.95)) if len(gap) else np.nan})
        if bad.sum() > 0.01 * max(both.sum(), 1):
            report.flag("WARN", name, f"{int(bad.sum()):,} rows where {b} is before {a}")
    report.p("Date order checks:")
    report.table(pd.DataFrame(order_rows))
    if d("granted") is not None and d("expiry") is not None:
        years = ((d("expiry") - d("granted")).dt.days / 365.25).round()
        report.p("Permission duration (expiry minus grant, years):")
        report.table(years.value_counts().head(12).rename_axis("years").reset_index(name="rows"))

    report.h(3, "2.6 Grants by year (censoring check)")
    grant_date = d("granted") if d("granted") is not None else d("decided")
    if grant_date is None:
        grant_date = pd.Series(pd.NaT, index=df.index)
    is_grant = pd.Series(False, index=df.index)
    if cols["decision"]:
        dec = df[cols["decision"]].fillna("").str.upper().str.strip()
        negative = dec.str.contains(GRANT_NEGATIVE, regex=True)
        is_grant = (dec.str.contains(GRANT_POSITIVE, regex=True) | grant_date.notna()) & ~negative
        report.p("Decision values counted as grants (top 15):")
        report.table(dec[is_grant].value_counts().head(15).rename_axis("decision").reset_index(name="rows"))
    df["_is_grant"] = is_grant
    df["_grant_date"] = grant_date
    report.kv("Rows with a grant decision", f"{int(is_grant.sum()):,} ({pct(is_grant.sum(), len(df))}%)")
    report.kv("Grants with no grant/decision date", f"{int((is_grant & grant_date.isna()).sum()):,}")
    by_year = grant_date[is_grant].dt.year.dropna().astype(int).astype(str).value_counts().sort_index()
    report.table(by_year.rename_axis("grant year").reset_index(name="grants"), max_rows=40)
    if d("expiry") is not None:
        expired = is_grant & (d("expiry") < retrieved)
        report.kv("Grants already expired at retrieval", f"{int(expired.sum()):,} ({pct(expired.sum(), is_grant.sum())}% of grants)")

    if cols["units"]:
        report.h(3, "2.7 Residential units")
        units = pd.to_numeric(df[cols["units"]], errors="coerce")
        df["_units"] = units
        report.kv("Missing / non-numeric", f"{int(units.isna().sum()):,} ({pct(units.isna().sum(), len(df))}%)")
        report.kv("Zero", f"{int((units == 0).sum()):,}")
        report.kv("Negative", f"{int((units < 0).sum()):,}")
        report.kv("Greater than 0", f"{int((units > 0).sum()):,}")
        q = units[units > 0].quantile([0.5, 0.9, 0.99, 0.999]).round(1).to_dict()
        report.kv("Quantiles of units > 0 (50/90/99/99.9%)", q)
        report.kv("Max", units.max())
        big = int((units > 1000).sum())
        report.kv("Rows with more than 1,000 units", big)
        if (units < 0).sum():
            report.flag("WARN", name, "negative unit counts")
        bands = pd.cut(units[is_grant & (units > 0)], [0, 1, 4, 9, 49, 199, 1e9],
                       labels=["1", "2-4", "5-9", "10-49", "50-199", "200+"])
        report.p("Granted applications by unit band:")
        report.table(bands.value_counts().sort_index().rename_axis("units").reset_index(name="grants"))

    if cols["east"] and cols["north"]:
        report.h(3, "2.8 Coordinates (ITM)")
        east = pd.to_numeric(df[cols["east"]], errors="coerce")
        north = pd.to_numeric(df[cols["north"]], errors="coerce")
        missing = east.isna() | north.isna() | (east == 0) | (north == 0)
        inside = east.between(ITM_BOX[0], ITM_BOX[1]) & north.between(ITM_BOX[2], ITM_BOX[3])
        outside = ~missing & ~inside
        df["_east"], df["_north"] = east.where(inside), north.where(inside)
        report.kv("Missing or zero", f"{int(missing.sum()):,} ({pct(missing.sum(), len(df))}%)")
        report.kv("Outside Ireland bounding box", f"{int(outside.sum()):,}")
        report.kv("Missing for grants", f"{pct((missing & is_grant).sum(), is_grant.sum())}%")
        if cols["la"]:
            miss_la = df.assign(_m=missing).groupby(cols["la"])["_m"].mean().mul(100).round(1).sort_values(ascending=False)
            report.p("Share of rows with no usable coordinates, by authority (worst 10):")
            report.table(miss_la.head(10).rename_axis("authority").reset_index(name="missing_%"))
        if missing.mean() > 0.10:
            report.flag("WARN", name, f"{pct(missing.sum(), len(df))}% of rows have no coordinates; spatial fallback join will miss them")

    if cols["ref"]:
        report.h(3, "2.9 Application number formats")
        shapes = df[cols["ref"]].map(shape)
        report.table(shapes.value_counts().head(15).rename_axis("shape (A=letters, 9=digits)").reset_index(name="rows"))
        if cols["la"]:
            per_la = (df.assign(_shape=shapes).groupby(cols["la"])["_shape"]
                      .agg(lambda s: "; ".join(f"{k} ({v:,})" for k, v in s.value_counts().head(3).items())))
            report.p("Top formats by authority:")
            report.table(per_la.rename_axis("authority").reset_index(name="top shapes"), max_rows=40)

    report.h(3, "2.10 Personal data scan")
    personal_data_scan(df[[c for c in df.columns if not c.startswith("_")]], report, name)

    sample = df[[c for c in df.columns if not c.startswith("_")]].sample(min(20000, len(df)), random_state=42)
    for col in sample.columns:
        if re.search(r"descr", col, re.IGNORECASE):
            sample[col] = sample[col].str.slice(0, 200)
    sample.to_csv(os.path.join(samples_dir, "planning_sample_20k.csv.gz"), index=False, compression="gzip")
    report.summary["planning"] = {"rows": len(df), "grants": int(is_grant.sum())}
    return df, cols


def check_bcms(data_dir, manifest, retrieved, report, samples_dir):
    name = "bcms_commencements"
    report.h(2, "3. Commencements and completions (BCMS)")
    path = resolve_data_file(os.path.join(data_dir, name), "bcms_commencements_completions.csv.gz")
    if not path:
        report.flag("FAIL", name, "data file not found")
        return None
    df = read_csv(path)
    report.kv("Rows", f"{len(df):,} (manifest {manifest.get('rows', 0):,})")
    report.kv("Columns", f"{len(df.columns)}: {', '.join(df.columns)}")
    if len(df) != manifest.get("rows"):
        report.flag("FAIL", name, "row count differs from manifest")

    cols = {
        "la": find_col(df, ["LocalAuthority", "Local_Authority", "CN_Local_Authority"], r"local.?auth|council"),
        "ref": find_col(df, ["CN_Planning_Permission_Number"], r"planning.*(perm|ref|num)"),
        "commenced": find_col(df, ["CN_Commencement_Date"], r"commenc.*date", exclude=r"submit|valid|propos"),
        "completed": find_col(df, ["CCC_Date_Validated"], r"(ccc|complet).*date"),
        "units": find_col(df, ["CN_Total_Number_of_Dwelling_Units", "CN_Number_of_Units"], r"(dwelling|resid).*unit|units"),
        "lat": find_col(df, ["CN_LAT", "LAT", "Latitude"], r"lat(itude)?$"),
        "lng": find_col(df, ["CN_LNG", "LNG", "Longitude"], r"(lng|lon|longitude)$"),
        "id": find_col(df, ["CN_ID", "ID", "CN_Notice_ID"], r"(^|_)id$"),
    }
    report.kv("Columns used", ", ".join(f"{k}={v}" for k, v in cols.items()))
    missing = [k for k, v in cols.items() if v is None]
    if missing:
        report.flag("WARN", name, f"expected columns not found: {', '.join(missing)}")

    report.h(3, "3.1 Column profile")
    report.table(column_profile(df), max_rows=120)

    report.h(3, "3.2 Keys and duplicates")
    report.kv("Exact duplicate rows", f"{int(df.duplicated().sum()):,}")
    if cols["id"]:
        report.kv(f"Duplicate {cols['id']}", f"{int(df[cols['id']].duplicated().sum()):,}")

    if cols["la"]:
        report.h(3, "3.3 Local authorities")
        counts = df[cols["la"]].value_counts(dropna=False).rename_axis("authority").reset_index(name="rows")
        report.kv("Distinct authorities", len(counts))
        report.table(counts, max_rows=40)

    report.h(3, "3.4 Categorical fields (notice type, use, status)")
    shown = 0
    for col in df.columns:
        if shown >= 14:
            break
        if re.search(r"type|class|purpose|opt|status|phase|use|category|protocol|stage|group", col, re.IGNORECASE):
            vc = df[col].value_counts(dropna=False)
            if 1 < len(vc) <= 60:
                report.p(f"**{col}**")
                report.table(vc.head(10).rename_axis("value").reset_index(name="rows"))
                shown += 1

    report.h(3, "3.5 Dates")
    summaries = []
    for col in [c for c in df.columns if re.search(r"date", c, re.IGNORECASE)]:
        parsed = parse_text_dates(df[col])
        if parsed.notna().sum() == 0 and df[col].notna().sum() > 0:
            parsed = parse_epoch_ms(df[col])
        df["_d_" + col] = parsed
        summaries.append(date_summary(col, df[col], parsed, retrieved))
    report.table(pd.DataFrame(summaries), max_rows=40)
    for s in summaries:
        if s["unparsed"] > 0.01 * max(s["present"], 1):
            report.flag("WARN", name, f"{s['column']}: {s['unparsed']:,} values could not be parsed as dates")
        if s["over_1y_future"] or s["before_1960"]:
            report.flag("WARN", name, f"{s['column']}: {s['before_1960']:,} dates before 1960, {s['over_1y_future']:,} over a year in the future")
    comm = df.get("_d_" + cols["commenced"]) if cols["commenced"] else None
    comp = df.get("_d_" + cols["completed"]) if cols["completed"] else None
    if comm is not None:
        report.p("Commencements by year:")
        report.table(comm.dt.year.dropna().astype(int).astype(str).value_counts().sort_index().rename_axis("year").reset_index(name="notices"))
    if comm is not None and comp is not None:
        both = comm.notna() & comp.notna()
        gap = (comp - comm).dt.days[both]
        report.kv("Rows with a completion date", f"{int(comp.notna().sum()):,} ({pct(comp.notna().sum(), len(df))}%)")
        report.kv("Completion before commencement", f"{int((both & (comp < comm)).sum()):,}")
        report.kv("Commencement to completion, median / p90 days", f"{gap.median():.0f} / {gap.quantile(0.9):.0f}" if len(gap) else "n/a")

    if cols["units"]:
        report.h(3, "3.6 Units")
        unit_cols = [c for c in df.columns if re.search(r"unit|dwelling", c, re.IGNORECASE)]
        rows = []
        for col in unit_cols:
            values = pd.to_numeric(df[col], errors="coerce")
            rows.append({"column": col, "numeric": int(values.notna().sum()), "zero": int((values == 0).sum()),
                         ">0": int((values > 0).sum()), "sum": float(values.sum()), "max": float(values.max())})
        report.table(pd.DataFrame(rows))
        df["_units"] = pd.to_numeric(df[cols["units"]], errors="coerce")

    if cols["lat"] and cols["lng"]:
        report.h(3, "3.7 Coordinates (lat/long)")
        lat = pd.to_numeric(df[cols["lat"]], errors="coerce")
        lng = pd.to_numeric(df[cols["lng"]], errors="coerce")
        missing = lat.isna() | lng.isna() | (lat == 0) | (lng == 0)
        inside = lat.between(LATLNG_BOX[0], LATLNG_BOX[1]) & lng.between(LATLNG_BOX[2], LATLNG_BOX[3])
        swapped = lng.between(LATLNG_BOX[0], LATLNG_BOX[1]) & lat.between(LATLNG_BOX[2], LATLNG_BOX[3])
        df["_lat"], df["_lng"] = lat.where(inside), lng.where(inside)
        report.kv("Missing or zero", f"{int(missing.sum()):,} ({pct(missing.sum(), len(df))}%)")
        report.kv("Outside Ireland", f"{int((~missing & ~inside).sum()):,}")
        report.kv("Lat/long swapped", f"{int(swapped.sum()):,}")
        if missing.mean() > 0.10:
            report.flag("WARN", name, f"{pct(missing.sum(), len(df))}% of rows have no coordinates")

    if cols["ref"]:
        report.h(3, "3.8 Planning permission number field")
        ref = clean_str(df[cols["ref"]])
        empty = ref.isna()
        no_digit = ~empty & ~ref.fillna("").str.contains(r"\d", regex=True)
        exempt = ~empty & ref.fillna("").str.contains(EXEMPT_PATTERN, case=False, regex=True)
        multi = ref.fillna("").map(lambda v: len(split_refs(v)) > 1)
        abp = ref.fillna("").str.contains(r"ABP|\bPL\s?\d{2}|\bSHD|An Bord", case=False, regex=True)
        report.kv("Empty", f"{int(empty.sum()):,} ({pct(empty.sum(), len(df))}%)")
        report.kv("No digits (e.g. 'N/A', 'exempt')", f"{int(no_digit.sum()):,}")
        report.kv("Exempt / not-applicable wording", f"{int(exempt.sum()):,}")
        report.kv("More than one reference in the field", f"{int(multi.sum()):,}")
        report.kv("An Bord Pleanala / SHD style references", f"{int(abp.sum()):,}")
        shapes = ref.map(shape)
        report.table(shapes.value_counts().head(15).rename_axis("shape").reset_index(name="rows"))
        report.p("Most common non-numeric values:")
        report.table(ref[no_digit].str.upper().value_counts().head(15).rename_axis("value").reset_index(name="rows"))

    report.h(3, "3.9 Personal data scan")
    personal_data_scan(df[[c for c in df.columns if not c.startswith("_")]], report, name)

    df[[c for c in df.columns if not c.startswith("_")]].sample(min(20000, len(df)), random_state=42).to_csv(
        os.path.join(samples_dir, "bcms_sample_20k.csv.gz"), index=False, compression="gzip")
    report.summary["bcms"] = {"rows": len(df)}
    return df, cols


def check_planning_bcms_join(planning, bcms, report, samples_dir):
    name = "join"
    report.h(2, "4. Planning to BCMS join test (key risk)")
    if planning is None or bcms is None:
        report.flag("FAIL", name, "join test skipped - one of the datasets is missing")
        return
    pdf, pc = planning
    bdf, bc = bcms
    if not (pc["la"] and pc["ref"] and bc["la"] and bc["ref"]):
        report.flag("FAIL", name, "authority or planning number column not found; join test skipped")
        return

    report.h(3, "4.1 Authority names")
    p_la = set(pdf["_la"].dropna())
    bdf["_la"] = bdf[bc["la"]].map(norm_la)
    b_la = set(bdf["_la"].dropna())
    report.kv("Authorities in both", len(p_la & b_la))
    report.kv("Only in planning", ", ".join(sorted(p_la - b_la)) or "none")
    report.kv("Only in BCMS", ", ".join(sorted(b_la - p_la)) or "none")
    if p_la - b_la or b_la - p_la:
        report.flag("WARN", name, "authority names do not line up between datasets; add a mapping in cleaning")

    pdf["_ref_digits"] = pdf[pc["ref"]].map(lambda v: key_digits(v) if pd.notna(v) else None)
    exploded = bdf[["_la", bc["ref"]]].copy()
    exploded["_row"] = bdf.index
    exploded["_part"] = exploded[bc["ref"]].map(split_refs)
    exploded = exploded.explode("_part").dropna(subset=["_part"])
    exploded["_alnum"] = exploded["_part"].map(key_alnum)
    exploded["_digits"] = exploded["_part"].map(key_digits)

    p_alnum = set(zip(pdf["_la"], pdf["_ref_alnum"]))
    p_digits = set(zip(pdf["_la"], pdf["_ref_digits"]))
    exploded["_m_alnum"] = [(a, k) in p_alnum for a, k in zip(exploded["_la"], exploded["_alnum"])]
    exploded["_m_digits"] = [(a, k) in p_digits for a, k in zip(exploded["_la"], exploded["_digits"])]

    digit_counts = pdf.dropna(subset=["_ref_digits"]).groupby(["_la", "_ref_digits"]).size()
    ambiguous = int((digit_counts > 1).sum())
    report.kv("Digit-only keys shared by more than one planning application (false-match risk)",
              f"{ambiguous:,} of {len(digit_counts):,}")

    report.h(3, "4.2 BCMS notices that find a planning application")
    with_ref = bdf.index.isin(exploded["_row"])
    m_alnum = bdf.index.isin(exploded.loc[exploded["_m_alnum"], "_row"])
    m_any = bdf.index.isin(exploded.loc[exploded["_m_alnum"] | exploded["_m_digits"], "_row"])
    report.kv("BCMS rows with a usable reference", f"{int(with_ref.sum()):,} ({pct(with_ref.sum(), len(bdf))}%)")
    report.kv("Matched on letters+digits key", f"{int(m_alnum.sum()):,} ({pct(m_alnum.sum(), with_ref.sum())}% of usable)")
    report.kv("Matched on either key", f"{int(m_any.sum()):,} ({pct(m_any.sum(), with_ref.sum())}% of usable)")
    per_permission = exploded.dropna(subset=["_alnum"]).groupby(["_la", "_alnum"])["_row"].nunique()
    report.kv("Distinct permissions referenced in BCMS", f"{len(per_permission):,}")
    report.kv("Permissions with more than one BCMS notice (phased / multi-building)",
              f"{int((per_permission > 1).sum()):,} ({pct((per_permission > 1).sum(), len(per_permission))}%)")

    report.h(3, "4.3 Granted planning applications that find a commencement")
    b_alnum = set(zip(exploded["_la"], exploded["_alnum"]))
    b_digits = set(zip(exploded["_la"], exploded["_digits"]))
    pdf["_c_alnum"] = [(a, k) in b_alnum for a, k in zip(pdf["_la"], pdf["_ref_alnum"])]
    pdf["_c_any"] = pdf["_c_alnum"] | pd.Series([(a, k) in b_digits for a, k in zip(pdf["_la"], pdf["_ref_digits"])], index=pdf.index)
    grants = pdf[pdf["_is_grant"]]
    year = grants["_grant_date"].dt.year
    units = grants["_units"] if "_units" in grants else pd.Series(np.nan, index=grants.index)
    scopes = {
        "All grants": pd.Series(True, index=grants.index),
        "Grants 2015-2021": year.between(2015, 2021),
        "Residential grants 2015-2021 (units > 0)": year.between(2015, 2021) & (units > 0),
        "Multi-unit grants 2015-2021 (units >= 2)": year.between(2015, 2021) & (units >= 2),
        "Grants 2022 onwards (still censored)": year >= 2022,
    }
    rows = []
    for label, mask in scopes.items():
        n = int(mask.sum())
        rows.append({"scope": label, "grants": n, "commenced_alnum_%": pct(grants.loc[mask, "_c_alnum"].sum(), n),
                     "commenced_any_key_%": pct(grants.loc[mask, "_c_any"].sum(), n)})
    report.table(pd.DataFrame(rows))
    report.p("A match means BCMS has a commencement notice for that permission. Unmatched grants mix truly unbuilt "
             "permissions with join failures, so per-authority rates below show where the key is broken.")
    report.summary["join"] = rows

    report.h(3, "4.4 Match rates by authority")
    scope = year.between(2015, 2021) & (units > 0)
    g = grants[scope].groupby("_la").agg(grants=("_c_any", "size"), commenced_pct=("_c_any", "mean"))
    g["commenced_pct"] = (g["commenced_pct"] * 100).round(1)
    b = pd.DataFrame({"_la": bdf["_la"], "usable": with_ref, "matched": m_any}).groupby("_la").agg(
        bcms_usable=("usable", "sum"), bcms_matched=("matched", "sum"))
    b["bcms_matched_pct"] = (100 * b["bcms_matched"] / b["bcms_usable"].replace(0, np.nan)).round(1)
    table = g.join(b, how="outer").reset_index().rename(columns={"_la": "authority"}).sort_values("commenced_pct")
    for col in ["grants", "bcms_usable", "bcms_matched"]:
        table[col] = table[col].astype("Int64")
    report.table(table, max_rows=40)
    weak = table[(table["grants"] >= 50) & (table["commenced_pct"] < 20)]
    for _, row in weak.iterrows():
        report.flag("WARN", name, f"{row['authority']}: only {row['commenced_pct']}% of residential grants matched - likely a reference-format problem")

    report.h(3, "4.5 Unmatched examples (public planning references only)")
    unmatched = exploded[~(exploded["_m_alnum"] | exploded["_m_digits"])]
    ex = unmatched.drop_duplicates(["_la", "_part"]).groupby("_la").head(5)[["_la", "_part"]].rename(columns={"_la": "authority", "_part": "bcms reference"})
    p_ex = pdf.groupby("_la").head(3)[["_la", pc["ref"]]].rename(columns={"_la": "authority", pc["ref"]: "planning example"})
    examples = ex.merge(p_ex.groupby("authority")["planning example"].agg(" / ".join).reset_index(), on="authority", how="left")
    examples.to_csv(os.path.join(samples_dir, "join_unmatched_examples.csv"), index=False)
    report.table(examples, max_rows=60)


def check_saps(data_dir, manifest, report, samples_dir):
    name = "census_small_areas"
    report.h(2, "5. Census 2022 small areas (SAPS)")
    path = resolve_data_file(os.path.join(data_dir, name), "saps_2022_small_areas.csv.gz")
    if not path:
        report.flag("FAIL", name, "data file not found")
        return None
    df = read_csv(path)
    report.kv("Rows x columns", f"{len(df):,} x {len(df.columns)} (manifest {manifest.get('rows', 0):,} x {manifest.get('columns', 0)})")
    key = find_col(df, ["GEOGID", "GUID"], r"geogid")
    report.kv("Key column", key)
    report.kv("First columns", ", ".join(df.columns[:8]))
    if key:
        report.kv("Duplicate keys", int(df[key].duplicated().sum()))
        report.kv("Key examples", ", ".join(df[key].head(5)))
        report.table(df[key].map(shape).value_counts().head(5).rename_axis("key shape").reset_index(name="rows"))
    numeric_cols = [c for c in df.columns if re.match(r"T\d+_", c)]
    values = df[numeric_cols].apply(pd.to_numeric, errors="coerce")
    non_numeric = int((values.isna() & df[numeric_cols].notna()).sum().sum())
    blanks = int(df[numeric_cols].isna().sum().sum())
    report.kv("Statistic columns (T*_)", len(numeric_cols))
    report.kv("Non-numeric cells in statistic columns", f"{non_numeric:,}")
    report.kv("Blank cells in statistic columns", f"{blanks:,}")
    report.kv("Negative cells", f"{int((values < 0).sum().sum()):,}")
    pop_col = find_col(df, ["T1_1AGETT"])
    if pop_col:
        total = values[pop_col].sum()
        report.kv("Total population (T1_1AGETT)", f"{total:,.0f} (Census 2022 published 5,149,139)")
        if abs(total - 5149139) > 5000:
            report.flag("WARN", name, f"population total {total:,.0f} differs from the published 5,149,139 - check for total/duplicate rows")
        report.kv("Small areas with population < 50", int((values[pop_col] < 50).sum()))
    glossary = os.path.join(data_dir, name, "saps_2022_glossary.xlsx")
    if os.path.exists(glossary):
        try:
            g = pd.read_excel(glossary)
            gcol = find_col(g, ["Column Names"], r"column")
            listed = set(g[gcol].dropna().astype(str).str.strip()) if gcol else set()
            undocumented = [c for c in numeric_cols if c not in listed]
            report.kv("Statistic columns not in glossary", f"{len(undocumented)} {undocumented[:10]}")
        except Exception as error:
            report.kv("Glossary", f"could not read: {error}")
    df.head(300).to_csv(os.path.join(samples_dir, "saps_first_300.csv"), index=False)
    return df, key


def check_boundaries(data_dir, manifest, report, samples_dir):
    name = "small_area_boundaries"
    report.h(2, "6. Small area boundaries (GeoJSON)")
    path = resolve_data_file(os.path.join(data_dir, name), "small_areas_2022_generalised_20m.geojson.gz")
    if not path:
        report.flag("FAIL", name, "data file not found")
        return None
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        data = json.load(handle)
    features = data.get("features", [])
    report.kv("Features", f"{len(features):,} (manifest {manifest.get('features', 0):,})")
    report.kv("CRS member", data.get("crs"))
    props = pd.DataFrame([f.get("properties") or {} for f in features])
    report.kv("Property columns", ", ".join(props.columns))
    geom_types = pd.Series([(f.get("geometry") or {}).get("type") for f in features]).value_counts(dropna=False)
    report.table(geom_types.rename_axis("geometry type").reset_index(name="features"))
    xs, ys = [], []
    for f in features[:: max(1, len(features) // 500)]:
        coords = (f.get("geometry") or {}).get("coordinates")
        while isinstance(coords, list) and coords and isinstance(coords[0], list) and isinstance(coords[0][0], list):
            coords = coords[0]
        if isinstance(coords, list):
            for pt in coords[:50]:
                if isinstance(pt, list) and len(pt) >= 2:
                    xs.append(pt[0])
                    ys.append(pt[1])
    if xs:
        report.kv("Coordinate range (sampled)", f"x {min(xs):.3f}..{max(xs):.3f}, y {min(ys):.3f}..{max(ys):.3f}")
        if max(abs(min(xs)), abs(max(xs))) > 1000:
            report.p("Coordinates look projected (metres), probably ITM.")
        else:
            report.p("Coordinates look like longitude/latitude (WGS84).")
    for col in props.columns:
        if re.search(r"GEOGID|GUID|PUB|SA_", col, re.IGNORECASE):
            report.kv(f"{col}", f"distinct {props[col].nunique():,}, duplicates {int(props[col].duplicated().sum()):,}, e.g. {list(props[col].head(3))}")
    props.to_csv(os.path.join(samples_dir, "boundary_properties.csv.gz"), index=False, compression="gzip")
    report.summary["boundaries"] = {"features": len(features)}
    return path, props


def check_saps_boundaries(saps, boundaries, report):
    report.h(2, "7. Census to boundaries key match")
    if saps is None or boundaries is None or saps[1] is None:
        report.flag("WARN", "census", "skipped - dataset or key missing")
        return
    sdf, skey = saps
    _, props = boundaries
    s_keys = set(sdf[skey].astype(str).str.strip())
    best = None
    rows = []
    for col in props.columns:
        if not re.search(r"GEOGID|GUID|PUB|SA_", col, re.IGNORECASE):
            continue
        b = props[col].astype(str).str.strip()
        variants = {"as is": b, "strip leading letter": b.str.replace(r"^[A-Za-z]", "", regex=True),
                    "add leading A": "A" + b}
        for label, values in variants.items():
            hits = len(s_keys & set(values))
            rows.append({"boundary column": col, "transform": label, "census keys matched": hits,
                         "census rows": len(s_keys), "boundary rows": len(values)})
            if best is None or hits > best[0]:
                best = (hits, col, label)
    report.table(pd.DataFrame(rows))
    if best:
        report.kv("Best key", f"{best[1]} ({best[2]}): {best[0]:,} of {len(s_keys):,} census areas")
        unmatched = sorted(s_keys - set(props[best[1]].astype(str).str.strip()))[:10] if best[2] == "as is" else []
        if unmatched:
            report.kv("Census keys with no boundary (first 10)", ", ".join(unmatched))
        if best[0] < len(s_keys) - 5:
            report.flag("WARN", "census", f"only {best[0]:,} of {len(s_keys):,} census small areas match a boundary")


def check_spatial(planning, bcms, boundaries, report):
    report.h(2, "8. Spatial join test (points to small areas)")
    if boundaries is None:
        report.flag("WARN", "spatial", "skipped - boundaries missing")
        return
    try:
        import geopandas as gpd
    except ImportError:
        report.p("geopandas not installed; skipped (it is pre-installed on Colab).")
        return
    try:
        areas = gpd.read_file("/vsigzip/" + boundaries[0])
        if areas.crs is None:
            areas = areas.set_crs(4326)
        report.kv("Boundary CRS", str(areas.crs))
        invalid = int((~areas.geometry.is_valid).sum())
        report.kv("Invalid polygons", invalid)
        areas = areas[[areas.columns[0], "geometry"]].to_crs(2157)
        rows = []
        if planning is not None and "_east" in planning[0]:
            pdf = planning[0]
            pts = pdf.loc[pdf["_east"].notna() & pdf["_is_grant"], ["_east", "_north"]]
            g = gpd.GeoDataFrame(geometry=gpd.points_from_xy(pts["_east"], pts["_north"]), crs=2157)
            hit = gpd.sjoin(g, areas, how="left", predicate="within")
            inside = hit.index[hit["index_right"].notna()].nunique()
            rows.append({"points": "planning grants with coordinates", "count": len(g), "inside a small area_%": pct(inside, len(g))})
        if bcms is not None and "_lat" in bcms[0]:
            bdf = bcms[0]
            pts = bdf.loc[bdf["_lat"].notna(), ["_lng", "_lat"]]
            g = gpd.GeoDataFrame(geometry=gpd.points_from_xy(pts["_lng"], pts["_lat"]), crs=4326).to_crs(2157)
            hit = gpd.sjoin(g, areas, how="left", predicate="within")
            inside = hit.index[hit["index_right"].notna()].nunique()
            rows.append({"points": "BCMS notices with coordinates", "count": len(g), "inside a small area_%": pct(inside, len(g))})
        report.table(pd.DataFrame(rows))
        for row in rows:
            if row["inside a small area_%"] < 95:
                report.flag("WARN", "spatial", f"{row['points']}: only {row['inside a small area_%']}% fall inside a small area")
    except Exception as error:
        report.flag("WARN", "spatial", f"spatial test failed: {type(error).__name__}: {error}")


def check_rppi(data_dir, manifest, report):
    name = "property_price_index"
    report.h(2, "9. Residential Property Price Index (HPM09)")
    path = os.path.join(data_dir, name, "hpm09.csv")
    if not os.path.exists(path):
        report.flag("FAIL", name, "hpm09.csv not found")
        return
    df = pd.read_csv(path)
    month_col = find_col(df, ["TLIST(M1)_code"], r"TLIST.*code")
    region_col = [c for c in df.columns if c.startswith("C0") and not c.endswith("_code")]
    report.kv("Rows", f"{len(df):,} (manifest {manifest.get('rows', 0):,})")
    report.kv("Months", f"{df[month_col].min()} to {df[month_col].max()}, {df[month_col].nunique()} distinct")
    report.kv("Series", df[region_col[0]].nunique() if region_col else "?")
    report.kv("Missing values", f"{int(df['value'].isna().sum()):,} (regional series start in 2010)")
    report.kv("Duplicate keys", int(df.duplicated([c for c in df.columns if c.endswith("_code")]).sum()))
    report.p("Regions are NUTS3 regions plus Dublin councils, so each planning authority needs a mapping to a region.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=os.environ.get("PFAI_DATA_DIR"))
    parser.add_argument("--out-dir", default=os.environ.get("PFAI_OUT_DIR"))
    args = parser.parse_args()
    if not args.data_dir or not args.out_dir:
        sys.exit("Set --data-dir (data/raw) and --out-dir (outputs/data_checks)")
    samples_dir = os.path.join(args.out_dir, "samples")
    os.makedirs(samples_dir, exist_ok=True)

    report = Report()
    manifests = check_integrity(args.data_dir, report)
    retrieved = pd.Timestamp(manifests.get("planning", {}).get("retrieved_at_utc", utc_now())).tz_localize(None)

    def run(label, func, *a):
        print(f"Checking {label}...", flush=True)
        try:
            return func(*a)
        except Exception as error:
            report.flag("FAIL", label, f"check crashed: {type(error).__name__}: {error}")
            return None

    planning = run("planning_applications", check_planning, args.data_dir, manifests.get("planning", {}), retrieved, report, samples_dir) if "planning" in manifests else None
    bcms = run("bcms_commencements", check_bcms, args.data_dir, manifests.get("bcms", {}), retrieved, report, samples_dir) if "bcms" in manifests else None
    run("join", check_planning_bcms_join, planning, bcms, report, samples_dir)
    saps = run("census_small_areas", check_saps, args.data_dir, manifests.get("saps", {}), report, samples_dir) if "saps" in manifests else None
    boundaries = run("small_area_boundaries", check_boundaries, args.data_dir, manifests.get("boundaries", {}), report, samples_dir) if "boundaries" in manifests else None
    run("census_boundaries", check_saps_boundaries, saps, boundaries, report)
    run("spatial", check_spatial, planning, bcms, boundaries, report)
    if "rppi" in manifests:
        run("property_price_index", check_rppi, args.data_dir, manifests["rppi"], report)

    with open(os.path.join(args.out_dir, "data_check_report.md"), "w", encoding="utf-8") as handle:
        handle.write(report.text())
    with open(os.path.join(args.out_dir, "data_check_summary.json"), "w", encoding="utf-8") as handle:
        json.dump({"generated_utc": utc_now(), "issues": report.issues, "summary": report.summary},
                  handle, indent=2, default=str)
    levels = pd.Series([i["level"] for i in report.issues]).value_counts().to_dict()
    print(f"Done. Issues: {levels}. Report: {os.path.join(args.out_dir, 'data_check_report.md')}")


if __name__ == "__main__":
    main()
