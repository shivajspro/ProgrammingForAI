import argparse
import json
import os
import re
import sqlite3
import sys
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from refs import appeal_number, norm_la, parse_ref, split_refs  # noqa: E402
from spatial import assign_small_areas  # noqa: E402

BCMS_START = pd.Timestamp("2014-03-01")
COHORT_FIRST_YEAR = 2015
COHORT_LAST_YEAR = 2021
COVERAGE_SHARE = 0.4
DATE_MATCH_DAYS = 60
ITM_BOX = (400000, 800000, 490000, 980000)
LATLNG_BOX = (51.2, 55.6, -10.8, -5.2)
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[a-z]{2,}", re.I)
PHONE = re.compile(r"(?:\+353|\b0)\s?\(?\d{1,2}\)?[\s-]?\d{3}[\s-]?\d{3,4}\b")

# A cohort permission must describe new homes. References to an existing, approved, owned or served home
# (extensions, garages, driveways) are removed first, then a home word must remain. If the text also names
# works to a building (extension, alteration, retention...), a new home must be named explicitly.
_SKIP = r"(?:(?!and\b|construct|erect|new\b|build|proposed)[\w'/-]+\s+){0,6}?"
_HOME_NOUN = r"(?:dwelling ?houses?|dwellings?|houses?|bungalows?|homes?|cottages?|farmhouses?|apartments?|residences?|buildings?)"
NOT_NEW_HOME = "|".join([
    r"(?:existing|adjoining|adjacent|neighbouring|original|former|host|main|previous(?:ly)? (?:approved|granted|permitted)"
    r"|approved|permitted|vacant|derelict)\s+" + _SKIP + _HOME_NOUN,
    r"(?:extension|alteration|renovation|refurbishment|conversion|modification|amendment|elevational change|change(?! of use)|repair"
    r"|upgrade|works)s?\s+(?:to|of|at|on)\s+" + _SKIP + _HOME_NOUN,
    r"\b(?:my|our|his|her|their)\s+(?:[\w'/-]+\s+){0,4}?" + _HOME_NOUN,
    r"(?:dwelling|house|home|cottage)\s+extension",
    r"serv(?:e|es|ing)\s+" + _SKIP + _HOME_NOUN,
    r"nursing home|care home|public house|\b(?:glass|green|pump|boat|farm|club|bird|hen|tool|summer|coach|plant|wash|ware"
    r"|guest|boiler|fuel|store|tea)\s?houses?\b|house ?hold",
    r"(?:dwelling|house|bungalow|cottage|residence)\s+(?:known as|at|which)",
    r"\b(?:to|on|at|into|behind|beside|within)\s+(?:(?:the|an?|said)\s+)?(?:(?:rear|side|front|roof|gable)\s+(?:of\s+)?(?:the\s+)?)?" + _HOME_NOUN,
    r"(?:granny|family)\s+flat|flat\s+roofs?",
])
NEW_HOME = (r"dwelling|dwlling|dellinghouse|\bhouses?\b|bungalow|\bhomes?\b|apartment|duplex|townhouse|cottage|residence"
            r"|housing|\bflats?\b|maisonette|student accommodation|(?:to|for) residential|residential (?:development|units?"
            r"|scheme|accommodation)|(?:residential|housing|dwelling) units?|\b\d+\s*(?:no\.?\s*)?units\b"
            r"|replacement (?:dwelling|house|bungalow|home)|replace it with")
WORKS_TO_BUILDING = (r"extension|extention|alteration|renovat|refurbish|modification|amendment|\bretain|retention"
                     r"|dormer window|porch|attic|sunroom|conservatory|enlarge")
_HOME_WORD = r"(?:dwelling|dwlling|house|bungalow|home|apartment|duplex|townhouse|cottage|residence|unit|flat(?!\s*roof))s?"
NAMED_NEW_HOME = (r"(?:construct|erect|\bbuild|\bnew\b|proposed|replacement|replace|provision of|change of use|complet"
                  r"|consist\w* of|comprising|\bfor an?\b)\w*\W+(?:[\w/-]+\W+){0,8}?" + _HOME_WORD +
                  r"|\b(?:\d+|two|three|four|five|six|seven|eight|nine|ten)\s*(?:no\.?|number)?\s*(?:[\w-]+\s+){0,4}" + _HOME_WORD +
                  r"|^\W*(?:permission (?:for|to)\W+)?(?:[\w-]+\W+){0,6}?(?:dwelling|house|bungalow|residence)")


def describes_new_homes(description):
    text = description.fillna("").str.lower()
    rest = text.str.replace(NOT_NEW_HOME, " ", regex=True)
    works = text.str.contains(WORKS_TO_BUILDING, regex=True)
    return rest.str.contains(NEW_HOME, regex=True) & (~works | rest.str.contains(NAMED_NEW_HOME, regex=True))


DECISION_RULES = [
    ("SPLIT", r"GRANT.*REFUS|REFUS.*GRANT"),
    ("INVALID", r"INVALID|INCOMPLETE"),
    ("WITHDRAWN", r"WITHDRAW"),
    ("REFUSED", r"REFUS"),
    ("EXEMPT", r"EXEMPT"),
    ("GRANTED", r"GRANT|CONDITIONAL|APPROV"),
]
APPEAL_RULES = [
    ("NO_DECISION", r"^$|^N/?A$"),
    ("WITHDRAWN_OR_DISMISSED", r"WITHDRAW|DISMISS|LEAVE TO APPEAL REFUSED|INVALID"),
    ("REFUSED", r"REFUS"),
    ("GRANTED", r"GRANT|CONDITION|MODIF|ATTACH|REMOVE|AMEND|APPROV"),
]
TYPE_RULES = [
    ("EXTENSION_OF_DURATION", r"EXTENSION OF DURATION|EXTEND|\bEOD\b"),
    ("OUTLINE", r"OUTLINE"),
    ("PERMISSION_AND_RETENTION", r"PERMISSION (?:AND|&) RETENTION|RETENTION (?:AND|&) PERMISSION"),
    ("RETENTION", r"RETENTION"),
    ("PERMISSION_CONSEQUENT", r"CONSEQUENT|APPROVAL"),
    ("SECTION_5", r"SECTION 5|SECT\. ?5|EXEMPTION"),
    ("PERMISSION", r"PERMISSION"),
]


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class QualityLog:
    def __init__(self):
        self.rows = []

    def add(self, dataset, rule, affected, action, total=None):
        self.rows.append({"dataset": dataset, "rule": rule, "rows_affected": int(affected),
                          "rows_total": None if total is None else int(total), "action": action})
        print(f"  [{dataset}] {rule}: {int(affected):,} -> {action}")

    def frame(self):
        return pd.DataFrame(self.rows)


def categorise(series, rules, default):
    text = series.fillna("").str.upper().str.strip()
    out = pd.Series(default, index=series.index, dtype=object)
    out[text.eq("")] = None
    assigned = pd.Series(False, index=series.index)
    for label, pattern in rules:
        hit = ~assigned & text.str.contains(pattern, regex=True)
        out[hit] = label
        assigned |= hit
    return out


def to_date_ms(series):
    return pd.to_datetime(pd.to_numeric(series, errors="coerce"), unit="ms", errors="coerce").dt.normalize()


def to_date_text(series):
    values = series.astype("string").str.strip().replace("", pd.NA)
    parsed = pd.to_datetime(values, errors="coerce", format="ISO8601")
    if parsed.notna().sum() < 0.95 * values.notna().sum():
        parsed = parsed.fillna(pd.to_datetime(values, errors="coerce", dayfirst=True, format="mixed"))
    return parsed.dt.normalize()


def blank_out_of_range(frame, cols, low, high, log, dataset):
    for col in cols:
        bad = frame[col].notna() & ((frame[col] < low) | (frame[col] > high))
        if bad.any():
            log.add(dataset, f"{col} outside {low.date()}..{high.date()}", bad.sum(), "set to NULL")
            frame.loc[bad, col] = pd.NaT


def mask_contacts(series):
    return series.astype("string").str.replace(EMAIL, "[email]", regex=True).str.replace(PHONE, "[phone]", regex=True)


def iso(series):
    return series.dt.strftime("%Y-%m-%d").where(series.notna(), None)


def clean_planning(con, retrieved, log):
    ds = "planning_applications"
    raw = pd.read_sql("SELECT * FROM raw_planning_applications", con)
    total = len(raw)
    content_cols = [c for c in raw.columns if c not in ("raw_row_id", "OBJECTID", "ETL_DATE", "ORIG_FID")]
    dup = raw.duplicated(content_cols, keep="last")
    log.add(ds, "exact duplicate rows", dup.sum(), "dropped (kept latest OBJECTID)", total)
    raw = raw[~dup]

    df = pd.DataFrame({"application_id": pd.to_numeric(raw.OBJECTID).astype("int64"),
                       "raw_row_id": raw.raw_row_id.astype("int64")})
    df["council"] = raw.PlanningAuthority.str.strip()
    df["council_key"] = df.council.map(norm_la)
    df["application_number"] = raw.ApplicationNumber.str.strip()
    dcc = df.council_key.eq("dublin city")
    keys = [parse_ref(r, seq_first=d) if isinstance(r, str) else None for r, d in zip(df.application_number, dcc)]
    df["ref_series"] = [k[0] if k else None for k in keys]
    df["ref_year"] = [k[1] if k else None for k in keys]
    df["ref_seq"] = [k[2] if k else None for k in keys]
    log.add(ds, "application number could not be parsed", df.ref_year.isna().sum(), "kept, cannot be matched", len(df))
    df["appeal_number"] = raw.AppealRefNumber.map(lambda v: appeal_number(v) if isinstance(v, str) else None)

    df["decision_raw"] = raw.Decision.str.strip()
    df["decision"] = categorise(raw.Decision, DECISION_RULES, "OTHER")
    df["application_type_raw"] = raw.ApplicationType.str.strip()
    df["application_type"] = categorise(raw.ApplicationType, TYPE_RULES, "OTHER")
    df["status_raw"] = raw.ApplicationStatus.str.strip()

    dates = {"received_date": "ReceivedDate", "decision_date": "DecisionDate", "grant_date": "GrantDate",
             "expiry_date": "ExpiryDate", "withdrawn_date": "WithdrawnDate", "fi_request_date": "FIRequestDate",
             "fi_received_date": "FIRecDate", "appeal_submitted_date": "AppealSubmittedDate",
             "appeal_decision_date": "AppealDecisionDate"}
    for new, old in dates.items():
        df[new] = to_date_ms(raw[old])
    low, high = pd.Timestamp("1990-01-01"), retrieved + pd.Timedelta(days=366)
    blank_out_of_range(df, [c for c in dates if c != "expiry_date"], low, high, log, ds)
    blank_out_of_range(df, ["expiry_date"], low, retrieved + pd.DateOffset(years=12), log, ds)
    bad_order = df.grant_date.notna() & df.received_date.notna() & (df.grant_date < df.received_date)
    log.add(ds, "grant date before received date", bad_order.sum(), "grant date set to NULL")
    df.loc[bad_order, "grant_date"] = pd.NaT
    bad_exp = df.expiry_date.notna() & df.grant_date.notna() & (df.expiry_date <= df.grant_date)
    log.add(ds, "expiry on or before grant date", bad_exp.sum(), "expiry set to NULL (grant + 5 years used later)")
    df.loc[bad_exp, "expiry_date"] = pd.NaT

    df["appeal_decision_raw"] = raw.AppealDecision.str.strip()
    df["appeal_outcome"] = categorise(raw.AppealDecision, APPEAL_RULES, "OTHER")
    df.loc[df.appeal_outcome.isna(), "appeal_outcome"] = None
    council_granted = df.decision.eq("GRANTED") | (df.grant_date.notna() & ~df.decision.isin(["REFUSED", "INVALID", "WITHDRAWN", "SPLIT"]))
    refused_on_appeal = council_granted & df.appeal_outcome.eq("REFUSED")
    log.add(ds, "granted by council but refused on appeal", refused_on_appeal.sum(), "is_granted = 0")
    granted = council_granted & ~refused_on_appeal
    df["is_granted"] = granted.astype(int)
    df["council_grant_date"] = df.grant_date.where(df.grant_date.notna(), df.decision_date.where(council_granted))
    log.add(ds, "granted with no grant date (decision date used)", (granted & df.grant_date.isna()).sum(), "decision date used")
    on_appeal = granted & df.appeal_outcome.eq("GRANTED") & df.appeal_decision_date.notna() & \
        (df.appeal_decision_date > df.council_grant_date.fillna(pd.Timestamp("1900-01-01")))
    log.add(ds, "granted on appeal", on_appeal.sum(), "appeal decision date used as final grant date")
    df["effective_grant_date"] = df.council_grant_date.where(~on_appeal, df.appeal_decision_date).where(granted)
    expiry_ok = df.expiry_date.notna() & (df.expiry_date > df.effective_grant_date + pd.DateOffset(years=2))
    df["effective_expiry_date"] = df.expiry_date.where(expiry_ok, df.effective_grant_date + pd.DateOffset(years=5))

    units = pd.to_numeric(raw.NumResidentialUnits, errors="coerce")
    log.add(ds, "negative residential units", (units < 0).sum(), "set to NULL")
    df["residential_units"] = units.where(units >= 0)
    log.add(ds, "residential units missing", df.residential_units.isna().sum(), "kept as NULL", len(df))
    df["floor_area_m2"] = pd.to_numeric(raw.FloorArea, errors="coerce").where(lambda s: s >= 0)
    df["site_area_ha"] = pd.to_numeric(raw.AreaofSite, errors="coerce").where(lambda s: s >= 0)
    one_off = raw.OneOffHouse.fillna("").str.strip().str.upper().str[:1]
    df["one_off_house"] = one_off.map({"Y": 1, "N": 0})
    df["land_use_code"] = raw.LandUseCode.str.strip().replace("", None)

    east = pd.to_numeric(raw.ITMEasting, errors="coerce")
    north = pd.to_numeric(raw.ITMNorthing, errors="coerce")
    inside = east.between(ITM_BOX[0], ITM_BOX[1]) & north.between(ITM_BOX[2], ITM_BOX[3])
    log.add(ds, "coordinates missing or outside Ireland", (~inside).sum(), "set to NULL")
    df["itm_easting"], df["itm_northing"] = east.where(inside), north.where(inside)

    df["has_appeal"] = (df.appeal_number.notna() | df.appeal_submitted_date.notna()).astype(int)
    df["has_further_info"] = df.fi_request_date.notna().astype(int)
    desc = raw.DevelopmentDescription.astype("string")
    masked = mask_contacts(desc)
    log.add(ds, "email or phone number in description", (masked != desc).sum(), "masked")
    df["development_description"] = masked

    df = df.sort_values(["received_date", "application_id"])
    keyed = df.ref_year.notna()
    dup_key = keyed & df.duplicated(["council_key", "ref_series", "ref_year", "ref_seq"], keep="last")
    log.add(ds, "same council + application number", dup_key.sum(), "dropped (kept latest received)")
    df = df[~dup_key].copy()
    log.add(ds, "rows in clean table", len(df), "written", total)
    return df


def clean_bcms(con, log):
    ds = "bcms_notices"
    cols = ["raw_row_id", "CN_Number", "LocalAuthority", "CN_Planning_Permission_Number", "CN_Date_Granted",
            "CN_Date_Expiry", "CN_Commencement_Date", "CN_Date_Submitted_or_Received", "CN_Validation_Date",
            "CN_Proposed_end_date", "CN_Project_type", "CN_Proposed_use_of_building", "CN_Type_of_Building_or_Works",
            "CN_Total_Number_of_Dwelling_Units", "CN_Units_for_phase", "CN_Phase_for_this_Notice",
            "CN_Total_Number_of_Phases", "CN_Not_Commenced", "CN_Planning_Permission_Required", "CN_LAT", "CN_LNG",
            "CN_Dwelling_House_Type", "CN_Approved_housing_body", "CN_Main_Method_of_Construction",
            "CCC_Date_Validated", "CCC_Units_Completed", "CCC_Type_of_Completion_Certificate"]
    raw = pd.read_sql(f"SELECT {', '.join(cols)} FROM raw_bcms_notices", con)
    all_raw = pd.read_sql("SELECT COUNT(*) AS n FROM raw_bcms_notices", con).n[0]
    log.add(ds, "raw rows (one per building type)", all_raw, "aggregated to one row per notice")

    raw["commencement_date"] = to_date_text(raw.CN_Commencement_Date)
    raw["completion_date"] = to_date_text(raw.CCC_Date_Validated)
    raw["bcms_grant_date"] = to_date_text(raw.CN_Date_Granted)
    raw["bcms_expiry_date"] = to_date_text(raw.CN_Date_Expiry)
    raw["submitted_date"] = to_date_text(raw.CN_Date_Submitted_or_Received)
    for col in ["commencement_date", "completion_date", "submitted_date"]:
        bad = raw[col].notna() & ((raw[col] < pd.Timestamp("2010-01-01")) | (raw[col] > pd.Timestamp.now() + pd.Timedelta(days=60)))
        if bad.any():
            log.add(ds, f"{col} implausible", bad.sum(), "set to NULL")
            raw.loc[bad, col] = pd.NaT
    for col in ["bcms_grant_date", "bcms_expiry_date"]:
        bad = raw[col].notna() & ((raw[col] < pd.Timestamp("1990-01-01")) | (raw[col] > pd.Timestamp("2045-01-01")))
        if bad.any():
            log.add(ds, f"{col} implausible", bad.sum(), "set to NULL")
            raw.loc[bad, col] = pd.NaT
    lat = pd.to_numeric(raw.CN_LAT, errors="coerce")
    lng = pd.to_numeric(raw.CN_LNG, errors="coerce")
    swapped = lng.between(*LATLNG_BOX[:2]) & lat.between(*LATLNG_BOX[2:])
    lat, lng = lat.where(~swapped, lng), lng.where(~swapped, lat)
    log.add(ds, "latitude/longitude swapped", swapped.sum(), "swapped back")
    inside = lat.between(*LATLNG_BOX[:2]) & lng.between(*LATLNG_BOX[2:])
    log.add(ds, "coordinates missing or outside Ireland", (~inside).sum(), "set to NULL", len(raw))
    raw["lat"], raw["lng"] = lat.where(inside), lng.where(inside)
    for col in ["CN_Total_Number_of_Dwelling_Units", "CN_Units_for_phase", "CN_Phase_for_this_Notice",
                "CN_Total_Number_of_Phases", "CCC_Units_Completed", "CN_Not_Commenced"]:
        raw[col] = pd.to_numeric(raw[col], errors="coerce")

    first = lambda s: s.dropna().iloc[0] if s.notna().any() else None  # noqa: E731
    g = raw.groupby("CN_Number", sort=False)
    notices = pd.DataFrame({
        "council": g.LocalAuthority.first(),
        "permission_reference_raw": g.CN_Planning_Permission_Number.agg(first),
        "commencement_date": g.commencement_date.min(),
        "submitted_date": g.submitted_date.min(),
        "bcms_grant_date": g.bcms_grant_date.min(),
        "bcms_expiry_date": g.bcms_expiry_date.max(),
        "completion_date_first": g.completion_date.min(),
        "completion_date_last": g.completion_date.max(),
        "notice_type": g.CN_Project_type.first(),
        "proposed_use": g.CN_Proposed_use_of_building.first(),
        "works_type": g.CN_Type_of_Building_or_Works.first(),
        "dwelling_units_total": g.CN_Total_Number_of_Dwelling_Units.max(),
        "units_this_phase": g.CN_Units_for_phase.max(),
        "phase": g.CN_Phase_for_this_Notice.max(),
        "phases_total": g.CN_Total_Number_of_Phases.max(),
        "units_completed": g.CCC_Units_Completed.sum(min_count=1),
        "not_commenced_flag": g.CN_Not_Commenced.max(),
        "planning_required": g.CN_Planning_Permission_Required.first(),
        "dwelling_house_type": g.CN_Dwelling_House_Type.agg(first),
        "approved_housing_body": g.CN_Approved_housing_body.agg(first),
        "construction_method": g.CN_Main_Method_of_Construction.agg(first),
        "lat": g.lat.agg(first),
        "lng": g.lng.agg(first),
        "building_rows": g.size(),
    }).reset_index().rename(columns={"CN_Number": "notice_number"})
    notices["council_key"] = notices.council.map(norm_la)
    for col in ["proposed_use", "works_type"]:
        notices[col] = notices[col].astype("string").str.replace("^", "", regex=False)
    log.add(ds, "notices", len(notices), "written")
    return notices


def explode_references(notices, log):
    rows = []
    for number, council_key, raw in zip(notices.notice_number, notices.council_key, notices.permission_reference_raw):
        if not isinstance(raw, str):
            continue
        appeal = appeal_number(raw)
        if appeal:
            rows.append((number, council_key, raw, None, None, None, appeal, "appeal"))
        for part in split_refs(raw):
            key = parse_ref(part, seq_first=(council_key == "dublin city"))
            if key:
                rows.append((number, council_key, part, key[0], key[1], key[2], None, "planning"))
    refs = pd.DataFrame(rows, columns=["notice_number", "council_key", "reference_text", "ref_series", "ref_year",
                                       "ref_seq", "appeal_number", "reference_kind"]).drop_duplicates()
    with_ref = notices.notice_number.isin(refs.notice_number)
    log.add("bcms_notices", "no usable planning reference", (~with_ref).sum(), "kept, cannot be matched", len(notices))
    return refs


def match(planning, notices, refs, log):
    ds = "planning_bcms_links"
    plan_keys = planning.loc[planning.ref_year.notna(), ["application_id", "council_key", "ref_series", "ref_year", "ref_seq"]]
    pr = refs[refs.reference_kind.eq("planning")]
    exact = pr.merge(plan_keys, on=["council_key", "ref_series", "ref_year", "ref_seq"])
    exact["method"] = "reference"
    loose_keys = _unique_loose(plan_keys)
    loose = pr[~pr.notice_number.isin(exact.notice_number)].merge(
        loose_keys.drop(columns="ref_series"), on=["council_key", "ref_year", "ref_seq"])
    loose["method"] = "reference_without_series"
    appeals = planning.loc[planning.appeal_number.notna(), ["application_id", "appeal_number"]]
    ap = refs[refs.reference_kind.eq("appeal")].drop(columns="council_key").merge(appeals, on="appeal_number")
    ap["method"] = "appeal_number"
    links = pd.concat([exact, loose, ap], ignore_index=True)[["notice_number", "application_id", "method", "reference_text"]]
    links = links.drop_duplicates(["notice_number", "application_id"]).reset_index(drop=True)

    info = notices.set_index("notice_number")[["bcms_grant_date", "commencement_date"]]
    dates = planning.set_index("application_id")
    links["bcms_grant_date"] = links.notice_number.map(info.bcms_grant_date)
    links["planning_grant_date"] = links.application_id.map(dates.council_grant_date)
    appeal_date = links.application_id.map(dates.appeal_decision_date)
    diff_council = (links.bcms_grant_date - links.planning_grant_date).dt.days.abs()
    diff_appeal = (links.bcms_grant_date - appeal_date).dt.days.abs()
    diff = pd.concat([diff_council, diff_appeal], axis=1).min(axis=1)
    links["grant_date_diff_days"] = diff
    links["confidence"] = np.where(diff.isna(), "unchecked", np.where(diff <= DATE_MATCH_DAYS, "high", "low"))
    commence = links.notice_number.map(info.commencement_date)
    early = commence < (links.planning_grant_date - pd.Timedelta(days=30))
    links.loc[early, "confidence"] = "low"
    n_per_notice = links.groupby("notice_number").application_id.transform("nunique")
    links["notice_links"] = n_per_notice
    for method, n in links.method.value_counts().items():
        log.add(ds, f"links by {method}", n, "written")
    for conf, n in links.confidence.value_counts().items():
        log.add(ds, f"links with {conf} confidence", n, "written")
    matched = notices.notice_number.isin(links.notice_number)
    log.add(ds, "notices matched to a planning application", matched.sum(), "", len(notices))
    return links.drop(columns=["bcms_grant_date", "planning_grant_date"])


def _unique_loose(plan_keys):
    counts = plan_keys.groupby(["council_key", "ref_year", "ref_seq"]).application_id.transform("size")
    return plan_keys[counts.eq(1)]


def council_coverage(planning):
    year = planning.received_date.dt.year
    counts = planning.assign(year=year).groupby(["council_key", "year"]).size().unstack(fill_value=0)
    ref_year = 2022 if 2022 in counts.columns else counts.columns.max()
    rows = []
    for council, row in counts.iterrows():
        threshold = COVERAGE_SHARE * row[ref_year]
        first = int(min(y for y in counts.columns if row[y] >= threshold))
        rows.append({"council_key": council, "coverage_start_year": first,
                     "applications_in_ref_year": int(row[ref_year]),
                     "cohort_start_year": max(first, COHORT_FIRST_YEAR)})
    return pd.DataFrame(rows)


def build_outcomes(planning, notices, links, coverage, retrieved, log):
    ds = "permission_outcomes"
    good = links[links.confidence.isin(["high", "unchecked"])]
    info = notices.set_index("notice_number")
    good = good.assign(commencement_date=good.notice_number.map(info.commencement_date),
                       completion_date=good.notice_number.map(info.completion_date_first),
                       bcms_units=good.notice_number.map(info.dwelling_units_total))
    agg = good.groupby("application_id").agg(first_commencement_date=("commencement_date", "min"),
                                             first_completion_date=("completion_date", "min"),
                                             bcms_notices=("notice_number", "nunique"),
                                             bcms_dwelling_units=("bcms_units", "max"))
    g = planning[planning.is_granted.eq(1)].set_index("application_id")
    g = g.assign(new_homes_described=describes_new_homes(g.development_description).astype(int))
    out = g[["council_key", "application_type", "residential_units", "new_homes_described", "effective_grant_date",
             "effective_expiry_date"]].join(agg)
    out["bcms_notices"] = out.bcms_notices.fillna(0).astype(int)
    out = out.reset_index()
    start = out.council_key.map(coverage.set_index("council_key").cohort_start_year)
    gy = out.effective_grant_date.dt.year
    window_closed = out.effective_expiry_date < retrieved

    reason = pd.Series(None, index=out.index, dtype=object)
    rules = [
        ("no grant date", out.effective_grant_date.isna()),
        ("granted before BCMS or council coverage", gy < start),
        (f"granted after {COHORT_LAST_YEAR}", gy > COHORT_LAST_YEAR),
        ("not a buildable permission type", ~out.application_type.isin(["PERMISSION", "PERMISSION_AND_RETENTION", "PERMISSION_CONSEQUENT"])),
        ("residential units missing", out.residential_units.isna()),
        ("no new homes (units = 0)", out.residential_units.eq(0)),
        ("description does not describe new homes", out.new_homes_described.eq(0)),
        ("permission window still open", ~window_closed),
    ]
    for label, mask in rules:
        hit = reason.isna() & mask.fillna(False)
        reason[hit] = label
        log.add(ds, f"excluded: {label}", hit.sum(), "in_cohort = 0")
    out["in_cohort"] = reason.isna().astype(int)
    out["exclusion_reason"] = reason
    out["activated"] = (out.first_commencement_date.notna() &
                        (out.first_commencement_date <= out.effective_expiry_date + pd.Timedelta(days=30))).astype(int)
    end = out.first_commencement_date.where(out.activated.eq(1), pd.concat(
        [out.effective_expiry_date, pd.Series(retrieved, index=out.index)], axis=1).min(axis=1))
    out["months_to_commencement_or_censor"] = ((end - out.effective_grant_date).dt.days / 30.4375).clip(lower=0).round(2)
    out["completed"] = out.first_completion_date.notna().astype(int)
    cohort = out[out.in_cohort.eq(1)]
    log.add(ds, "cohort permissions", len(cohort), f"activated {cohort.activated.mean():.1%}", len(out))
    return out


def clean_census(con, log):
    raw = pd.read_sql("SELECT * FROM raw_census_small_areas", con)
    total = raw.GEOGID.astype(str).str.fullmatch(r"\D.*")
    log.add("census_small_areas", "national total row", total.sum(), "dropped", len(raw))
    raw = raw[~total].drop(columns=["raw_row_id"])
    stats = [c for c in raw.columns if re.match(r"T\d+_", c)]
    raw[stats] = raw[stats].apply(pd.to_numeric, errors="coerce")
    return raw.rename(columns={"GEOGID": "sa_code"})


def clean_rppi(con):
    raw = pd.read_sql("SELECT * FROM raw_property_price_index", con)
    month = raw["TLIST(M1)_code"].astype(str)
    region_code = [c for c in raw.columns if c.startswith("C0") and c.endswith("_code")][0]
    return pd.DataFrame({"month": month.str[:4] + "-" + month.str[4:6],
                         "statistic_code": raw.STATISTIC_code, "statistic": raw.STATISTIC,
                         "series_code": raw[region_code], "series": raw[region_code.replace("_code", "")],
                         "value": pd.to_numeric(raw.value, errors="coerce")})


def write(con, name, frame, index_cols=()):
    frame = frame.copy()
    for col in frame.columns:
        if pd.api.types.is_datetime64_any_dtype(frame[col]):
            frame[col] = iso(frame[col])
    con.execute(f"DROP TABLE IF EXISTS {name}")
    frame.to_sql(name, con, index=False, chunksize=20000)
    for col in index_cols:
        con.execute(f"CREATE INDEX IF NOT EXISTS idx_{name}_{col} ON {name}({col})")
    con.commit()
    print(f"wrote {name}: {len(frame):,} rows")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", required=True)
    args = parser.parse_args()
    started = time.time()
    con = sqlite3.connect(args.db)
    retrieved = pd.Timestamp(con.execute(
        "SELECT retrieved_at_utc FROM ingestion_log WHERE table_name='raw_planning_applications' "
        "ORDER BY id DESC LIMIT 1").fetchone()[0]).tz_localize(None).normalize()
    log = QualityLog()

    print("Cleaning planning applications...")
    planning = clean_planning(con, retrieved, log)
    print("Cleaning BCMS notices...")
    notices = clean_bcms(con, log)
    refs = explode_references(notices, log)
    print("Matching...")
    links = match(planning, notices, refs, log)
    print("Assigning small areas...")
    boundaries = pd.read_sql("SELECT SA_PUB2022, geometry_geojson FROM raw_small_area_boundaries", con)
    planning["sa_code"] = assign_small_areas(planning.itm_easting.values, planning.itm_northing.values, boundaries)
    log.add("planning_applications", "point not inside any small area", (planning.sa_code.isna() & planning.itm_easting.notna()).sum(), "sa_code NULL")
    notices["sa_code"] = assign_small_areas(*_latlng_to_itm(notices.lat.values, notices.lng.values), boundaries)
    coverage = council_coverage(planning)
    outcomes = build_outcomes(planning, notices, links, coverage, retrieved, log)

    write(con, "clean_planning_applications", planning, ["application_id", "council_key", "sa_code"])
    write(con, "clean_bcms_notices", notices, ["notice_number", "council_key"])
    write(con, "clean_bcms_references", refs, ["notice_number"])
    write(con, "planning_bcms_links", links, ["notice_number", "application_id"])
    write(con, "council_coverage", coverage)
    write(con, "permission_outcomes", outcomes, ["application_id", "in_cohort"])
    write(con, "clean_census_small_areas", clean_census(con, log), ["sa_code"])
    write(con, "clean_property_price_index", clean_rppi(con), ["month", "series_code"])
    dq = log.frame()
    dq.insert(0, "run_at_utc", utc_now())
    write(con, "data_quality_log", dq)
    con.execute("VACUUM")
    con.close()
    print(f"Done in {time.time() - started:,.0f}s")


def _latlng_to_itm(lat, lng):
    from spatial import wgs84_to_itm
    return wgs84_to_itm(lat, lng)


if __name__ == "__main__":
    main()
