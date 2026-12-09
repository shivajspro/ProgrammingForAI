import argparse
import json
import os
import sqlite3
import sys

import numpy as np
import pandas as pd

TRAIN_LAST_YEAR = 2019
VALID_YEAR = 2020
TEST_YEAR = 2021
DUBLIN_SERIES = {
    "dublin city": "Dublin City - houses",
    "dun laoghaire rathdown": "Dun Laoghaire-Rathdown - houses",
    "fingal": "Fingal - houses",
    "south dublin": "South Dublin - houses",
}
REGION_NAMES = {"Midlands": "Midland"}
KEYWORDS = {
    "kw_apartment": r"apartment|duplex",
    "kw_demolition": r"demoli",
    "kw_protected_structure": r"protected structure",
    "kw_replacement": r"replace",
    "kw_agricultural": r"agricultur|farm",
    "kw_wastewater": r"waste ?water|septic|treatment (?:unit|system|plant)",
    "kw_entrance": r"entrance|access road",
    "kw_mixed_use": r"retail|commercial|office|creche|mixed use",
    "kw_social_housing": r"social housing|affordable|approved housing",
    "kw_site_works": r"site development works|landscaping|infrastructure",
}


def share(num, den):
    den = den.replace(0, np.nan)
    return (num / den).round(4)


def polygon_area_m2(geometry_text):
    geometry = json.loads(geometry_text)
    polygons = [geometry["coordinates"]] if geometry["type"] == "Polygon" else geometry["coordinates"]
    total = 0.0
    for polygon in polygons:
        for i, ring in enumerate(polygon):
            xy = np.asarray(ring, dtype=float)
            area = 0.5 * abs(np.dot(xy[:, 0], np.roll(xy[:, 1], 1)) - np.dot(xy[:, 1], np.roll(xy[:, 0], 1)))
            total += area if i == 0 else -area
    return total


def census_features(con):
    c = pd.read_sql("SELECT * FROM clean_census_small_areas", con)
    b = pd.read_sql("SELECT SA_PUB2022, SA_URBAN_AREA_FLAG, SA_NUTS3_NAME, geometry_geojson FROM raw_small_area_boundaries", con)
    b["area_km2"] = b.geometry_geojson.map(polygon_area_m2) / 1e6
    b = b.drop(columns="geometry_geojson").rename(columns={"SA_PUB2022": "sa_code", "SA_URBAN_AREA_FLAG": "sa_urban",
                                                           "SA_NUTS3_NAME": "nuts3_region"})
    ages = lambda pattern: c.filter(regex=pattern).sum(axis=1)  # noqa: E731
    pop = c.T1_1AGETT
    hh = c.T6_3_TH
    lab = c.T8_1_WT + c.T8_1_LFFJT + c.T8_1_STUT + c.T8_1_LTUT
    edu = c.T10_4_TT - c.T10_4_NST
    commute = c.T11_3_T - c.T11_3_NS
    f = pd.DataFrame({
        "sa_code": c.sa_code,
        "sa_population": pop,
        "sa_share_age_0_14": share(ages(r"^T1_1AGE(?:[0-9]|1[0-4])[MF]$"), pop),
        "sa_share_age_65_plus": share(ages(r"^T1_1AGE(?:65_69|70_74|75_79|80_84|GE_85)[MF]$"), pop),
        "sa_share_owner_occupied": share(c.T6_3_OMLH + c.T6_3_OOH, hh),
        "sa_share_private_rented": share(c.T6_3_RPLH, hh),
        "sa_share_social_rented": share(c.T6_3_RLAH + c.T6_3_RVCHBH, hh),
        "sa_share_flats": share(c.T6_1_FA_H, c.T6_1_TH),
        "sa_share_built_2016_on": share(c.T6_2_16LH, c.T6_2_TH),
        "sa_vacancy_rate": share(c.T6_8_OVD, c.T6_8_T),
        "sa_holiday_home_rate": share(c.T6_8_UHH, c.T6_8_T),
        "sa_unemployment_rate": share(c.T8_1_LFFJT + c.T8_1_STUT + c.T8_1_LTUT, lab),
        "sa_share_degree": share(c.T10_4_ODNDT + c.T10_4_HDPQT + c.T10_4_PDT + c.T10_4_DT, edu),
        "sa_share_no_car": share(c.T15_1_NC, c.T15_1_TC),
        "sa_share_commute_60_plus": share(c.T11_3_D5 + c.T11_3_D6, commute),
        "sa_share_moved_last_year": share(c.T2_3EC + c.T2_3EI + c.T2_3OI, c.T2_3T),
    })
    f = f.merge(b, on="sa_code", how="left")
    f["sa_density_per_km2"] = (f.sa_population / f.area_km2.replace(0, np.nan)).round(1)
    f["sa_urban"] = pd.to_numeric(f.sa_urban, errors="coerce")
    return f.drop(columns=["area_km2"])


def price_features(con, frame):
    r = pd.read_sql("SELECT month, statistic_code, series, value FROM clean_property_price_index", con)
    level = r[r.statistic_code.eq("HPM09C01")].pivot_table(index="month", columns="series", values="value")
    change = r[r.statistic_code.eq("HPM09C04")].pivot_table(index="month", columns="series", values="value")
    series = frame.council_key.map(DUBLIN_SERIES)
    region = frame.nuts3_region.fillna("").replace(REGION_NAMES)
    series = series.fillna(region + " - houses")
    month = frame.effective_grant_date.dt.strftime("%Y-%m")
    lookup = lambda table, s, m: table.at[m, s] if (m in table.index and s in table.columns) else np.nan  # noqa: E731
    frame["rppi_series"] = series
    frame["rppi_level_at_grant"] = [lookup(level, s, m) for s, m in zip(series, month)]
    frame["rppi_change_12m_at_grant"] = [lookup(change, s, m) for s, m in zip(series, month)]
    national = "National - all residential properties"
    frame["rppi_national_change_12m"] = [lookup(change, national, m) for m in month]
    return frame


def prior_grant_activity(all_grants, cohort, key, days, name):
    out = np.zeros(len(cohort))
    by_group = {k: g.sort_values("effective_grant_date") for k, g in all_grants.groupby(key)}
    for group, idx in cohort.groupby(key).groups.items():
        g = by_group.get(group)
        if g is None:
            continue
        dates = g.effective_grant_date.values
        cum = np.concatenate([[0], np.cumsum(g.residential_units.fillna(0).values)])
        when = cohort.loc[idx, "effective_grant_date"].values
        hi = np.searchsorted(dates, when, side="left")
        lo = np.searchsorted(dates, when - np.timedelta64(days, "D"), side="left")
        out[cohort.index.get_indexer(idx)] = cum[hi] - cum[lo]
    cohort[name] = out
    return cohort


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", required=True)
    parser.add_argument("--csv", help="optional path for a gzipped CSV copy")
    args = parser.parse_args()
    con = sqlite3.connect(args.db)

    outcomes = pd.read_sql("SELECT application_id, activated, months_to_commencement_or_censor, first_commencement_date, "
                           "bcms_notices FROM permission_outcomes WHERE in_cohort = 1", con)
    planning = pd.read_sql("SELECT * FROM clean_planning_applications", con,
                           parse_dates=["received_date", "decision_date", "effective_grant_date", "effective_expiry_date"])
    df = outcomes.merge(planning, on="application_id", how="left")
    print(f"cohort: {len(df):,}")

    df["grant_year"] = df.effective_grant_date.dt.year
    df["grant_month"] = df.effective_grant_date.dt.month
    df["log_units"] = np.log1p(df.residential_units)
    df["unit_band"] = pd.cut(df.residential_units, [0, 1, 4, 9, 49, np.inf], labels=["1", "2-4", "5-9", "10-49", "50+"]).astype(str)
    df["log_floor_area"] = np.log1p(df.floor_area_m2)
    df["log_site_area"] = np.log1p(df.site_area_ha)
    df["decision_unconditional"] = df.decision_raw.fillna("").str.upper().str.contains("UNCONDITIONAL").astype(int)
    df["days_received_to_decision"] = (df.decision_date - df.received_date).dt.days.clip(lower=0)
    df["days_decision_to_grant"] = (df.effective_grant_date - df.decision_date).dt.days.clip(lower=0)
    df["permission_years"] = ((df.effective_expiry_date - df.effective_grant_date).dt.days / 365.25).round(1)
    text = df.development_description.fillna("").str.lower()
    df["description_words"] = text.str.split().str.len()
    for name, pattern in KEYWORDS.items():
        df[name] = text.str.contains(pattern, regex=True).astype(int)

    df = df.merge(census_features(con), on="sa_code", how="left")
    region_by_council = df.dropna(subset=["nuts3_region"]).groupby("council_key").nuts3_region.agg(lambda s: s.mode().iat[0])
    df["nuts3_region"] = df.nuts3_region.fillna(df.council_key.map(region_by_council))
    df = price_features(con, df)

    all_grants = planning[planning.is_granted.eq(1) & planning.effective_grant_date.notna()][
        ["council_key", "sa_code", "effective_grant_date", "residential_units"]]
    df = prior_grant_activity(all_grants, df, "council_key", 365, "council_units_granted_prev_12m")
    df = prior_grant_activity(all_grants, df, "sa_code", 730, "sa_units_granted_prev_24m")

    df["split"] = np.where(df.grant_year <= TRAIN_LAST_YEAR, "train", np.where(df.grant_year == VALID_YEAR, "valid", "test"))
    keep = ["application_id", "split", "activated", "months_to_commencement_or_censor", "council_key", "nuts3_region",
            "sa_code", "grant_year", "grant_month", "application_type", "residential_units", "log_units", "unit_band",
            "one_off_house", "log_floor_area", "log_site_area", "decision_unconditional", "has_appeal",
            "has_further_info", "days_received_to_decision", "days_decision_to_grant", "permission_years",
            "description_words", *KEYWORDS, "sa_population", "sa_density_per_km2", "sa_urban", "sa_share_age_0_14",
            "sa_share_age_65_plus", "sa_share_owner_occupied", "sa_share_private_rented", "sa_share_social_rented",
            "sa_share_flats", "sa_share_built_2016_on", "sa_vacancy_rate", "sa_holiday_home_rate",
            "sa_unemployment_rate", "sa_share_degree", "sa_share_no_car", "sa_share_commute_60_plus",
            "sa_share_moved_last_year", "rppi_series", "rppi_level_at_grant", "rppi_change_12m_at_grant",
            "rppi_national_change_12m", "council_units_granted_prev_12m", "sa_units_granted_prev_24m"]
    features = df[keep]
    con.execute("DROP TABLE IF EXISTS model_features")
    features.to_sql("model_features", con, index=False, chunksize=20000)
    con.execute("CREATE INDEX idx_model_features_id ON model_features(application_id)")
    con.commit()
    con.close()
    if args.csv:
        os.makedirs(os.path.dirname(args.csv), exist_ok=True)
        features.to_csv(args.csv, index=False, compression="gzip")
    print(f"model_features: {len(features):,} rows x {features.shape[1]} columns")
    print(features.split.value_counts().to_string())
    missing = features.isna().mean().round(3)
    print("missing share (columns with any):")
    print(missing[missing > 0].to_string())


if __name__ == "__main__":
    main()
