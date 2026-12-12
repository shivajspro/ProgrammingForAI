import argparse
import itertools
import json
import os
import sqlite3
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score, log_loss,  # noqa: E402
                             precision_recall_curve, precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler  # noqa: E402

SEED = 42
HORIZON_MONTHS = 60
STEP_MONTHS = 3
KEYWORDS = ["kw_apartment", "kw_demolition", "kw_protected_structure", "kw_replacement", "kw_agricultural",
            "kw_wastewater", "kw_entrance", "kw_mixed_use", "kw_social_housing", "kw_site_works"]
GROUPS = {
    "project": ["application_type", "unit_band", "log_units", "one_off_house", "log_floor_area", "log_site_area",
                "decision_unconditional", "has_appeal", "has_further_info", "days_received_to_decision",
                "days_decision_to_grant", "permission_years", "description_words", "grant_month", *KEYWORDS],
    "place": ["nuts3_region", "sa_population", "sa_density_per_km2", "sa_urban", "sa_share_age_0_14",
              "sa_share_age_65_plus", "sa_share_owner_occupied", "sa_share_private_rented", "sa_share_social_rented",
              "sa_share_flats", "sa_share_built_2016_on", "sa_vacancy_rate", "sa_holiday_home_rate",
              "sa_unemployment_rate", "sa_share_degree", "sa_share_no_car", "sa_share_commute_60_plus",
              "sa_share_moved_last_year"],
    "market": ["rppi_level_at_grant", "rppi_change_12m_at_grant", "rppi_national_change_12m",
               "council_units_granted_prev_12m", "sa_units_granted_prev_24m"],
    "council": ["council_key"],
}
CATEGORICAL = {"application_type", "unit_band", "nuts3_region", "council_key"}
ABLATION = [("Project", ["project"]), ("Project + place", ["project", "place"]),
            ("Project + place + market", ["project", "place", "market"]),
            ("All (+ council)", ["project", "place", "market", "council"])]
HGB_GRID = {"learning_rate": [0.05, 0.1], "max_leaf_nodes": [15, 31], "min_samples_leaf": [20, 60], "l2_regularization": [0.0, 1.0]}

INK, MUTED, GRID = "#191919", "#666666", "#e5e5e5"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlecolor": INK})


def columns_for(groups):
    cols = [c for g in groups for c in GROUPS[g]]
    return [c for c in cols if c not in CATEGORICAL], [c for c in cols if c in CATEGORICAL]


def linear_pipeline(num, cat, model):
    pre = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)), ("scale", StandardScaler())]), num),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20), cat)])
    return Pipeline([("prep", pre), ("model", model)])


def tree_pipeline(num, cat, **params):
    pre = ColumnTransformer([
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-1), cat),
        ("num", "passthrough", num)])
    model = HistGradientBoostingClassifier(categorical_features=list(range(len(cat))), random_state=SEED,
                                           max_iter=600, early_stopping=True, validation_fraction=0.15,
                                           n_iter_no_change=30, **params)
    return Pipeline([("prep", pre), ("model", model)])


def forest_pipeline(num, cat):
    pre = ColumnTransformer([
        ("num", SimpleImputer(strategy="median", add_indicator=True), num),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20), cat)])
    return Pipeline([("prep", pre), ("model", RandomForestClassifier(n_estimators=400, min_samples_leaf=10,
                                                                     max_features="sqrt", n_jobs=-1, random_state=SEED))])


PRETTY = {"log_floor_area": "Floor area (log)", "council_key": "Council", "kw_wastewater": "Mentions wastewater system",
          "days_received_to_decision": "Days to decision", "kw_demolition": "Mentions demolition",
          "sa_share_built_2016_on": "Area: homes built since 2016", "days_decision_to_grant": "Days decision to grant",
          "one_off_house": "One-off house flag", "log_site_area": "Site area (log)", "description_words": "Description length",
          "kw_entrance": "Mentions entrance", "log_units": "Homes (log)", "has_appeal": "Appealed",
          "has_further_info": "Further information requested", "nuts3_region": "Region"}


def pretty(feature):
    return PRETTY.get(feature, feature.replace("sa_share_", "Area: share ").replace("sa_", "Area: ").replace("rppi_", "Price index: ").replace("_", " "))


def best_threshold(y, p):
    precision, recall, thresholds = precision_recall_curve(y, p)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-9, None)
    return float(thresholds[np.nanargmax(f1[:-1])])


def scores(y, p, threshold):
    pred = (p >= threshold).astype(int)
    return {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
            "brier": brier_score_loss(y, p), "log_loss": log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)),
            "precision": precision_score(y, pred, zero_division=0), "recall": recall_score(y, pred),
            "f1": f1_score(y, pred), "flagged_share": pred.mean(), "threshold": threshold, "base_rate": y.mean()}


def concordance(time_, event, risk):
    order = np.argsort(time_)
    t, e, r = time_[order], event[order], risk[order]
    concordant = discordant = tied = 0.0
    for i in np.where(e == 1)[0]:
        later = t > t[i]
        if not later.any():
            continue
        concordant += np.sum(r[i] > r[later])
        discordant += np.sum(r[i] < r[later])
        tied += np.sum(r[i] == r[later])
    return (concordant + 0.5 * tied) / (concordant + discordant + tied)


def kaplan_meier(months, event, horizon=HORIZON_MONTHS):
    grid = np.arange(0, horizon)
    surv, s = [], 1.0
    t, e = np.minimum(np.asarray(months, dtype=float), horizon - 1e-3), np.asarray(event)
    for m in grid:
        at_risk = np.sum(t >= m)
        events = np.sum((e == 1) & (np.floor(t) == m))
        if at_risk:
            s *= 1 - events / at_risk
        surv.append(s)
    return grid, 1 - np.array(surv)


def person_period(frame, cols):
    steps = np.arange(0, HORIZON_MONTHS, STEP_MONTHS)
    t = frame.months_to_commencement_or_censor.clip(upper=HORIZON_MONTHS - 1e-6).values
    e = frame.activated.values == 1
    rows, labels, interval = [], [], []
    for k, start in enumerate(steps):
        alive = t >= start
        idx = np.where(alive)[0]
        rows.append(idx)
        labels.append(((t[idx] < start + STEP_MONTHS) & e[idx]).astype(int))
        interval.append(np.full(len(idx), k))
    idx = np.concatenate(rows)
    pp = frame.iloc[idx][cols].reset_index(drop=True)
    pp["interval"] = np.concatenate(interval)
    return pp, np.concatenate(labels)


def survival_curves(model, frame, cols):
    steps = np.arange(0, HORIZON_MONTHS, STEP_MONTHS)
    surv = np.ones(len(frame))
    curves = []
    for k in range(len(steps)):
        x = frame[cols].copy()
        x["interval"] = k
        surv = surv * (1 - model.predict_proba(x)[:, 1])
        curves.append(surv.copy())
    return np.column_stack(curves)


def figure_bars(labels, values, reference, title, xlabel, path, highlight=None):
    fig, ax = plt.subplots(figsize=(6.4, 0.45 * len(labels) + 1.2))
    y = np.arange(len(labels))[::-1]
    colors = [SERIES[0] if (highlight is None or l == highlight) else "#a9c8ee" for l in labels]
    ax.barh(y, values, height=0.6, color=colors)
    for yi, v in zip(y, values):
        ax.text(v + 0.005, yi, f"{v:.3f}", va="center", fontsize=9, color=INK)
    if reference is not None:
        ax.axvline(reference, color=MUTED, lw=1, ls="--")
        ax.text(reference, len(labels) - 0.35, " base rate", color=MUTED, fontsize=8, va="center")
        ax.set_ylim(-0.6, len(labels) - 0.1)
    ax.set_yticks(y, labels)
    ax.set_xlim(0, max(values) * 1.15)
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def robustness_checks(con, test, preds, n_boot=1000):
    rng = np.random.default_rng(SEED)
    y = test.never_built.values
    rows = []
    idx = [rng.integers(0, len(y), len(y)) for _ in range(n_boot)]
    boot = {}
    for name, (_, p_test, _) in preds.items():
        pr = np.array([average_precision_score(y[i], p_test[i]) for i in idx])
        roc = np.array([roc_auc_score(y[i], p_test[i]) for i in idx])
        boot[name] = pr
        rows.append({"check": "bootstrap 95% CI", "model": name, "metric": "pr_auc",
                     "value": average_precision_score(y, p_test), "ci_low": np.percentile(pr, 2.5), "ci_high": np.percentile(pr, 97.5)})
        rows.append({"check": "bootstrap 95% CI", "model": name, "metric": "roc_auc",
                     "value": roc_auc_score(y, p_test), "ci_low": np.percentile(roc, 2.5), "ci_high": np.percentile(roc, 97.5)})
    for other in ["Logistic regression", "Random forest", "Council historical rate"]:
        diff = boot["Gradient boosting"] - boot[other]
        rows.append({"check": "paired bootstrap difference", "model": f"Gradient boosting - {other}", "metric": "pr_auc",
                     "value": float(np.mean(diff)), "ci_low": np.percentile(diff, 2.5), "ci_high": np.percentile(diff, 97.5)})

    p_gb = preds["Gradient boosting"][1]
    order = np.argsort(-p_gb)
    for share in (0.1, 0.2):
        top = order[: int(len(order) * share)]
        rows.append({"check": f"top {int(share * 100)}% by predicted risk", "model": "Gradient boosting",
                     "metric": "never_built_share", "value": y[top].mean(), "ci_low": np.nan, "ci_high": np.nan,
                     "lift_over_base_rate": y[top].mean() / y.mean()})

    low = pd.read_sql("""SELECT l.application_id, MIN(n.commencement_date) AS low_commencement
                         FROM planning_bcms_links l JOIN clean_bcms_notices n USING (notice_number)
                         WHERE l.confidence = 'low' GROUP BY l.application_id""", con, parse_dates=["low_commencement"])
    expiry = pd.read_sql("SELECT application_id, effective_expiry_date FROM permission_outcomes", con,
                         parse_dates=["effective_expiry_date"])
    alt = test[["application_id", "never_built"]].merge(low, on="application_id", how="left").merge(expiry, on="application_id", how="left")
    rescued = alt.low_commencement.notna() & (alt.low_commencement <= alt.effective_expiry_date + pd.Timedelta(days=30))
    y_alt = np.where(rescued, 0, alt.never_built.values)
    for label, target in [("labels: high-confidence links only (main)", y), ("labels: low-confidence links also count", y_alt)]:
        rows.append({"check": "label sensitivity", "model": "Gradient boosting", "metric": f"pr_auc | {label}",
                     "value": average_precision_score(target, p_gb), "ci_low": np.nan, "ci_high": np.nan,
                     "base_rate": target.mean()})
        rows.append({"check": "label sensitivity", "model": "Gradient boosting", "metric": f"roc_auc | {label}",
                     "value": roc_auc_score(target, p_gb), "ci_low": np.nan, "ci_high": np.nan, "base_rate": target.mean()})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", required=True)
    parser.add_argument("--figures", required=True)
    args = parser.parse_args()
    os.makedirs(args.figures, exist_ok=True)
    started = time.time()
    con = sqlite3.connect(args.db)
    df = pd.read_sql("SELECT * FROM model_features", con)
    for col in CATEGORICAL:
        df[col] = df[col].astype(str)
    df["never_built"] = 1 - df.activated
    train, valid, test = (df[df.split == s].reset_index(drop=True) for s in ["train", "valid", "test"])
    print(f"train {len(train):,}  valid {len(valid):,}  test {len(test):,}")
    num_all, cat_all = columns_for(["project", "place", "market", "council"])
    feats_all = num_all + cat_all
    rows, preds = [], {}

    def record(name, family, p_valid, p_test):
        thr = best_threshold(valid.never_built, p_valid)
        for split, frame, p in [("valid", valid, p_valid), ("test", test, p_test)]:
            rows.append({"model": name, "family": family, "split": split, **scores(frame.never_built.values, p, thr)})
        preds[name] = (p_valid, p_test, thr)
        print(f"  {name}: test PR-AUC {rows[-1]['pr_auc']:.3f}  ROC-AUC {rows[-1]['roc_auc']:.3f}")

    print("Baselines...")
    rate = train.never_built.mean()
    record("Majority rate", "baseline", np.full(len(valid), rate), np.full(len(test), rate))
    council_rate = train.groupby("council_key").never_built.mean()
    record("Council historical rate", "baseline", valid.council_key.map(council_rate).fillna(rate).values,
           test.council_key.map(council_rate).fillna(rate).values)
    logit = linear_pipeline(num_all, cat_all, LogisticRegression(max_iter=3000, C=0.5))
    logit.fit(train[feats_all], train.never_built)
    record("Logistic regression", "baseline", logit.predict_proba(valid[feats_all])[:, 1], logit.predict_proba(test[feats_all])[:, 1])

    print("Random forest...")
    forest = forest_pipeline(num_all, cat_all).fit(train[feats_all], train.never_built)
    record("Random forest", "model", forest.predict_proba(valid[feats_all])[:, 1], forest.predict_proba(test[feats_all])[:, 1])

    print("Gradient boosting: tuning on 2020...")
    tuning = []
    for values in itertools.product(*HGB_GRID.values()):
        params = dict(zip(HGB_GRID, values))
        m = tree_pipeline(num_all, cat_all, **params).fit(train[feats_all], train.never_built)
        tuning.append({**params, "valid_pr_auc": average_precision_score(valid.never_built, m.predict_proba(valid[feats_all])[:, 1])})
    tuning = pd.DataFrame(tuning).sort_values("valid_pr_auc", ascending=False)
    best = {k: (float(v) if k in ("learning_rate", "l2_regularization") else int(v)) for k, v in tuning.iloc[0][list(HGB_GRID)].items()}
    print(f"  best params {best}")
    hgb = tree_pipeline(num_all, cat_all, **best).fit(train[feats_all], train.never_built)
    record("Gradient boosting", "model", hgb.predict_proba(valid[feats_all])[:, 1], hgb.predict_proba(test[feats_all])[:, 1])
    metrics = pd.DataFrame(rows)

    print("Ablation...")
    ablation = []
    for label, groups in ABLATION:
        num, cat = columns_for(groups)
        m = tree_pipeline(num, cat, **best).fit(train[num + cat], train.never_built)
        pv, pt = m.predict_proba(valid[num + cat])[:, 1], m.predict_proba(test[num + cat])[:, 1]
        thr = best_threshold(valid.never_built, pv)
        ablation.append({"features": label, "groups": "+".join(groups), "n_features": len(num + cat),
                         **{f"test_{k}": v for k, v in scores(test.never_built.values, pt, thr).items()
                            if k in ("roc_auc", "pr_auc", "brier", "f1")},
                         "valid_pr_auc": average_precision_score(valid.never_built, pv)})
    ablation = pd.DataFrame(ablation)
    print(ablation[["features", "test_pr_auc", "test_roc_auc"]].round(3).to_string(index=False))

    print("Error analysis...")
    p_valid, p_test, thr = preds["Gradient boosting"]
    out = test[["application_id", "council_key", "unit_band", "sa_urban", "has_appeal", "kw_wastewater", "kw_apartment",
                "grant_year", "never_built"]].copy()
    out["p_never_built"] = p_test
    out["flagged"] = (p_test >= thr).astype(int)
    out["outcome"] = np.select([(out.flagged == 1) & (out.never_built == 1), (out.flagged == 1) & (out.never_built == 0),
                                (out.flagged == 0) & (out.never_built == 1)],
                               ["true positive", "false positive", "false negative"], "true negative")
    out["urban_rural"] = np.where(out.sa_urban == 1, "urban", "rural")
    out["project"] = np.where(out.kw_wastewater == 1, "one-off with wastewater system",
                              np.where(out.kw_apartment == 1, "apartments", "other"))
    breakdown = []
    for dim in ["council_key", "unit_band", "urban_rural", "has_appeal", "project"]:
        for value, g in out.groupby(dim):
            built, never = g[g.never_built == 0], g[g.never_built == 1]
            breakdown.append({"dimension": dim, "value": str(value), "permissions": len(g),
                              "never_built_share": g.never_built.mean(),
                              "false_positive_rate": (built.flagged == 1).mean() if len(built) else np.nan,
                              "false_negative_rate": (never.flagged == 0).mean() if len(never) else np.nan,
                              "precision": (g[g.flagged == 1].never_built.mean() if g.flagged.sum() else np.nan)})
    breakdown = pd.DataFrame(breakdown)

    links = pd.read_sql("SELECT application_id, confidence FROM planning_bcms_links", con)
    low_link = set(links[links.confidence == "low"].application_id)
    plan = pd.read_sql("SELECT application_id, application_number, council, residential_units, development_description "
                       "FROM clean_planning_applications", con).set_index("application_id")
    out["has_low_confidence_link"] = out.application_id.isin(low_link).astype(int)
    confident = pd.concat([out[out.outcome == "false positive"].nlargest(25, "p_never_built"),
                           out[out.outcome == "false negative"].nsmallest(25, "p_never_built")])
    confident = confident.join(plan, on="application_id")
    confident["development_description"] = confident.development_description.str.slice(0, 160)
    label_noise = out.groupby("outcome").has_low_confidence_link.mean()

    print("Feature importance...")
    imp = permutation_importance(hgb, test[feats_all], test.never_built, scoring="average_precision",
                                 n_repeats=5, random_state=SEED, n_jobs=-1)
    importance = pd.DataFrame({"feature": feats_all, "importance_mean": imp.importances_mean,
                               "importance_std": imp.importances_std}).sort_values("importance_mean", ascending=False)

    print("Survival models...")
    km_rows = []
    groups = {"All": df.index == df.index, "1 home": df.unit_band == "1", "2-9 homes": df.unit_band.isin(["2-4", "5-9"]),
              "10+ homes": df.unit_band.isin(["10-49", "50+"]), "Urban": df.sa_urban == 1, "Rural": df.sa_urban == 0}
    for name, mask in groups.items():
        grid, cum = kaplan_meier(df.loc[mask, "months_to_commencement_or_censor"], df.loc[mask, "activated"])
        km_rows += [{"group": name, "month": int(m), "share_activated": float(c), "n": int(mask.sum())} for m, c in zip(grid, cum)]
    km = pd.DataFrame(km_rows)

    surv_cols = feats_all
    pp_x, pp_y = person_period(train, surv_cols)
    print(f"  person-period rows: {len(pp_x):,}")
    pp_num = [c for c in surv_cols if c not in CATEGORICAL] + ["interval"]
    hazard_lr = linear_pipeline(pp_num, cat_all, LogisticRegression(max_iter=3000, C=0.5)).fit(pp_x, pp_y)
    hazard_gb = tree_pipeline(pp_num, cat_all, **best).fit(pp_x, pp_y)
    t_test = test.months_to_commencement_or_censor.clip(upper=HORIZON_MONTHS - 1e-3).values
    e_test = test.activated.astype(int).values
    grid_km, cum_km = kaplan_meier(train.months_to_commencement_or_censor, train.activated)
    surv_rows = []
    for name, model in [("Kaplan-Meier (no features)", None), ("Discrete-time logistic", hazard_lr),
                        ("Discrete-time gradient boosting", hazard_gb)]:
        row = {"model": name}
        for months in (12, 24, 36):
            observed = ((t_test <= months) & (e_test == 1)).astype(int)
            if model is None:
                p = np.full(len(test), cum_km[months])
            else:
                curves = survival_curves(model, test, surv_cols)
                p = 1 - curves[:, months // STEP_MONTHS - 1]
            row[f"brier_{months}m"] = brier_score_loss(observed, p)
            if months == 24:
                risk = p
        row["c_index"] = 0.5 if model is None else concordance(t_test, e_test, risk)
        surv_rows.append(row)
        print(f"  {name}: C-index {row['c_index']:.3f}")
    survival = pd.DataFrame(surv_rows)

    print("Robustness...")
    robustness = robustness_checks(con, test, preds)
    print(robustness.round(3).to_string(index=False))

    print("Figures...")
    test_metrics = metrics[metrics.split == "test"].set_index("model")
    figure_bars(list(test_metrics.index), list(test_metrics.pr_auc), test.never_built.mean(),
                "All three learners beat council history by a similar margin", "PR-AUC on 2021 test grants (never built = positive)",
                os.path.join(args.figures, "model_comparison_pr_auc.png"), highlight="Gradient boosting")
    figure_bars(list(ablation.features), list(ablation.test_pr_auc), test.never_built.mean(),
                "Feature groups beyond the project record add little", "PR-AUC on 2021 test grants",
                os.path.join(args.figures, "ablation_pr_auc.png"), highlight="All (+ council)")
    top = importance.head(15)
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    y = np.arange(len(top))[::-1]
    ax.barh(y, top.importance_mean, xerr=top.importance_std, height=0.6, color=SERIES[0], ecolor=MUTED)
    ax.set_yticks(y, [pretty(f) for f in top.feature])
    ax.set_xlabel("Drop in test PR-AUC when the feature is shuffled")
    ax.set_title("What the model relies on", loc="left")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(os.path.join(args.figures, "feature_importance.png"), dpi=200)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    label_y = []
    for color, name in zip(SERIES, ["1 home", "2-9 homes", "10+ homes"]):
        g = km[km.group == name]
        ax.plot(g.month, g.share_activated * 100, color=color, lw=2)
        label_y.append([name, g.share_activated.iloc[-1] * 100, color])
    label_y.sort(key=lambda r: r[1])
    for i in range(1, len(label_y)):
        label_y[i][1] = max(label_y[i][1], label_y[i - 1][1] + 3.2)
    for name, yv, color in label_y:
        ax.plot([60.5, 62], [yv, yv], color=color, lw=2)
        ax.text(62.5, yv, name, color=INK, fontsize=9, va="center")
    ax.set_xlim(0, 74)
    ax.set_xticks(range(0, 61, 12))
    ax.set_xlabel("Months since grant")
    ax.set_ylabel("Permissions activated (%)")
    ax.set_title("Most permissions that start do so in the first year", loc="left")
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(os.path.join(args.figures, "km_activation_by_size.png"), dpi=200)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(4.8, 4.6))
    bins = pd.qcut(p_test, 10, duplicates="drop")
    cal = pd.DataFrame({"p": p_test, "y": test.never_built}).groupby(bins, observed=True).mean()
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls="--")
    ax.plot(cal.p, cal.y, color=SERIES[0], lw=2, marker="o", ms=5)
    ax.set_xlabel("Predicted probability never built")
    ax.set_ylabel("Observed share never built")
    ax.set_title("Calibration on 2021 test grants", loc="left")
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(os.path.join(args.figures, "calibration_gradient_boosting.png"), dpi=200)
    plt.close(fig)

    print("Writing tables...")
    tables = {"model_metrics": metrics, "model_tuning": tuning, "ablation_results": ablation,
              "error_breakdown": breakdown, "error_examples": confident.reset_index(drop=True),
              "feature_importance": importance, "km_curves": km, "survival_metrics": survival,
              "robustness_results": robustness,
              "test_predictions": out}
    for name, frame in tables.items():
        con.execute(f"DROP TABLE IF EXISTS {name}")
        frame.to_sql(name, con, index=False)
    con.execute("DROP TABLE IF EXISTS model_run")
    pd.DataFrame([{"run_at": pd.Timestamp.now(tz="UTC").isoformat(), "best_params": json.dumps(best),
                   "threshold": thr, "label_noise_low_link_share": json.dumps(label_noise.round(4).to_dict())}]).to_sql("model_run", con, index=False)
    con.commit()
    con.close()
    print(metrics[metrics.split == "test"][["model", "roc_auc", "pr_auc", "brier", "precision", "recall", "f1"]].round(3).to_string(index=False))
    print(survival.round(3).to_string(index=False))
    print(f"Done in {time.time() - started:,.0f}s")


if __name__ == "__main__":
    main()
