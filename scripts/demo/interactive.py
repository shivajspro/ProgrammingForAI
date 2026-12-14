"""Live demo logic and charts used by the web app (app.py, notebook 08).

The Demo class uses the project's own training code and the real database, so every number the app shows
is computed live. Nothing is written to the database.
"""
import json
import os
import textwrap
import sqlite3
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models"))
import train_models as tm  # noqa: E402

MODELS = ["Majority rate", "Council history", "Logistic regression", "Random forest", "Gradient boosting"]
LEARNERS = ["Logistic regression", "Random forest", "Gradient boosting"]
STORED_NAME = {"Council history": "Council historical rate"}
GROUPS = {"Project (planning record)": "project", "Place (Census 2022)": "place",
          "Market (prices, recent activity)": "market", "Council": "council"}
ALL_GROUPS = list(GROUPS.values())
COLOURS = {"Majority rate": "#b0b0b0", "Council history": "#8c8c8c", "Logistic regression": "#f47230",
           "Random forest": "#00b894", "Gradient boosting": "#257de0"}
EXAMPLES = {
    "Correctly flagged: housing scheme, never started (Tipperary 20424)": ("Tipperary County Council", "20424"),
    "Correctly cleared: rural house, built (Roscommon 20581)": ("Roscommon County Council", "20581"),
    "False alarm: flagged but built (Meath 211088)": ("Meath County Council", "211088"),
    "Missed: looked safe, never started (Limerick 21551)": ("Limerick County Council", "21551"),
    "Demo trace: Westmeath 2159": ("Westmeath County Council", "2159"),
}
BREAKDOWNS = {"Council": "council_key", "Grant year": "grant_year", "Scheme size": "unit_band",
              "Region": "nuts3_region", "Urban or rural": "sa_urban"}


class Demo:
    def __init__(self, db_path):
        con = sqlite3.connect(db_path)
        df = pd.read_sql("SELECT * FROM model_features", con)
        for col in tm.CATEGORICAL:
            df[col] = df[col].astype(str)
        df["never_built"] = 1 - df.activated
        self.data = df
        self.train, self.valid, self.test = (df[df.split == s].reset_index(drop=True) for s in ["train", "valid", "test"])
        self.best = json.loads(pd.read_sql("SELECT best_params FROM model_run", con).best_params[0])
        self.stored = pd.read_sql("SELECT model, pr_auc FROM model_metrics WHERE split = 'test'", con).set_index("model").pr_auc
        self.km = pd.read_sql("SELECT * FROM km_curves", con)
        self.info = pd.read_sql(
            "SELECT p.application_id, p.council, p.application_number, p.effective_grant_date, p.effective_expiry_date, "
            "p.residential_units, p.development_description, o.first_commencement_date "
            "FROM clean_planning_applications p JOIN permission_outcomes o USING (application_id) WHERE o.in_cohort = 1", con)
        con.close()
        self.cache = {}

    # ---------------------------------------------------------------- training
    def fit(self, model, groups):
        """Train one model on 2015-2019 and return validation and test probabilities (cached)."""
        groups = tuple(g for g in ALL_GROUPS if g in groups)
        key = (model, groups if model in LEARNERS else ())
        if key in self.cache:
            return self.cache[key]
        started = time.time()
        y = self.train.never_built
        if model == "Majority rate":
            rate = y.mean()
            pv, pt, fitted = np.full(len(self.valid), rate), np.full(len(self.test), rate), None
        elif model == "Council history":
            rate, by_council = y.mean(), self.train.groupby("council_key").never_built.mean()
            pv = self.valid.council_key.map(by_council).fillna(rate).values
            pt = self.test.council_key.map(by_council).fillna(rate).values
            fitted = None
        else:
            if not groups:
                raise ValueError("Choose at least one feature group for the learning models.")
            num, cat = tm.columns_for(list(groups))
            cols = num + cat
            if model == "Logistic regression":
                fitted = tm.linear_pipeline(num, cat, LogisticRegression(max_iter=3000, C=0.5))
            elif model == "Random forest":
                fitted = tm.forest_pipeline(num, cat)
            else:
                fitted = tm.tree_pipeline(num, cat, **self.best)
            fitted.fit(self.train[cols], y)
            pv, pt = fitted.predict_proba(self.valid[cols])[:, 1], fitted.predict_proba(self.test[cols])[:, 1]
            fitted = (fitted, cols)
        result = {"model": model, "groups": key[1], "p_valid": pv, "p_test": pt, "fitted": fitted,
                  "threshold": tm.best_threshold(self.valid.never_built, pv), "seconds": time.time() - started}
        self.cache[key] = result
        return result

    def compare(self, models, groups, progress=print):
        rows = []
        for model in models:
            progress(f"Training {model}...")
            r = self.fit(model, groups)
            s = tm.scores(self.test.never_built.values, r["p_test"], r["threshold"])
            full = model not in LEARNERS or set(r["groups"]) == set(ALL_GROUPS)
            stored = self.stored.get(STORED_NAME.get(model, model)) if full else None
            rows.append({"Model": model,
                         "Features": "–" if model not in LEARNERS else f"{len(tm.columns_for(list(r['groups']))[0] + tm.columns_for(list(r['groups']))[1])}",
                         "ROC-AUC": s["roc_auc"], "PR-AUC": s["pr_auc"], "Brier": s["brier"],
                         "Precision": s["precision"], "Recall": s["recall"],
                         "Report PR-AUC": stored, "Train time (s)": r["seconds"]})
        return pd.DataFrame(rows)

    # ---------------------------------------------------------------- threshold and top-risk list
    def threshold_view(self, model, groups, threshold, top_share):
        r = self.fit(model, groups)
        y, p = self.test.never_built.values, r["p_test"]
        flag = p >= threshold
        tp, fp = int((flag & (y == 1)).sum()), int((flag & (y == 0)).sum())
        fn, tn = int((~flag & (y == 1)).sum()), int((~flag & (y == 0)).sum())
        k = max(1, int(round(len(p) * top_share)))
        top = np.argsort(-p, kind="stable")[:k]
        return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "flagged": flag.mean(),
                "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1),
                "top_k": k, "top_share_never": y[top].mean(), "base_rate": y.mean(),
                "chosen_threshold": r["threshold"]}

    # ---------------------------------------------------------------- one permission
    def permission(self, council, ref, models, groups):
        row = self.info[(self.info.council == council) & (self.info.application_number == str(ref))]
        if row.empty:
            return None
        row = row.iloc[0]
        feat = self.data[self.data.application_id == row.application_id].iloc[0]
        out = {"Council": row.council, "Reference": row.application_number, "Homes": int(row.residential_units),
               "Granted": str(row.effective_grant_date)[:10], "Expires": str(row.effective_expiry_date)[:10],
               "Description": textwrap.shorten(str(row.development_description), 420, placeholder=" …"),
               "What happened": (f"Started on {str(row.first_commencement_date)[:10]}" if feat.activated == 1
                                 else "Never started before expiry"),
               "Data split": {"train": "training years (2015-2019)", "valid": "validation year (2020)",
                              "test": "test year (2021): never seen in training"}[feat.split]}
        preds = {}
        frame = {"train": self.train, "valid": self.valid, "test": self.test}[feat.split]
        idx = frame.index[frame.application_id == row.application_id][0]
        for model in models:
            r = self.fit(model, groups)
            if r["fitted"] is None:
                p = r["p_test"][0] if model == "Majority rate" else None
                if model == "Council history":
                    rate = self.train.never_built.mean()
                    p = self.train.groupby("council_key").never_built.mean().get(feat.council_key, rate)
                elif p is None:
                    p = self.train.never_built.mean()
            else:
                fitted, cols = r["fitted"]
                p = fitted.predict_proba(frame.loc[[idx], cols])[0, 1]
            preds[model] = (float(p), float(p) >= r["threshold"])
        return out, preds

    # ---------------------------------------------------------------- data exploration
    def rates_by(self, column):
        g = self.data.groupby(column).agg(permissions=("never_built", "size"), never_built=("never_built", "mean")).reset_index()
        if column == "sa_urban":
            g[column] = g[column].map({1: "Urban", 0: "Rural", 1.0: "Urban", 0.0: "Rural"}).fillna("Unknown")
        if column == "council_key":
            g = g.sort_values("never_built", ascending=False)
            g[column] = g[column].str.title()
        if column == "grant_year":
            g[column] = g[column].astype(int)
        if column == "unit_band":
            order = {"1": 0, "2-4": 1, "2-9": 1, "5-9": 2, "10-49": 3, "50+": 4}
            g = g.sort_values(column, key=lambda c: c.map(order).fillna(9))
        return g


# -------------------------------------------------------------------- charts
def plot_compare(table, base_rate):
    fig, ax = plt.subplots(figsize=(7, 0.55 * len(table) + 1.2))
    ax.barh(table.Model[::-1], table["PR-AUC"][::-1], color=[COLOURS[m] for m in table.Model[::-1]])
    for y, v in enumerate(table["PR-AUC"][::-1]):
        ax.text(v + 0.005, y, f"{v:.3f}", va="center", fontsize=9)
    ax.axvline(base_rate, ls="--", color="#666666", lw=1)
    ax.text(base_rate, len(table) - 0.45, " random guessing", fontsize=8, color="#666666")
    ax.set_xlim(0, max(0.55, table["PR-AUC"].max() + 0.08))
    ax.set_xlabel("PR-AUC on 2021 test grants (higher is better)")
    ax.set_title("Live model comparison")
    fig.tight_layout()
    return fig


def plot_threshold(demo, model, groups, threshold):
    r = demo.fit(model, groups)
    y, p = demo.test.never_built.values, r["p_test"]
    precision, recall, thr = precision_recall_curve(y, p)
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.plot(recall, precision, color=COLOURS[model], lw=2)
    flag = p >= threshold
    rec, prec = (flag & (y == 1)).sum() / max(y.sum(), 1), (flag & (y == 1)).sum() / max(flag.sum(), 1)
    ax.scatter([rec], [prec], s=60, color="#191919", zorder=3)
    ax.annotate(f"threshold {threshold:.2f}", (rec, prec), textcoords="offset points", xytext=(8, 8), fontsize=9)
    ax.axhline(y.mean(), ls="--", color="#666666", lw=1)
    ax.set_xlabel("Recall (share of never-built permissions caught)")
    ax.set_ylabel("Precision (flagged that are never built)")
    ax.set_title(f"{model}: precision vs recall (PR-AUC {average_precision_score(y, p):.3f})")
    ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.02)
    fig.tight_layout()
    return fig


def plot_rates(table, column_label):
    col = table.columns[0]
    fig, ax = plt.subplots(figsize=(7, max(2.6, 0.28 * len(table) + 1)))
    labels = table[col].astype(str)
    ax.barh(labels[::-1], table.never_built[::-1] * 100, color="#257de0")
    for y, (v, n) in enumerate(zip(table.never_built[::-1], table.permissions[::-1])):
        ax.text(v * 100 + 0.5, y, f"{v:.0%}  (n={n:,})", va="center", fontsize=8)
    ax.set_xlim(0, max(60, table.never_built.max() * 100 + 15))
    ax.set_xlabel("Share never started (%)")
    ax.set_title(f"Never-started share by {column_label.lower()}")
    fig.tight_layout()
    return fig


def plot_km(demo, groups):
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    for g in groups:
        d = demo.km[demo.km.group == g]
        ax.step(d.month, d.share_activated * 100, where="post", lw=2, label=g)
    ax.set_xlabel("Months since grant"); ax.set_ylabel("Started (%)")
    ax.set_xlim(0, 62); ax.set_ylim(0, 80); ax.legend(frameon=False, fontsize=8)
    ax.set_title("Share of permissions started over time")
    fig.tight_layout()
    return fig
