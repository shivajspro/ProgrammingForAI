"""Interactive demo panel for notebook 08.

The logic (Demo class) uses the project's own training code and the real database, so every number the
panel shows is computed live. build_ui() wraps it in ipywidgets tabs for Google Colab. Nothing is written
to the database.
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


# -------------------------------------------------------------------- the panel
def build_ui(db_path):
    import ipywidgets as w
    from IPython.display import display

    demo = Demo(db_path)
    style = {"description_width": "initial"}

    def show(out, *objs, clear=True):
        with out:
            if clear:
                out.clear_output(wait=True)
            for o in objs:
                if isinstance(o, plt.Figure):
                    display(o)
                    plt.close(o)
                else:
                    display(o)

    # shared feature-group choice
    group_boxes = {label: w.Checkbox(value=True, description=label, style=style, indent=False) for label in GROUPS}
    chosen_groups = lambda: [GROUPS[label] for label, box in group_boxes.items() if box.value]  # noqa: E731
    groups_panel = w.VBox([w.HTML("<b>Features the learning models may use</b>"), *group_boxes.values()])

    # ---- tab 1: compare models
    model_boxes = {m: w.Checkbox(value=m in ("Council history", "Logistic regression", "Gradient boosting"),
                                 description=m, style=style, indent=False) for m in MODELS}
    run = w.Button(description="Train and compare", button_style="primary", icon="play")
    out1 = w.Output()

    def on_run(_):
        models = [m for m, b in model_boxes.items() if b.value]
        if not models:
            show(out1, w.HTML("Tick at least one model."))
            return
        status = w.HTML()
        show(out1, status)
        try:
            table = demo.compare(models, chosen_groups(), progress=lambda msg: setattr(status, "value", msg))
        except ValueError as error:
            status.value = str(error)
            return
        status.value = (f"Trained on {len(demo.train):,} permissions (2015-2019), scored on {len(demo.test):,} unseen "
                        f"2021 permissions. Random guessing scores {demo.test.never_built.mean():.3f}. "
                        "'Report PR-AUC' is shown when all feature groups are ticked; the live score should match it.")
        shown = table.copy()
        for col in ["ROC-AUC", "PR-AUC", "Brier", "Precision", "Recall"]:
            shown[col] = shown[col].map("{:.3f}".format)
        shown["Report PR-AUC"] = shown["Report PR-AUC"].map(lambda v: "" if v is None or pd.isna(v) else f"{v:.3f}")
        shown["Train time (s)"] = shown["Train time (s)"].map("{:.1f}".format)
        show(out1, status, w.HTML(shown.to_html(index=False)), plot_compare(table, demo.test.never_built.mean()))

    run.on_click(on_run)
    tab1 = w.VBox([w.HTML("<b>Models to train</b>"), w.HBox(list(model_boxes.values())), groups_panel, run, out1])

    # ---- tab 2: threshold and top-risk list
    model_pick = w.Dropdown(options=LEARNERS + ["Council history"], value="Gradient boosting", description="Model", style=style)
    thr = w.FloatSlider(value=0.23, min=0.05, max=0.85, step=0.01, description="Flag if risk ≥", style=style,
                        continuous_update=False, readout_format=".2f", layout=w.Layout(width="420px"))
    top = w.IntSlider(value=10, min=5, max=50, step=5, description="Top-risk list (%)", style=style,
                      continuous_update=False, layout=w.Layout(width="420px"))
    out2 = w.Output()

    def on_threshold(_=None):
        v = demo.threshold_view(model_pick.value, chosen_groups(), thr.value, top.value / 100)
        html = (f"<table style='font-size:14px'>"
                f"<tr><td>Permissions flagged</td><td><b>{v['flagged']:.0%}</b></td></tr>"
                f"<tr><td>Of those flagged, never started (precision)</td><td><b>{v['precision']:.0%}</b></td></tr>"
                f"<tr><td>Of all never started, caught (recall)</td><td><b>{v['recall']:.0%}</b></td></tr>"
                f"<tr><td>Correctly flagged / false alarms</td><td>{v['tp']:,} / {v['fp']:,}</td></tr>"
                f"<tr><td>Missed / correctly cleared</td><td>{v['fn']:,} / {v['tn']:,}</td></tr>"
                f"<tr><td>Top {top.value}% riskiest ({v['top_k']:,} permissions): never started</td>"
                f"<td><b>{v['top_share_never']:.0%}</b> ({v['top_share_never'] / v['base_rate']:.1f}× the average {v['base_rate']:.0%})</td></tr>"
                f"<tr><td>Threshold chosen on 2020 for this model</td><td>{v['chosen_threshold']:.2f}</td></tr></table>")
        show(out2, w.HTML(html), plot_threshold(demo, model_pick.value, chosen_groups(), thr.value))

    for widget in (model_pick, thr, top):
        widget.observe(on_threshold, names="value")
    show_btn = w.Button(description="Show", icon="eye")
    show_btn.on_click(on_threshold)
    tab2 = w.VBox([w.HTML("Move the sliders: a lower threshold catches more never-started permissions but raises more false alarms. "
                          "(Uses the feature groups ticked in the first tab.)"),
                   model_pick, thr, top, show_btn, out2])

    # ---- tab 3: one permission
    preset = w.Dropdown(options=list(EXAMPLES), description="Example", style=style, layout=w.Layout(width="560px"))
    council = w.Text(value=EXAMPLES[preset.value][0], description="Council", style=style, layout=w.Layout(width="420px"))
    ref = w.Text(value=EXAMPLES[preset.value][1], description="Planning reference", style=style)
    look = w.Button(description="Predict", button_style="primary", icon="search")
    out3 = w.Output()

    def on_preset(change):
        council.value, ref.value = EXAMPLES[change["new"]]

    def on_look(_):
        status = w.HTML("Training models if needed...")
        show(out3, status)
        result = demo.permission(council.value.strip(), ref.value.strip(), LEARNERS + ["Council history"], chosen_groups())
        if result is None:
            status.value = "Not in the cohort. Check the council name (e.g. 'Meath County Council') and reference."
            return
        facts, preds = result
        rows = "".join(f"<tr><td>{k}</td><td>{v}</td></tr>" for k, v in facts.items())
        prow = "".join(f"<tr><td>{m}</td><td><b>{p:.0%}</b></td><td>{'flagged' if f else 'not flagged'}</td></tr>"
                       for m, (p, f) in preds.items())
        show(out3, w.HTML(f"<table style='font-size:14px'>{rows}</table><br><b>Predicted risk of never starting</b>"
                          f"<table style='font-size:14px'><tr><th>Model</th><th>Risk</th><th>Decision</th></tr>{prow}</table>"))

    preset.observe(on_preset, names="value")
    look.on_click(on_look)
    tab3 = w.VBox([w.HTML("Pick an example or type any council and reference from the cohort."), preset, council, ref, look, out3])

    # ---- tab 4: explore the data
    by = w.Dropdown(options=list(BREAKDOWNS), value="Grant year", description="Never-started share by", style=style)
    km_groups = w.SelectMultiple(options=list(demo.km.group.unique()), value=("1 home", "2-9 homes", "10+ homes"),
                                 description="Timing curves", style=style, rows=6)
    out4a, out4b = w.Output(), w.Output()

    def on_by(_=None):
        show(out4a, plot_rates(demo.rates_by(BREAKDOWNS[by.value]), by.value))

    def on_km(_=None):
        if not km_groups.value:
            show(out4b, w.HTML("Select one or more groups (hold Ctrl or Cmd to pick several)."))
            return
        show(out4b, plot_km(demo, list(km_groups.value)))

    by.observe(on_by, names="value")
    km_groups.observe(on_km, names="value")
    tab4 = w.VBox([by, out4a, km_groups, out4b])

    tabs = w.Tab(children=[tab1, tab2, tab3, tab4])
    for i, name in enumerate(["1. Compare models", "2. Threshold", "3. One permission", "4. Explore data"]):
        tabs.set_title(i, name)
    display(w.HTML(f"<h3>From Permission to Construction – interactive demo</h3>"
                   f"<p>{len(demo.data):,} permissions for new homes · train 2015–2019 · validate 2020 · test 2021</p>"), tabs)
    on_by()
    on_km()
    return demo, tabs
