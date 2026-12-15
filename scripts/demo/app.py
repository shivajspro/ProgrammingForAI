"""Web app (Gradio) for the project demo.

Run in Colab with notebook 08, or locally:
    python scripts/demo/app.py --db path/to/pai_project.db [--share]

Every number is computed live from the project database with the project's own training code
(scripts/models/train_models.py, via the Demo class in interactive.py). Nothing is written to the database.
"""
import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import interactive as ia  # noqa: E402

TITLE = "Predicting the Non-Commencement of Irish Housing Developments"
SUBTITLE = "Using Open Data and Machine Learning"
DEFAULT_MODELS = ["Council history", "Logistic regression", "Random forest", "Gradient boosting"]
CSS = """
.stat-row {display:flex; gap:12px; flex-wrap:wrap; margin:6px 0 4px 0}
.stat {flex:1 1 150px; border:1px solid #d6dde6; border-radius:10px; padding:10px 14px; background:#f7f9fc}
.stat .n {font-size:22px; font-weight:700; color:#1f4e79}
.stat .l {font-size:12px; color:#555}
.big {font-size:15px}
"""


def closed(fig):
    plt.close(fig)
    return fig


class App:
    def __init__(self, db_path):
        self.demo = ia.Demo(db_path)

    # ------------------------------------------------------------ header
    def stats_html(self):
        d = self.demo
        cards = [(f"{len(d.data):,}", "permissions for new homes (2015–2021)"),
                 (f"{d.data.never_built.mean():.1%}", "never started before expiry"),
                 (f"{len(d.train):,} / {len(d.valid):,} / {len(d.test):,}", "train 2015–19 / validate 2020 / test 2021"),
                 ("5 datasets", "planning, building control, census, boundaries, prices")]
        inner = "".join(f"<div class='stat'><div class='n'>{n}</div><div class='l'>{lab}</div></div>" for n, lab in cards)
        return f"<div class='stat-row'>{inner}</div>"

    # ------------------------------------------------------------ tab 1
    def compare(self, models, group_labels):
        if not models:
            return "Tick at least one model.", pd.DataFrame(), None
        groups = [ia.GROUPS[g] for g in group_labels]
        if not groups and any(m in ia.LEARNERS for m in models):
            return "Tick at least one feature group for the learning models.", pd.DataFrame(), None
        table = self.demo.compare([m for m in ia.MODELS if m in models], groups, progress=lambda _: None)
        shown = table.copy()
        for col in ["ROC-AUC", "PR-AUC", "Brier", "Precision", "Recall"]:
            shown[col] = shown[col].map("{:.3f}".format)
        shown["Report PR-AUC"] = shown["Report PR-AUC"].map(lambda v: "" if v is None or pd.isna(v) else f"{v:.3f}")
        shown["Train time (s)"] = shown["Train time (s)"].map("{:.1f}".format)
        shown = shown.rename(columns={"Features": "Feat.", "Precision": "Prec.", "Report PR-AUC": "In report",
                                      "Train time (s)": "Secs"})
        best = table.sort_values("PR-AUC", ascending=False).iloc[0]
        all_groups = set(groups) == set(ia.ALL_GROUPS)
        note = ("With all feature groups ticked, each live PR-AUC should equal the report's (last column)." if all_groups
                else "Some feature groups are off, so this is a live ablation; compare with the full model.")
        status = (f"**Trained on {len(self.demo.train):,} permissions (2015–2019), scored on {len(self.demo.test):,} "
                  f"unseen 2021 permissions.** Random guessing scores {self.demo.test.never_built.mean():.3f}. "
                  f"Best here: **{best.Model}** (PR-AUC {best['PR-AUC']:.3f}). {note}")
        return status, shown, closed(ia.plot_compare(table, self.demo.test.never_built.mean()))

    # ------------------------------------------------------------ tab 2
    def threshold(self, model, threshold, top_pct, group_labels):
        groups = [ia.GROUPS[g] for g in group_labels] or ia.ALL_GROUPS
        v = self.demo.threshold_view(model, groups, threshold, top_pct / 100)
        md = (f"| Measure | Value |\n|---|---|\n"
              f"| Permissions flagged | **{v['flagged']:.0%}** |\n"
              f"| Of those flagged, never started (precision) | **{v['precision']:.0%}** |\n"
              f"| Of all never started, caught (recall) | **{v['recall']:.0%}** |\n"
              f"| Correctly flagged / false alarms | {v['tp']:,} / {v['fp']:,} |\n"
              f"| Missed / correctly cleared | {v['fn']:,} / {v['tn']:,} |\n"
              f"| Top {top_pct}% riskiest ({v['top_k']:,} permissions): never started | **{v['top_share_never']:.0%}** "
              f"({v['top_share_never'] / v['base_rate']:.1f}× the average {v['base_rate']:.0%}) |\n"
              f"| Threshold chosen on 2020 for this model | {v['chosen_threshold']:.2f} |")
        return md, closed(ia.plot_threshold(self.demo, model, groups, threshold))

    # ------------------------------------------------------------ tab 3
    def lookup(self, council, ref, group_labels):
        groups = [ia.GROUPS[g] for g in group_labels] or ia.ALL_GROUPS
        result = self.demo.permission(council.strip(), ref.strip(), ia.LEARNERS + ["Council history"], groups)
        if result is None:
            return "Not found in the cohort. Use the full council name (e.g. *Meath County Council*) and the reference.", pd.DataFrame()
        facts, preds = result
        outcome = facts.pop("What happened")
        desc = facts.pop("Description")
        md = (f"### {facts['Council']} · {facts['Reference']}\n"
              f"**What happened:** {outcome}  \n"
              f"**Homes:** {facts['Homes']} · **Granted:** {facts['Granted']} · **Expires:** {facts['Expires']}  \n"
              f"**In the data as:** {facts['Data split']}\n\n> {desc}")
        table = pd.DataFrame([{"Model": m, "Risk of never starting": f"{p:.0%}", "Decision": "flagged" if f else "not flagged"}
                              for m, (p, f) in preds.items()])
        return md, table

    # ------------------------------------------------------------ tab 4
    def rates(self, by):
        return closed(ia.plot_rates(self.demo.rates_by(ia.BREAKDOWNS[by]), by))

    def timing(self, groups):
        if not groups:
            fig, ax = plt.subplots(figsize=(6.5, 1.2)); ax.axis("off")
            ax.text(0.5, 0.5, "Tick one or more groups", ha="center", va="center")
            return closed(fig)
        return closed(ia.plot_km(self.demo, list(groups)))


def build(db_path):
    import gradio as gr

    app = App(db_path)
    group_choices = list(ia.GROUPS)
    km_choices = list(app.demo.km.group.unique())
    first_example = list(ia.EXAMPLES)[0]

    with gr.Blocks(title=TITLE) as ui:
        gr.Markdown(f"# {TITLE}\n### {SUBTITLE}")
        gr.HTML(app.stats_html())

        with gr.Tab("1 · Compare models"):
            with gr.Row():
                with gr.Column(scale=1, min_width=260):
                    models = gr.CheckboxGroup(ia.MODELS, value=DEFAULT_MODELS, label="Models to train")
                    groups = gr.CheckboxGroup(group_choices, value=group_choices, label="Features the learning models may use")
                    run = gr.Button("Train and compare", variant="primary")
                    gr.Markdown("Baselines ignore the feature choice. The random forest takes the longest to train.")
                with gr.Column(scale=3):
                    status = gr.Markdown("Press **Train and compare**.", elem_classes="big")
                    table = gr.Dataframe(value=pd.DataFrame(columns=["Model", "Feat.", "ROC-AUC", "PR-AUC", "Brier", "Prec.", "Recall", "In report", "Secs"]),
                                         label="Scores on the 2021 test year", interactive=False, wrap=True)
                    chart = gr.Plot(label="PR-AUC (higher is better)")
            run.click(app.compare, [models, groups], [status, table, chart])

        with gr.Tab("2 · Threshold and risk list"):
            gr.Markdown("A permission is **flagged** when its risk is at or above the threshold. Lower thresholds catch more "
                        "never-started permissions but raise more false alarms. Uses the feature groups ticked in tab 1.")
            with gr.Row():
                with gr.Column(scale=1, min_width=260):
                    pick = gr.Dropdown(ia.LEARNERS + ["Council history"], value="Gradient boosting", label="Model")
                    thr = gr.Slider(0.05, 0.85, value=0.23, step=0.01, label="Flag if risk ≥")
                    top = gr.Slider(5, 50, value=10, step=5, label="Top-risk list (% of permissions)")
                with gr.Column(scale=3):
                    thr_md = gr.Markdown()
                    thr_plot = gr.Plot(label="Precision and recall on the 2021 test year")
            for comp in (pick, thr, top):
                comp.change(app.threshold, [pick, thr, top, groups], [thr_md, thr_plot])

        with gr.Tab("3 · Check a permission"):
            with gr.Row():
                with gr.Column(scale=1, min_width=300):
                    example = gr.Dropdown(list(ia.EXAMPLES), value=first_example, label="Example")
                    council = gr.Textbox(value=ia.EXAMPLES[first_example][0], label="Council")
                    ref = gr.Textbox(value=ia.EXAMPLES[first_example][1], label="Planning reference")
                    look = gr.Button("Predict", variant="primary")
                with gr.Column(scale=2):
                    facts = gr.Markdown()
                    preds = gr.Dataframe(label="Predicted risk (models trained on 2015–2019)", interactive=False)
            example.change(lambda e: ia.EXAMPLES[e], example, [council, ref])
            look.click(app.lookup, [council, ref, groups], [facts, preds])

        with gr.Tab("4 · Explore the data"):
            with gr.Row():
                with gr.Column():
                    by = gr.Dropdown(list(ia.BREAKDOWNS), value="Grant year", label="Never-started share by")
                    rates_plot = gr.Plot(label="Never-started share")
                with gr.Column():
                    km = gr.CheckboxGroup(km_choices, value=["1 home", "2-9 homes", "10+ homes"], label="Timing curves")
                    km_plot = gr.Plot(label="Started over time")
            by.change(app.rates, by, rates_plot)
            km.change(app.timing, km, km_plot)

        with gr.Tab("About"):
            gr.Markdown(
                "**Data.** Five open datasets (CC BY 4.0, downloaded by code on 9 Dec 2026): the National Planning Application "
                "Database (API), Building Control Management System commencement notices, Census 2022 small-area statistics, "
                "small-area boundaries and the CSO house-price index (API).\n\n"
                "**Pipeline.** Raw data is stored unchanged in SQLite, cleaned with logged rules, and each commencement notice is "
                "linked to the permission it cites with a standard reference key checked against grant dates. A permission is "
                "*never started* if no confirmed notice is dated before its expiry.\n\n"
                "**Models.** Trained on grants from 2015–2019, settings chosen on 2020, scored once on 2021. PR-AUC is the main "
                "metric because never-started permissions are the minority; random guessing scores the never-started share.\n\n"
                "**Finding.** All learning models beat guessing and council history but not each other; the planning record "
                "carries most of the signal. Code: github.com/shivajspro/ProgrammingForAI")

        ui.load(app.threshold, [pick, thr, top, groups], [thr_md, thr_plot])
        ui.load(app.rates, by, rates_plot)
        ui.load(app.timing, km, km_plot)
        ui.load(app.lookup, [council, ref, groups], [facts, preds])
    return ui


def launch(db_path, share=True, **kwargs):
    import gradio as gr

    ui = build(db_path)
    ui.queue(default_concurrency_limit=1)
    return ui.launch(share=share, theme=gr.themes.Soft(primary_hue="blue"), css=CSS, **kwargs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--db", required=True, help="path to pai_project.db")
    parser.add_argument("--share", action="store_true", help="create a temporary public link")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    launch(args.db, share=args.share, server_port=args.port)
