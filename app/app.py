"""FraudLens demo app (Member 3). Run:  python app/app.py
Shows ONLY measured results read from reports/*.csv. No fake predictions:
if the model file is missing, Live Detection says so."""
import json
import sys
from pathlib import Path

import gradio as gr
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.common.config import FEATURES  # noqa: E402
from src.supervised.predict import MODEL_PATH, predict_transaction  # noqa: E402

REPORTS = ROOT / "reports"
CFG = json.load(open(ROOT / "models" / "model_config.json"))
THRESHOLD = float(CFG["threshold"])
SAMPLES_PATH = Path(__file__).resolve().parent / "sample_transactions.csv"

# ---------- lazy model + explainer (the app still opens without the model file) ----------
_state = {"model": None, "explainer": None, "error": None}


def get_model():
    if _state["model"] is None and _state["error"] is None:
        try:
            import joblib
            _state["model"] = joblib.load(MODEL_PATH)
        except Exception as e:  # missing file, version mismatch...
            _state["error"] = f"{type(e).__name__}: {e}"
    return _state["model"]


def get_explainer():
    if _state["explainer"] is None and get_model() is not None:
        from src.explain.shap_utils import Explainer
        _state["explainer"] = Explainer(get_model())
    return _state["explainer"]


def read_csv(name):
    p = REPORTS / name
    return pd.read_csv(p) if p.exists() else None


def show_csv(name, note="(file not found in reports/, this result is pending)"):
    df = read_csv(name)
    return df.round(4) if df is not None else pd.DataFrame({"info": [note]})


def img(name):
    p = REPORTS / name
    return str(p) if p.exists() else None


# ---------- Live detection ----------
def load_samples():
    if SAMPLES_PATH.exists():
        return pd.read_csv(SAMPLES_PATH)
    return None


SAMPLES = load_samples()
SAMPLE_CHOICES = list(SAMPLES["sample_name"]) if SAMPLES is not None else []


def sample_to_json(name):
    if SAMPLES is None or not name:
        return ""
    row = SAMPLES[SAMPLES["sample_name"] == name].iloc[0]
    return json.dumps({c: float(row[c]) for c in FEATURES}, indent=1)


def _reasons_plot(expl, X):
    import matplotlib.pyplot as plt
    r = expl.top_reasons(X, k=8).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.barh(r["feature"], r["shap_logodds"], color=["#c0392b" if v > 0 else "#2471a3" for v in r["shap_logodds"]])
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("SHAP (raw log-odds): red = toward fraud, blue = toward legitimate")
    fig.tight_layout()
    return fig


def detect(json_text):
    empty = (None, None, None)
    if get_model() is None:
        return ("Model file not available: " + str(_state["error"]) +
                "\n\nNo prediction is shown because none can be computed.",) + empty
    try:
        data = json.loads(json_text)
        if not isinstance(data, dict):
            raise ValueError("Input must be a JSON object {feature: value}")
        missing = [c for c in FEATURES if c not in data]
        if missing:
            raise ValueError(f"Missing fields: {missing}")
        X = pd.DataFrame([{c: float(data[c]) for c in FEATURES}])
        if not np.isfinite(X.values).all():
            raise ValueError("All values must be finite numbers")
        if X.loc[0, "Amount"] < 0:
            raise ValueError("Amount must be >= 0")
    except Exception as e:
        return (f"Invalid input: {e}",) + empty
    out = predict_transaction(X, THRESHOLD, model=get_model()).iloc[0]
    verdict = "FLAG: possible fraud" if out["prediction"] == 1 else "No alert"
    msg = (f"### {verdict}\n\n**Fraud probability (calibrated):** {out['fraud_probability']:.4f}  \n"
           f"**Risk level:** {out['risk_level']}  \n**Decision threshold:** {THRESHOLD}\n\n"
           "_A model output, not a verdict: a human should review flagged transactions._")
    table, fig = None, None
    try:
        expl = get_explainer()
        table = expl.top_reasons(X, k=8).round(3)
        fig = _reasons_plot(expl, X)
    except Exception as e:
        msg += f"\n\n(Explanation unavailable: {e})"
    return msg, table, fig


def detect_csv(file):
    if file is None:
        return None, "Upload a CSV with columns: " + ", ".join(FEATURES[:3]) + ", ... , Amount"
    if get_model() is None:
        return None, "Model file not available: " + str(_state["error"])
    try:
        df = pd.read_csv(file)
        if len(df) > 5000:
            raise ValueError("Max 5,000 rows per upload")
        res = predict_transaction(df, THRESHOLD, model=get_model())
        res["fraud_probability"] = res["fraud_probability"].round(4)
        return res.reset_index(drop=True), f"{int(res['prediction'].sum())} of {len(res)} transactions flagged."
    except Exception as e:
        return None, f"Invalid file: {e}"


# ---------- Static pages (only measured numbers) ----------
OVERVIEW = f"""
# FraudLens: credit-card fraud detection
Student project (ULB / Kaggle credit-card dataset, 284,807 transactions, 492 frauds = 0.17%).

**Final model:** {CFG.get('model')} with {CFG.get('calibration')} calibration, decision threshold **{THRESHOLD}**
(chosen on a validation block from day 1, never on the test day).

**Evaluation protocol:** chronological split. Train/tune on day 1, final test on day 2 (140,021 transactions, 211 frauds), used once.

**Day-2 result of the chosen model:** 165 of 211 frauds detected (recall 0.782), 141 false alerts (precision 0.539).
Financial loss 10,477 vs 26,889 with no detection (cost assumption: a missed fraud costs its Amount, a false alert costs {CFG.get('c_fp_assumption')}).

**Honest caveats:** the day boundary and the cost of a false alert are assumptions; precision falls from 0.95 (validation) to 0.54 (day 2), a sign of drift with only two days of data;
the features V1 to V28 are anonymous. This is a student demo, not a production system.
"""

with gr.Blocks(title="FraudLens") as demo:
    gr.Markdown(OVERVIEW)
    with gr.Tabs():
        with gr.Tab("Model comparison (day 2)"):
            gr.Markdown("Final test on day 2, all models, from `reports/day2_final.csv`.")
            gr.Dataframe(show_csv("day2_final.csv"), interactive=False)
        with gr.Tab("Fraud analysis"):
            gr.Markdown(f"Chosen model at threshold {THRESHOLD}, day 2: **TN 139,669 · FP 141 · FN 46 · TP 165**.")
            with gr.Row():
                gr.Image(img("cost_vs_threshold.png"), label="Cost vs threshold (validation)")
                gr.Image(img("curves_day1B.png"), label="Curves (validation block)")
            gr.Dataframe(show_csv("sensitivity_c.csv"), label="Sensitivity to the false-alert cost (validation data, not day-2 values)", interactive=False)
        with gr.Tab("Unsupervised"):
            gr.Markdown("Labels used **only for evaluation**. Clusters are never called 'fraud' by themselves.")
            gr.Dataframe(show_csv("unsupervised_results.csv"), label="Anomaly detectors (day 2)", interactive=False)
            gr.Image(img("unsupervised_pr_curves.png"), label="Precision-recall curves")
            gr.Dataframe(show_csv("kmeans_profile_day2.csv"), label="K-means profile, day 2", interactive=False)
            gr.Dataframe(show_csv("dbscan_results.csv"), label="DBSCAN (20,000-row subsample)", interactive=False)
        with gr.Tab("Explainability"):
            gr.Markdown("SHAP on the inner XGBoost: explains the **raw score (log-odds)**, not the calibrated probability. "
                        "V1 to V28 are anonymous, we only say which matter.")
            with gr.Row():
                gr.Image(img("shap_global_bar.png"), label="Global importance")
                gr.Image(img("shap_beeswarm.png"), label="Beeswarm")
        with gr.Tab("Live detection"):
            gr.Markdown("Paste one transaction as JSON (`Time`, `V1`..`V28`, `Amount`), or pick a sample.")
            with gr.Row():
                with gr.Column():
                    dd = gr.Dropdown(SAMPLE_CHOICES, label="Sample transaction (real day-2 rows)")
                    box = gr.Textbox(lines=14, label="Transaction JSON")
                    btn = gr.Button("Analyse", variant="primary")
                with gr.Column():
                    out_md = gr.Markdown()
                    out_tab = gr.Dataframe(label="Top reasons (SHAP)", interactive=False)
                    out_plot = gr.Plot()
            dd.change(sample_to_json, dd, box)
            btn.click(detect, box, [out_md, out_tab, out_plot])
            gr.Markdown("**Batch:** upload a CSV with the 30 input columns (max 5,000 rows).")
            up = gr.File(file_types=[".csv"], label="CSV")
            up_msg = gr.Markdown()
            up_tab = gr.Dataframe(interactive=False)
            up.change(detect_csv, up, [up_tab, up_msg])

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(__import__("os").environ.get("PORT", 7860)))
