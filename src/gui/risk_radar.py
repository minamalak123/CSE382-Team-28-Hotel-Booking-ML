"""3F · Risk radar: classification (IsCanceled). Baseline vs tuned, CV, confusion
matrices, ROC / PR curves, the frozen selection and the one-time test results."""
from __future__ import annotations

import streamlit as st

from src.gui import data
from src.gui.style import before_after_chart, card, figure, floor_header, note, show_chart, table

METRICS = {"F1": "f1", "Accuracy": "accuracy", "Precision": "precision", "Recall": "recall",
           "ROC-AUC": "roc_auc", "PR-AUC": "pr_auc"}


def render() -> None:
    floor_header("3F", "Risk radar", "Classification (IsCanceled)", "Which bookings will be cancelled?",
                 ["5 models", "Baseline vs tuned", "Accuracy · Precision · Recall · F1", "Confusion matrix",
                  "ROC-AUC · PR-AUC", "Cross-validation", "Final test set"])
    comp = data.csv("classification/compare/model_comparison.csv")
    sel = data.jsn("classification/final/selection_frozen.json")
    test = data.csv("classification/final/test_results.csv")
    if comp is None:
        st.info("Run `python -m src.classification.compare` to create the comparison table.")
        return
    chosen = sel["model"] if sel else None

    c = st.columns(4)
    if sel:
        with c[0]:
            card("Deployed model", data.nice(chosen), f"tuned · threshold {sel.get('threshold', 0.5)}")
        with c[1]:
            card("Validation F1", f"{sel.get('val_f1', 0):.3f}", "used to choose the model")
    if test is not None and chosen:
        r = test.set_index("model").loc[chosen]
        with c[2]:
            card("Test F1 (opened once)", f"{r['test_f1']:.3f}",
                 f"precision {r['test_precision']:.3f} · recall {r['test_recall']:.3f}", tone="mid")
        with c[3]:
            card("Test ROC-AUC", f"{r['test_roc_auc']:.3f}", f"PR-AUC {r['test_pr_auc']:.3f} · "
                 f"accuracy {r['test_accuracy']:.3f}", tone="mid")

    st.markdown("")
    metric = st.segmented_control("Score by", list(METRICS), default="F1", key="clf_metric") or "F1"
    m = METRICS[metric]
    piv = comp.pivot_table(index="model", columns="config", values=f"cv_{m}_mean").reset_index()
    piv["model"] = piv["model"].map(data.nice)
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.markdown(f"##### Before vs after tuning · mean 5-fold CV {metric}")
        show_chart(before_after_chart(piv, "model", "baseline", "tuned", f"CV {metric}",
                                      highlight=data.nice(chosen) if chosen else None))
        st.caption("The diamond marks the deployed model. XGBoost is the team's extra (bonus) model.")
    with right:
        st.markdown("##### Selection")
        if sel:
            rule = sel.get("rule") or sel.get("criterion") or "Highest validation F1 among the tuned models."
            note(str(rule))
        st.markdown("##### Confusion matrix")
        names = list(dict.fromkeys(comp["model"]))
        pick = st.selectbox("Model", names, index=names.index(chosen) if chosen in names else 0,
                            format_func=data.nice, key="clf_cm_model")
        where = st.segmented_control("Data", ["validation (tuned)", "test (final)"],
                                     default="validation (tuned)", key="clf_cm_where") or "validation (tuned)"
        if where.startswith("validation"):
            figure(f"outputs/classification/tuning/{pick}_cm_val.png")
        else:
            figure(f"outputs/classification/final/{pick}_cm_test.png")

    st.markdown("##### Curves on the test set")
    a, b = st.columns(2)
    with a:
        figure("outputs/classification/final/roc_curves_test.png", "ROC curves")
    with b:
        figure("outputs/classification/final/pr_curves_test.png", "Precision-recall curves")

    st.markdown("##### Cross-validation and validation, every model")
    cols = ["model", "config", "cv_f1_mean", "cv_f1_sd", "cv_accuracy_mean", "cv_precision_mean",
            "cv_recall_mean", "cv_roc_auc_mean", "cv_pr_auc_mean", "val_f1", "val_roc_auc", "fit_seconds"]
    view = comp[[c for c in cols if c in comp.columns]].copy()
    view["model"] = view["model"].map(data.nice)
    table(view)

    st.markdown("##### Final test set · scored once")
    if test is not None:
        t = test.copy()
        t["model"] = t["model"].map(data.nice)
        table(t, highlight="selected")
    else:
        note("Not run yet: <code>python -m src.classification.final</code> (after selection).", "seal")

    with st.expander("Why does the model decide this? (interpretation)"):
        a, b = st.columns(2)
        with a:
            figure("outputs/classification/interpretation/permutation_importance.png", "Permutation importance")
        with b:
            figure("outputs/classification/interpretation/logreg_coefficients.png", "Logistic regression coefficients")
        figure("outputs/classification/interpretation/error_by_group.png", "Errors by group")
    with st.expander("Ablation: strict features (no Country / special requests)"):
        d = data.csv("classification/ablations/ablation_results.csv")
        if d is not None:
            table(d)
        figure("outputs/classification/ablations/ablation_f1_delta.png")
