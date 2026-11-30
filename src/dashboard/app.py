"""
===============================================================================
Project : Multimodal Retail Demand Intelligence Platform
File    : src/dashboard/app.py

Purpose
-------
Streamlit dashboard over the saved models and result tables. Nothing is
retrained here; it reads the artifacts under data/processed/.

    streamlit run src/dashboard/app.py

Tabs
----
1. Overview             headline metrics of every pipeline stage
2. Demand what-if       live XGBoost predictions: price curve, Christmas lift
3. Price elasticity     recovered vs hidden true elasticity per articleType
4. Explainability       SHAP business importance, price SHAP, Christmas lift
5. Metadata recovery    articleType / colour / usage recovery, by modality
===============================================================================
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:  # `streamlit run` puts only this folder on the path
    sys.path.insert(0, str(PROJECT_ROOT))

import altair as alt  # noqa: E402
import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from config import config  # noqa: E402
from src.api.predictor import DemandPredictor  # noqa: E402

DEMAND_DIR = config.paths.processed_data / "demand_model"
RECOVERY_DIR = config.paths.processed_data / "recovery"
ATTR_DIR = RECOVERY_DIR / "attributes"
IMAGE_DIR = config.paths.raw_data / config.dataset.image_folder

st.set_page_config(page_title=config.dashboard.title, page_icon="🛍️", layout="wide")


# ---------------------------------------------------------------------- loaders
@st.cache_resource
def load_predictor() -> DemandPredictor:
    predictor = DemandPredictor()
    predictor.load()
    return predictor


@st.cache_data(ttl=config.dashboard.refresh_interval)  # picks up re-run results within a minute
def read_csv(path: Path) -> pd.DataFrame | None:
    return pd.read_csv(path) if path.exists() else None


@st.cache_data(ttl=config.dashboard.refresh_interval)  # picks up re-run results within a minute
def read_json(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


@st.cache_data(ttl=config.dashboard.refresh_interval)  # picks up re-run results within a minute
def read_pickle(path: Path):
    return joblib.load(path) if path.exists() else None


def categories(predictor: DemandPredictor) -> dict[str, list[str]]:
    """Valid values for each categorical feature, read from the fitted one-hot encoder."""
    for name, transformer, columns in predictor.preprocessor.transformers_:
        if name == "categorical":
            return {col: list(values) for col, values in zip(columns, transformer.categories_)}
    raise RuntimeError("categorical transformer not found in demand_preprocessor.pkl")


def missing(what: str, command: str) -> None:
    st.info(f"{what} not found. Generate it with `{command}`.")


# ---------------------------------------------------------------------- header
st.title(config.dashboard.title)
st.caption(
    "Multimodal product representations (ResNet50 image + MiniLM text embeddings) feed metadata recovery; "
    "a synthetic 3,000-product x 104-week retail panel feeds an XGBoost demand model, counterfactual price "
    "elasticity and SHAP explanations."
)

tabs = st.tabs(["Overview", "Demand what-if", "Price elasticity", "Explainability", "Metadata recovery"])

# ---------------------------------------------------------------------- 1 overview
with tabs[0]:
    split = read_json(DEMAND_DIR / "xgboost_split_metrics.json")
    test_metrics = read_pickle(RECOVERY_DIR / "test_metrics.pkl")
    elasticity = read_csv(DEMAND_DIR / "elasticity" / "article_type_elasticity.csv")
    attrs = read_csv(ATTR_DIR / "attribute_recovery_metrics.csv")

    c1, c2, c3, c4 = st.columns(4)
    if test_metrics:
        c1.metric("articleType recovery (locked test)", f"{test_metrics['accuracy']:.1%}",
                  f"macro F1 {test_metrics['macro_f1']:.3f}", delta_color="off", delta_arrow="off")
    if split:
        c2.metric("Demand model R² (weeks 86-104)", f"{split['test']['r2']:.3f}",
                  f"MAE {split['test']['mae']:.1f} units/week", delta_color="off", delta_arrow="off")
    if elasticity is not None:
        corr = np.corrcoef(elasticity["median_elasticity"], elasticity["true_median_elasticity"])[0, 1]
        c3.metric("Elasticity recovery vs truth", f"r = {corr:.3f}",
                  f"MAE {elasticity['mae_absolute_error'].iloc[0]:.3f}", delta_color="off", delta_arrow="off")
    if attrs is not None:
        fused = attrs[attrs.modality == "fused"].set_index("attribute")
        if "baseColour" in fused.index:
            c4.metric("Colour recovery (fused)", f"{fused.loc['baseColour', 'accuracy']:.1%}",
                      f"baseline {fused.loc['baseColour', 'majority_baseline_accuracy']:.1%}", delta_color="off", delta_arrow="off")

    st.subheader("Pipeline")
    st.code(
        "Kaggle Fashion Product Images (44k products: image + name + attributes)\n"
        "  -> validation -> ResNet50 (2048-d) + MiniLM (384-d) -> fused 2432-d vector\n"
        "  -> metadata recovery: articleType, baseColour, usage (XGBoost)\n"
        "  -> synthetic retail panel: 3,000 products x 104 weeks (hidden true elasticity)\n"
        "  -> XGBoost demand model (time-based CV, locked test weeks 86-104)\n"
        "  -> counterfactual price elasticity  -> SHAP explanations\n"
        "  -> FastAPI + Docker inference, MLflow tracking, this dashboard",
        language=None,
    )
    if split:
        st.subheader("Demand model: train / CV / locked test")
        st.dataframe(pd.DataFrame(split).T.rename(columns=str.upper).style.format("{:.3f}"), width="stretch")

# ---------------------------------------------------------------------- 2 what-if
with tabs[1]:
    try:
        predictor = load_predictor()
    except FileNotFoundError:
        missing("Demand model", "python -m src.demand.demand_model")
        predictor = None

    if predictor is not None:
        cats = categories(predictor)
        left, right = st.columns([1, 2])
        with left:
            article = st.selectbox("Article type", cats["articleType"], index=cats["articleType"].index("Tshirts"))
            gender = st.selectbox("Gender", cats["gender"], index=cats["gender"].index("Men"))
            catalog_season = st.selectbox("Catalog season", cats["catalog_season"], index=cats["catalog_season"].index("Summer"))
            current_season = st.selectbox("Current season", cats["current_season"], index=cats["current_season"].index("Fall"))
            base_price = st.slider("Base (list) price, $", 5.0, 200.0, 40.0, 1.0)
            week = st.slider("Simulation week", 1, 104, 88)
            christmas = st.toggle("Christmas week", value=False)
            relative_price = st.slider("Selling price / base price", 0.70, 1.20, 1.00, 0.01)

        def frame(rel: np.ndarray, xmas: int) -> pd.DataFrame:
            n = len(rel)
            return pd.DataFrame({
                "articleType": [article] * n, "gender": [gender] * n, "catalog_season": [catalog_season] * n,
                "current_season": [current_season] * n, "base_price": [base_price] * n,
                "relative_price": rel, "christmas_flag": [xmas] * n, "simulation_week": [week] * n,
            })

        point = predictor.predict_frame(frame(np.array([relative_price]), int(christmas)))[0]
        off, on = predictor.predict_frame(pd.concat([frame(np.array([relative_price]), 0),
                                                     frame(np.array([relative_price]), 1)]))
        grid = np.round(np.arange(0.70, 1.2001, 0.01), 2)
        curve = pd.DataFrame({
            "relative_price": np.concatenate([grid, grid]),
            "predicted_demand": np.concatenate([predictor.predict_frame(frame(grid, 0)),
                                                predictor.predict_frame(frame(grid, 1))]),
            "week type": ["normal"] * len(grid) + ["Christmas"] * len(grid),
        })
        q97, q100, q103 = predictor.predict_frame(frame(np.array([0.97, 1.00, 1.03]), int(christmas)))
        elasticity_here = ((q103 - q97) / ((q103 + q97) / 2)) / (0.06 / 1.0) if (q103 + q97) else float("nan")

        with right:
            m1, m2, m3 = st.columns(3)
            m1.metric("Predicted demand", f"{point:.1f} units/week")
            m2.metric("Christmas lift", f"{on - off:+.1f} units", f"{(on - off) / off:+.0%}" if off else None)
            m3.metric("Local price elasticity (±3%)", f"{elasticity_here:.2f}")
            chart = (
                alt.Chart(curve).mark_line()
                .encode(x=alt.X("relative_price", title="Selling price / base price"),
                        y=alt.Y("predicted_demand", title="Predicted demand (units/week)"),
                        color=alt.Color("week type", title=None))
            )
            marker = alt.Chart(pd.DataFrame({"relative_price": [relative_price], "predicted_demand": [point]})) \
                .mark_point(size=120, filled=True, color="black").encode(x="relative_price", y="predicted_demand")
            st.altair_chart(chart + marker, width="stretch")
            st.caption("Every other feature is held fixed; only the selling price (and the Christmas flag) change. "
                       "This is the same counterfactual used for the elasticity results.")

# ---------------------------------------------------------------------- 3 elasticity
with tabs[2]:
    el = read_csv(DEMAND_DIR / "elasticity" / "article_type_elasticity.csv")
    if el is None:
        missing("Elasticity results", "python -m src.elasticity.elasticity_recovery")
    else:
        st.markdown(
            "The simulator gives every product a **hidden true elasticity**. The demand model never sees it. "
            "Elasticity is recovered by re-scoring the locked-test weeks at 0.97 / 1.00 / 1.03 x price "
            "(midpoint formula) and only then compared with the truth."
        )
        lo = float(min(el.median_elasticity.min(), el.true_median_elasticity.min())) - 0.2
        hi = float(max(el.median_elasticity.max(), el.true_median_elasticity.max())) + 0.2
        scatter = alt.Chart(el).mark_circle(size=90).encode(
            x=alt.X("true_median_elasticity", title="True median elasticity", scale=alt.Scale(domain=[lo, hi])),
            y=alt.Y("median_elasticity", title="Recovered median elasticity", scale=alt.Scale(domain=[lo, hi])),
            tooltip=["articleType", alt.Tooltip("true_median_elasticity", format=".2f"),
                     alt.Tooltip("median_elasticity", format=".2f"), "products"],
        )
        diagonal = alt.Chart(pd.DataFrame({"x": [lo, hi], "y": [lo, hi]})).mark_line(strokeDash=[4, 4], color="gray") \
            .encode(x="x", y="y")
        st.altair_chart(scatter + diagonal, width="stretch")
        st.dataframe(el[["articleType", "products", "median_elasticity", "true_median_elasticity", "absolute_error"]]
                     .sort_values("absolute_error").style.format(precision=3), width="stretch", hide_index=True)

# ---------------------------------------------------------------------- 4 explainability
with tabs[3]:
    imp = read_csv(DEMAND_DIR / "shap" / "business_feature_importance.csv")
    lift = read_csv(DEMAND_DIR / "shap" / "christmas_counterfactual_lift.csv")
    price = read_csv(DEMAND_DIR / "shap" / "relative_price_shap_summary.csv")
    if imp is None:
        missing("SHAP results", "python -m src.explainability.shap_analysis")
    else:
        st.markdown("SHAP on 25,000 stratified locked-test rows; one-hot columns are summed back to business features.")
        a, b = st.columns(2)
        with a:
            st.subheader("What drives predicted demand")
            st.altair_chart(alt.Chart(imp).mark_bar().encode(
                x=alt.X("importance_pct", title="% of mean |SHAP|"),
                y=alt.Y("business_feature", sort="-x", title=None),
                tooltip=["business_feature", alt.Tooltip("importance_pct", format=".1f")]),
                width="stretch")
        with b:
            if price is not None:
                st.subheader("Price: below vs above list price")
                st.altair_chart(alt.Chart(price).mark_bar().encode(
                    x=alt.X("mean_shap", title="Mean SHAP of relative_price (units/week)"),
                    y=alt.Y("price_group", title=None),
                    color=alt.condition("datum.mean_shap > 0", alt.value("#2a9d8f"), alt.value("#e76f51"))),
                    width="stretch")
        if lift is not None:
            st.subheader("Christmas lift by article type (counterfactual: flag 1 minus flag 0)")
            by_type = lift[lift.articleType != "OVERALL"]
            st.altair_chart(alt.Chart(by_type).mark_bar().encode(
                x=alt.X("mean_lift", title="Mean extra units/week"),
                y=alt.Y("articleType", sort="-x", title=None),
                tooltip=["articleType", alt.Tooltip("mean_lift", format=".1f"), "observations"]),
                width="stretch")

# ---------------------------------------------------------------------- 5 recovery
with tabs[4]:
    tm = read_pickle(RECOVERY_DIR / "test_metrics.pkl")
    attrs = read_csv(ATTR_DIR / "attribute_recovery_metrics.csv")
    st.markdown(
        "Each product is one 2,432-dim vector: ResNet50 image features (2,048) joined with MiniLM text features (384). "
        "XGBoost recovers catalog fields that are missing. Accuracy is shown next to a majority-class baseline."
    )
    if tm:
        st.write(f"**articleType** (23 types, locked test): accuracy {tm['accuracy']:.3f}, macro F1 {tm['macro_f1']:.3f}")
    if attrs is None:
        missing("Colour / usage recovery results", "python -m src.metadata_recovery.attribute_recovery")
    else:
        long = attrs.melt(id_vars=["attribute", "modality"], value_vars=["accuracy", "macro_f1"],
                          var_name="metric", value_name="score")
        st.altair_chart(alt.Chart(long).mark_bar().encode(
            x=alt.X("modality", sort=["image", "text", "fused"], title=None),
            y=alt.Y("score", scale=alt.Scale(domain=[0, 1])),
            color="modality", column=alt.Column("attribute", title=None), row=alt.Row("metric", title=None),
            tooltip=["attribute", "modality", "metric", alt.Tooltip("score", format=".3f")]))
        st.dataframe(attrs.style.format(precision=3), width="stretch", hide_index=True)

    masked = read_csv(ATTR_DIR / "masked_recovered_attributes.csv")
    article = read_csv(RECOVERY_DIR / "masked_recovered_article_types.csv")
    if masked is not None and article is not None:
        st.subheader("100 products with hidden metadata")
        demo = article.merge(masked, on="id")
        shown = demo.head(12)
        cols = st.columns(6)
        for i, row in enumerate(shown.itertuples()):
            with cols[i % 6]:
                image = IMAGE_DIR / f"{row.id}.jpg"
                if image.exists():
                    st.image(str(image), width="stretch")
                st.caption(f"**{row.predicted_articleType}** · {row.predicted_baseColour} · {row.predicted_usage}\n\n"
                           f"truth: {row.true_articleType} · {row.true_baseColour} · {row.true_usage}")
        st.dataframe(demo, width="stretch", hide_index=True)
