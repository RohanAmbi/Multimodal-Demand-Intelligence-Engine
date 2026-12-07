# Multi-modal Demand Intelligence Engine

**Product images + text + catalog data → recovered metadata → demand, price elasticity and explanations.**

An end-to-end ML system on the [Kaggle Fashion Product Images](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small)
catalog (44,441 products). It does two jobs that retail catalogs and demand teams both have:

1. **Metadata recovery.** Catalog fields are often missing. Each product is turned into one multimodal vector:
   ResNet50 image features (2,048-d) joined with Sentence-Transformer text features (384-d), and XGBoost recovers
   `articleType`, `baseColour` and `usage` from it.
2. **Demand intelligence.** A synthetic retail panel (3,000 products × 104 weeks) with a *hidden* true price elasticity
   per product trains an XGBoost demand model. The model's counterfactual elasticities are then checked against the hidden truth,
   and SHAP explains what drives demand.

```
 Product image ──► ResNet50 (2048-d) ─┐
                                      ├─► fused 2432-d ─► XGBoost ─► articleType / colour / usage
 Product name ───► MiniLM   (384-d) ──┘

 Catalog ──► retail simulator (3,000 products × 104 weeks, hidden elasticity)
         ──► XGBoost demand model (time-based CV, locked test weeks 86-104)
         ──► counterfactual price elasticity vs hidden truth ──► SHAP
         ──► FastAPI + Docker  ·  Streamlit dashboard  ·  MLflow tracking
```

## Results

| Stage | Metric (held-out data) | Result |
|---|---|---|
| articleType recovery (23 types) | locked test accuracy / macro F1 | **0.974** / 0.967 |
| articleType, 100 products with the field hidden | correct | 98 / 100 |
| baseColour recovery (26 classes, fused) | locked test accuracy / macro F1 (majority baseline 0.232) | **0.890** / 0.818 |
| usage recovery (5 classes, fused) | locked test accuracy / macro F1 (majority baseline 0.785) | **0.950** / 0.757 |
| Demand model (XGBoost) | locked test weeks 86-104: R² / MAE | **0.780** / 12.9 units/week |
| Price elasticity recovery | correlation with hidden truth (23 types) / MAE | **0.925** / 0.20 |

**Colour and usage recovery, by modality** (locked test, 15% of 34,600 products; rare classes merged into "Other"):

| Attribute | Classes | Majority baseline | Image only | Text only | Fused |
|---|---|---|---|---|---|
| baseColour | 26 | 0.232 | 0.586 (F1 0.32) | 0.889 (F1 **0.84**) | **0.890** (F1 0.82) |
| usage | 5 | 0.785 | 0.908 (F1 0.66) | 0.943 (F1 0.72) | **0.950** (F1 **0.76**) |

Accuracy, with macro F1 in brackets. On the 100 products whose metadata was hidden, the fused models got colour right 90 times and usage 96 times.

What the comparison shows:
- **Colour comes mostly from the text.** Product names usually contain the colour ("Men Blue Shirt"). ImageNet-trained
  ResNet50 features are built to recognise objects, not colours, so image-only colour is weak, and fusion does not beat text.
- **Usage benefits from fusion.** Fused features give the best accuracy and macro F1 (+0.04 macro F1 over text alone),
  so here the image adds information the product name does not.
- Fused colour stopped at the 400-tree cap (`best_iteration` 399), so a larger budget may add a little.

**What drives demand (SHAP, 25,000 locked-test rows):** Christmas 33.8%, article type 27.3%, catalog season 11.0%,
relative price 8.4%. Selling below list price adds about 9 units/week on average, and above list price costs about 12. The Christmas
counterfactual (same product, week and price, flag switched on) adds +37 units/week on average, from +19 for sports shoes
to +77 for sunglasses.

![Dashboard: demand what-if with price curve and Christmas lift](docs/img/dashboard_what_if.jpg)

*Streamlit dashboard, what-if tab: live XGBoost predictions as the price changes, for normal and Christmas weeks.*

## Method notes

- **No leakage in the demand model.** It is trained on `potential_demand` (unconstrained by stock) with 8 business features.
  Product IDs, the hidden elasticity, price-effect multipliers and `units_sold` are never inputs. Splits are by
  week, for all products together: expanding-window CV on weeks 1-85 (3 folds), then the winner is scored **once** on
  weeks 86-104.
- **Elasticity is recovered, not given.** Each locked-test row is re-scored at 0.97 / 1.00 / 1.03 × price (midpoint
  formula), aggregated per article type, and only then compared with the simulator's hidden true elasticity.
- **Christmas effect by counterfactual, not by grouping SHAP values.** Grouped SHAP means were misleading, so the lift is
  measured as prediction(flag = 1) − prediction(flag = 0), with everything else fixed.
- **Recovery baselines.** Colour and usage results are reported next to a majority-class baseline, because usage is
  ~78% "Casual" and accuracy alone would flatter the model.
- **Which modality helps.** Colour and usage are trained three times, on image-only, text-only and fused features, to
  measure what each modality contributes rather than assume fusion helps.

## Repository layout

| Path | What |
|---|---|
| `main.py` | Pipeline runner: `python main.py --list`, `--from demand`, `--stages shap` |
| `config.py` | All paths and settings (dataclasses) |
| `src/data/` | Kaggle download, image + metadata validation |
| `src/metadata_recovery/` | Text and image encoders, fusion, articleType recovery, colour/usage recovery |
| `src/simulation/` | Synthetic retail panel with hidden ground-truth elasticity |
| `src/demand/` | XGBoost demand model with time-based CV |
| `src/elasticity/` | Counterfactual price elasticity |
| `src/explainability/` | SHAP analysis |
| `src/api/` | FastAPI inference service (`/predict`, `/predict/batch`, `/predict/christmas-lift`, `/predict/price-scenarios`) |
| `src/dashboard/` | Streamlit dashboard |
| `src/utils/` | Logging, MLflow tracking wrapper |
| `data/processed/` | Trained models and result tables (small files only) |
| `tests/` | pytest suite |

Not committed: the Kaggle images (`data/raw/`), the embedding files (>100 MB each) and the synthetic panel CSV. All three are
re-created by the pipeline.

## Quick start

Python 3.13.

```bash
pip install -r requirements.txt
python -m pytest -q                      # 17 tests, use the committed model files
streamlit run src/dashboard/app.py       # dashboard at http://localhost:8501
```

The dashboard and the API only need the committed files in `data/processed/`; no download or training is required.

### Inference API

```bash
docker compose up --build                # or: python -m uvicorn src.api.app:app --port 8000
curl -X POST http://127.0.0.1:8000/predict/price-scenarios -H "Content-Type: application/json" \
  -d '{"articleType":"Tshirts","gender":"Men","catalog_season":"Summer","current_season":"Fall",
       "base_price":30,"christmas_flag":0,"simulation_week":90,"relative_price":1.0}'
```

Interactive docs: http://127.0.0.1:8000/docs

### Re-running the pipeline

```bash
python main.py --list                    # stages in order
python main.py --from simulate           # demand side only: minutes on a laptop CPU
python main.py                           # everything; needs Kaggle credentials in ~/.kaggle/.env
                                         # (KAGGLE_USERNAME, KAGGLE_KEY); image encoding takes hours on CPU
mlflow ui --backend-store-uri sqlite:///mlflow.db    # compare tracked runs
```

The demand model and the colour/usage recovery log their runs to MLflow: every hyperparameter candidate, the final model,
its metrics and its files.

## Limitations

- Demand data is **synthetic**. The simulator is built to have realistic structure (seasonality, Christmas, promotions,
  prices either side of list, stock-outs, per-product elasticity), and its hidden truth is what makes the elasticity
  recovery checkable. The demand numbers are not claims about a real retailer.
- Embeddings come from pretrained models used as fixed feature extractors; nothing is fine-tuned.
- The API serves the demand model only; recovery models are batch jobs.

## Licence

Code: [MIT](LICENSE). The Kaggle Fashion Product Images dataset is not included and keeps its own licence.
