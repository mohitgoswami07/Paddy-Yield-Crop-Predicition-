# Paddy Crop Yield Prediction
Comparative Statistical Machine Learning Framework for Paddy Crop Yield Prediction — CSET211, Batch 61.

Educational regression prototype estimating total paddy harvest in kilograms (not kg/hectare).

## Run locally
Python 3.11–3.13 recommended. Open the folder containing app.py and run:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Skip environment creation if already activated. Open http://localhost:8501. A trained model is included. To regenerate the model and all result files, run `python train_model.py`. Load only trusted Joblib files. If a model version mismatch occurs, retrain in the active environment.

## Dataset
Subramaniyan, M. (2023). Paddy Dataset [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C55W3J. Dataset license: CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). The supplied original CSV is included unchanged; column whitespace is stripped and exact duplicate rows removed during training.

## Method and results
2,789 records, 45 columns, 451 exact duplicates, zero missing cells, 2,338 cleaned records. Target: `Paddy yield(in Kg)`. Numeric median imputation/scaling and categorical mode imputation/one-hot encoding are fitted inside pipelines. Six regressors are compared on a fixed 80/20 split (seed 42). Gradient Boosting has the lowest comparison MAE (663.20 kg); RMSE 939.63 kg; R² 0.9897. Decision Tree has a lower RMSE, so the choice depends on metric. See model_comparison.csv for freshly generated results. The KNN MAE differs slightly from the earlier report (708.00 vs 706.53 kg); library versions can affect results, but the precise cause is unverified.

## Files
- app.py: Streamlit interface
- train_model.py: reproducible training, evaluation and plots
- paddydataset.csv: original data
- best_paddy_yield_model.joblib: saved fitted pipeline
- model_comparison.csv, results_summary.json, test_predictions.csv: evaluation
- feature_importance.csv and PNG charts: interpretation
- smoke_test.py: reload and predict with a sample input

## Limitations
The comparison partition is also used for model selection; an independent test set is needed for unbiased evaluation. Some predictors (including Trash(in bundles) and weather through day 120) may not be known before harvest. Audit feature availability and compare against an area-only baseline before prospective deployment. R² is not classification accuracy. This is an educational prototype, not a guaranteed agricultural forecast. The model was trained and reloaded successfully; the Streamlit browser interface was not tested in this environment.
