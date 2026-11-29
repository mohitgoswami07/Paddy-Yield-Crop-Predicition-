from pathlib import Path
import joblib
import numpy as np
import pandas as pd

base = Path(__file__).resolve().parent
data = pd.read_csv(base / 'paddydataset.csv')
data.columns = data.columns.str.strip()
X = data.drop(columns='Paddy yield(in Kg)')
model = joblib.load(base / 'best_paddy_yield_model.joblib')
values = {c: float(X[c].median()) if pd.api.types.is_numeric_dtype(X[c]) else X[c].mode().iloc[0] for c in X.columns}
for row in [X.iloc[[0]], pd.DataFrame([values], columns=X.columns)]:
    prediction = model.predict(row)
    assert np.isfinite(prediction).all()
    print('Prediction (kg):', prediction[0])
print('Smoke test passed.')
