from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st
BASE=Path(__file__).resolve().parent
st.set_page_config(page_title='Paddy Yield Predictor',layout='wide')
st.title('Paddy Crop Yield Prediction')
st.info('Educational estimate of total harvest in kg; not a guaranteed outcome.')
@st.cache_resource
def load_model(): return joblib.load(BASE/'best_paddy_yield_model.joblib')
@st.cache_data
def load_data():
    d=pd.read_csv(BASE/'paddydataset.csv'); d.columns=d.columns.str.strip(); return d.drop(columns='Paddy yield(in Kg)')
if not all((BASE/f).exists() for f in ['paddydataset.csv','best_paddy_yield_model.joblib']):
    st.error('Add paddydataset.csv and run python train_model.py first.'); st.stop()
model=load_model(); data=load_data(); numeric=data.select_dtypes(include=np.number).columns.tolist(); categorical=data.select_dtypes(exclude=np.number).columns.tolist()
with st.form('inputs'):
    vals={}; st.caption('Defaults are dataset medians/modes, not actual farm measurements.')
    cols=st.columns(3)
    for i,c in enumerate(categorical):
        opts=sorted(data[c].dropna().astype(str).unique().tolist()); mode=data[c].mode(); default=str(mode.iloc[0]) if len(mode) else ''
        with cols[i%3]: vals[c]=st.selectbox(c,opts,index=opts.index(default) if default in opts else 0) if opts else st.text_input(c)
    for i,c in enumerate(numeric):
        with cols[i%3]: vals[c]=st.number_input(c,value=float(data[c].median()) if pd.notna(data[c].median()) else 0.0)
    go=st.form_submit_button('Predict paddy yield')
if go:
    row=pd.DataFrame([{c:vals[c] for c in data.columns}]); st.success(f'Estimated total yield: {float(model.predict(row)[0]):,.0f} kg')
