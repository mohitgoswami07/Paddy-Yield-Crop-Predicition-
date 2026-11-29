from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.inspection import permutation_importance
BASE=Path(__file__).resolve().parent
TARGET='Paddy yield(in Kg)'
def main():
    df=pd.read_csv(BASE/'paddydataset.csv'); df.columns=df.columns.str.strip()
    raw=df.shape; duplicates=int(df.duplicated().sum()); missing=int(df.isna().sum().sum())
    df=df.drop_duplicates().reset_index(drop=True)
    X=df.drop(columns=TARGET); y=df[TARGET]
    num=X.select_dtypes(include=np.number).columns.tolist(); cat=X.select_dtypes(exclude=np.number).columns.tolist()
    prep=ColumnTransformer([('numeric',Pipeline([('imputer',SimpleImputer(strategy='median')),('scaler',StandardScaler())]),num),('categorical',Pipeline([('imputer',SimpleImputer(strategy='most_frequent')),('encoder',OneHotEncoder(handle_unknown='ignore'))]),cat)])
    models={'Ridge Regression':Ridge(alpha=1),'Decision Tree':DecisionTreeRegressor(max_depth=8,min_samples_leaf=3,random_state=42),'Random Forest':RandomForestRegressor(n_estimators=120,min_samples_leaf=2,n_jobs=1,random_state=42),'Extra Trees':ExtraTreesRegressor(n_estimators=120,min_samples_leaf=2,n_jobs=1,random_state=42),'Gradient Boosting':GradientBoostingRegressor(n_estimators=100,learning_rate=.05,max_depth=2,loss='huber',random_state=42),'KNN Regressor':KNeighborsRegressor(n_neighbors=7,weights='distance')}
    a,b,c,d=train_test_split(X,y,test_size=.2,random_state=42)
    rows=[]; fitted={}
    for name,est in models.items():
        p=Pipeline([('preprocessor',clone(prep)),('model',est)]).fit(a,c); yh=p.predict(b)
        mse=mean_squared_error(d,yh); rows.append({'Model':name,'Test MAE (kg)':mean_absolute_error(d,yh),'Test MSE (kg^2)':mse,'Test RMSE (kg)':mse**.5,'Test R2':r2_score(d,yh)}); fitted[name]=p
    results=pd.DataFrame(rows).sort_values('Test MAE (kg)'); name=results.iloc[0]['Model']; model=fitted[name]; pred=model.predict(b)
    joblib.dump(model,BASE/'best_paddy_yield_model.joblib'); results.to_csv(BASE/'model_comparison.csv',index=False)
    pd.DataFrame({'Actual yield (kg)':d.values,'Predicted yield (kg)':pred,'Absolute error (kg)':abs(d.values-pred)}).to_csv(BASE/'test_predictions.csv',index=False)
    imp=permutation_importance(model,b,d,n_repeats=4,random_state=42,n_jobs=1,scoring='neg_mean_absolute_error')
    importance=pd.DataFrame({'Feature':X.columns,'MAE increase (kg)':imp.importances_mean}).sort_values('MAE increase (kg)',ascending=False); importance.to_csv(BASE/'feature_importance.csv',index=False)
    plt.scatter(d,pred,alpha=.6); lo=min(d.min(),pred.min()); hi=max(d.max(),pred.max()); plt.plot([lo,hi],[lo,hi],'--'); plt.xlabel('Actual yield (kg)'); plt.ylabel('Predicted yield (kg)'); plt.tight_layout(); plt.savefig(BASE/'actual_vs_predicted.png',dpi=150); plt.close()
    top=importance.head(12).sort_values('MAE increase (kg)'); plt.barh(top.Feature,top['MAE increase (kg)']); plt.xlabel('MAE increase (kg)'); plt.tight_layout(); plt.savefig(BASE/'feature_importance.png',dpi=150); plt.close()
    summary={'original_rows':raw[0],'columns':raw[1],'duplicates_removed':duplicates,'missing_cells':missing,'rows_after_cleaning':len(df),'target':TARGET,'train_rows':len(a),'comparison_rows':len(b),'selected_model':name,'comparison_metrics':results.iloc[0].to_dict(),'limitation':'Comparison partition was used for model selection; independent validation required.'}
    (BASE/'results_summary.json').write_text(json.dumps(summary,indent=2)); print(results.to_string(index=False)); print('Saved:',name)
if __name__=='__main__': main()
