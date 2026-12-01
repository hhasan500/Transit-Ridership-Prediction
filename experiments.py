import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import LinearRegression
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.inspection import permutation_importance
from pathlib import Path
out=Path('results'); out.mkdir(exist_ok=True)
rng=np.random.default_rng(42); t=np.arange(730); day=t%7; weekend=(day>=5).astype(int)
temp=55+15*np.sin(2*np.pi*(t-100)/365)+rng.normal(0,5,730)
rain=rng.gamma(1.2,.25,730); holiday=(rng.random(730)<.035).astype(int)
y=30000-9500*weekend+100*(temp-55)-3000*rain-6500*holiday+rng.normal(0,2000,730)
X=pd.DataFrame(dict(day=day,weekend=weekend,temperature=temp,rainfall=rain,holiday=holiday)); X.assign(ridership=y).to_csv(out/'data.csv',index=False)
rows=[]; preds={}
def run(name,model,cols=None,split=584):
    a=X if cols is None else X[cols]; model.fit(a.iloc[:split],y[:split]); p=model.predict(a.iloc[split:]); q=model.predict(a.iloc[:split]); rows.append(dict(experiment=name,split=split,train_MAE=mean_absolute_error(y[:split],q),MAE=mean_absolute_error(y[split:],p),RMSE=np.sqrt(mean_squared_error(y[split:],p)),R2=r2_score(y[split:],p))); preds[name]=p; return model
rf=lambda **kw: RandomForestRegressor(random_state=42,n_jobs=1,**kw)
# Validation uses only the first 584 days; temporarily truncate the dataset.
fullX,fully=X,y; X,y=X.iloc[:584],y[:584]
for n in [10,50,200]:
    for d in [2,5,None]: run(f'validation trees={n} depth={d}',rf(n_estimators=n,max_depth=d,min_samples_leaf=3),split=467)
best=min(rows,key=lambda r:r['MAE']); print(best)
X,y=fullX,fully
run('Mean baseline',DummyRegressor()); run('Linear regression',LinearRegression()); run('Unrestricted tree',DecisionTreeRegressor(random_state=42)); model=run('Original RF settings',rf(n_estimators=200,min_samples_leaf=3)); run('Gradient boosting',GradientBoostingRegressor(random_state=42));
import re
n,d=re.search(r'trees=(\d+) depth=(\w+)',best['experiment']).groups(); run('Validation-selected RF',rf(n_estimators=int(n),max_depth=None if d=='None' else int(d),min_samples_leaf=3)); run('Calendar only RF',rf(n_estimators=200,min_samples_leaf=3),['day','weekend','holiday']); run('Weather only RF',rf(n_estimators=200,min_samples_leaf=3),['temperature','rainfall']);
r=pd.DataFrame(rows); r.to_csv(out/'experiment_log.csv',index=False); print(r.to_string(index=False))
imp=permutation_importance(model,X.iloc[584:],y[584:],scoring='neg_mean_absolute_error',n_repeats=15,random_state=42); pd.DataFrame({'feature':X.columns,'MAE_increase':imp.importances_mean}).to_csv(out/'importance.csv',index=False)
for name in ['Original RF settings','Linear regression']:
 p=preds[name]; print(name,'bias',np.mean(p-y[584:]))
plt.figure(figsize=(7,2.5)); plt.plot(t[584:],y[584:],label='Simulated actual',lw=1); plt.plot(t[584:],preds['Original RF settings'],label='Random Forest',lw=1); plt.legend(fontsize=8); plt.xlabel('Day index'); plt.ylabel('Trips'); plt.tight_layout(); plt.savefig(out/'predictions.png',dpi=180); plt.close()
plt.figure(figsize=(7,2.5)); plt.barh(X.columns,imp.importances_mean); plt.xlabel('Increase in MAE after permutation (trips)'); plt.tight_layout(); plt.savefig(out/'importance.png',dpi=180); plt.close()
plt.figure(figsize=(7,2.5)); z=r[r.split==584]; plt.barh(z.experiment,z.MAE); plt.xlabel('Holdout MAE (trips)'); plt.tight_layout(); plt.savefig(out/'comparison.png',dpi=180); plt.close()
