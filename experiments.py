from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import LinearRegression
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.inspection import permutation_importance

out=Path('results'); out.mkdir(exist_ok=True)
path=Path('Metro_Interstate_Traffic_Volume.csv.gz')
url='https://archive.ics.uci.edu/static/public/492/metro+interstate+traffic+volume.zip'
if not path.exists():
    import urllib.request, zipfile, io
    with urllib.request.urlopen(url, timeout=60) as response:
        with zipfile.ZipFile(io.BytesIO(response.read())) as archive:
            path.write_bytes(archive.read(path.name))
df=pd.read_csv(path, keep_default_na=False)
print('Raw rows:',len(df))
df['date_time']=pd.to_datetime(df.date_time)
# Multiple weather descriptions can occur at the same timestamp. Aggregate numeric observations once per hour.
assert df.groupby('date_time').traffic_volume.nunique().max()==1, 'Conflicting traffic counts require review'
df['holiday']=(df.holiday!='None').astype(int)
df.loc[~df.temp.between(200,330),'temp']=np.nan
df.loc[~df.rain_1h.between(0,300),'rain_1h']=np.nan
df=df.groupby('date_time',as_index=False).agg({'traffic_volume':'first','holiday':'max','temp':'mean','rain_1h':'mean','snow_1h':'mean','clouds_all':'mean'}).dropna().sort_values('date_time').reset_index(drop=True)
df['day']=df.date_time.dt.dayofweek; df['weekend']=(df.day>=5).astype(int); df['hour']=df.date_time.dt.hour; df['month']=df.date_time.dt.month
# One-hot calendar variables allow linear regression to model non-monotonic hour effects.
calendar=pd.get_dummies(df[['day','hour','month']].astype(str),dtype=float).join(df[['weekend','holiday']])
weather=df[['temp','rain_1h','snow_1h','clouds_all']]
X=calendar.join(weather); y=df.traffic_volume.to_numpy(); split=int(.8*len(df)); val=int(.8*split)
df.to_csv(out/'data.csv',index=False)
print('Clean hours:',len(df),'train:',split,'test:',len(df)-split,'test begins:',df.date_time.iloc[split])
rows=[]; preds={}
def run(name,model,a=X,start=split,end=len(df),phase='test'):
    model.fit(a.iloc[:start],y[:start]); p=model.predict(a.iloc[start:end]); q=model.predict(a.iloc[:start]); rows.append(dict(experiment=name,phase=phase,train_rows=start,evaluation_rows=end-start,train_MAE=mean_absolute_error(y[:start],q),MAE=mean_absolute_error(y[start:end],p),RMSE=np.sqrt(mean_squared_error(y[start:end],p)),R2=r2_score(y[start:end],p))); preds[name]=p; return model
rf=lambda **kw: RandomForestRegressor(random_state=42,n_jobs=-1,min_samples_leaf=3,**kw)
settings=[]
for n in [10,50,200]:
    for d in [2,5,None]:
        run(f'Validation trees={n} depth={d}',rf(n_estimators=n,max_depth=d),start=val,end=split,phase='validation'); settings.append((rows[-1]['MAE'],n,d))
_,n,d=min(settings,key=lambda s:s[0]); print('Selected settings:',n,d)
run('Mean baseline',DummyRegressor()); run('Linear regression',LinearRegression()); run('Unrestricted tree',DecisionTreeRegressor(random_state=42)); model=run('Original RF settings',rf(n_estimators=200)); run('Gradient boosting',GradientBoostingRegressor(random_state=42)); run('Validation-selected RF',rf(n_estimators=n,max_depth=d)); run('Calendar only RF',rf(n_estimators=200),calendar); run('Weather only RF',rf(n_estimators=200),weather)
r=pd.DataFrame(rows); r.to_csv(out/'experiment_log.csv',index=False); print(r.to_string(index=False))
# Permute each original feature as a group, preserving one-hot consistency.
rng=np.random.default_rng(42); test=X.iloc[split:].copy(); baseline=mean_absolute_error(y[split:],model.predict(test)); importance=[]
for name in ['day','hour','month','weekend','holiday',*weather.columns]:
    cols=[c for c in X if c==name or c.startswith(name+'_')]; scores=[]
    for _ in range(5):
        shuffled=test.copy(); shuffled[cols]=test[cols].to_numpy()[rng.permutation(len(test))]; scores.append(mean_absolute_error(y[split:],model.predict(shuffled))-baseline)
    importance.append((name,np.mean(scores)))
imp=pd.DataFrame(importance,columns=['feature','MAE_increase']); imp.to_csv(out/'importance.csv',index=False)
pd.DataFrame({'date_time':df.date_time.iloc[split:].to_numpy(),'actual':y[split:],**{k:v for k,v in preds.items() if not k.startswith('Validation trees=')}}).to_csv(out/'predictions.csv',index=False)
plt.figure(figsize=(10,4)); z=r[r.phase=='test']; plt.barh(z.experiment,z.MAE); plt.xlabel('Test MAE (vehicles/hour)'); plt.tight_layout(); plt.savefig(out/'comparison.png',dpi=180); plt.close()
plt.figure(figsize=(9,4)); plt.barh(imp.feature,imp.MAE_increase); plt.xlabel('Increase in MAE after permutation (vehicles/hour)'); plt.tight_layout(); plt.savefig(out/'importance.png',dpi=180); plt.close()
mask=df.date_time.iloc[split:]<df.date_time.iloc[split]+pd.Timedelta(days=7); k=int(mask.sum()); plt.figure(figsize=(11,4)); plt.plot(df.date_time.iloc[split:split+k],y[split:split+k],label='Observed'); plt.plot(df.date_time.iloc[split:split+k],preds['Original RF settings'][:k],label='Random Forest'); plt.legend(); plt.ylabel('Vehicles/hour'); plt.xticks(rotation=25); plt.tight_layout(); plt.savefig(out/'predictions.png',dpi=180); plt.close()
