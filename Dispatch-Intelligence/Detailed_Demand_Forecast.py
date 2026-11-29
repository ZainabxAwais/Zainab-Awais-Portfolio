"""Global LightGBM product/distributor forecasts reconciled month-by-month to Prophet totals."""
import json, os, warnings
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error
from config import LIGHTGBM_PARAMS, LIGHTGBM_LAGS, LIGHTGBM_ROLLING_WINDOWS
from data_utils import file_sha256, assert_dataset_version
warnings.filterwarnings('ignore')

BASE=os.path.dirname(os.path.abspath(__file__))
DATA=os.path.join(BASE,'DispatchData.xlsx')
RES=os.path.join(BASE,'results')
os.makedirs(RES,exist_ok=True)

LAGS=LIGHTGBM_LAGS
ROLLS=LIGHTGBM_ROLLING_WINDOWS

def load_monthly(col):
    d=pd.read_excel(DATA,usecols=['OrdersCreatedOn','Quantity',col])
    d['OrdersCreatedOn']=pd.to_datetime(d['OrdersCreatedOn'],errors='coerce')
    d['Quantity']=pd.to_numeric(d['Quantity'],errors='coerce')
    d=d.dropna(subset=['OrdersCreatedOn','Quantity',col])
    d=d[d['OrdersCreatedOn'] < pd.Timestamp.now().normalize().replace(day=1)]
    d['month']=d['OrdersCreatedOn'].dt.to_period('M').dt.to_timestamp()
    g=d.groupby([col,'month'],as_index=False)['Quantity'].sum().rename(columns={'Quantity':'y'})
    months=pd.date_range(g.month.min(),g.month.max(),freq='MS')
    entities=pd.Index(g[col].astype(str).unique(),name=col)
    grid=pd.MultiIndex.from_product([entities,months],names=[col,'month']).to_frame(index=False)
    g[col]=g[col].astype(str)
    return grid.merge(g,on=[col,'month'],how='left').fillna({'y':0.0})

def add_features(x,col,code_map):
    x=x.sort_values([col,'month']).copy()
    x['entity_code']=x[col].map(code_map).astype(int)
    x['month_num']=x.month.dt.month
    x['quarter']=x.month.dt.quarter
    x['year']=x.month.dt.year
    grp=x.groupby(col,sort=False)['y']
    for lag in LAGS:x[f'lag_{lag}']=grp.shift(lag)
    for w in ROLLS:x[f'roll_{w}']=grp.transform(lambda s:s.shift(1).rolling(w,min_periods=1).mean())
    return x

def model_features():
    return ['entity_code','month_num','quarter','year']+[f'lag_{x}' for x in LAGS]+[f'roll_{x}' for x in ROLLS]

def train_and_forecast(col,future_months,prophet_totals):
    monthly=load_monthly(col)
    entities=sorted(monthly[col].unique())
    code_map={v:i for i,v in enumerate(entities)}
    feat=add_features(monthly,col,code_map).dropna(subset=['lag_12']).copy()
    features=model_features()

    # Chronological six-month validation, reported for transparency.
    cutoff=feat.month.max()-pd.DateOffset(months=5)
    tr=feat[feat.month<cutoff]; va=feat[feat.month>=cutoff]
    params=LIGHTGBM_PARAMS
    bt=LGBMRegressor(**params); bt.fit(tr[features],tr.y)
    vp=np.maximum(0,bt.predict(va[features]))
    mae=float(mean_absolute_error(va.y,vp)) if len(va) else None
    wape=float(np.abs(va.y-vp).sum()/max(va.y.sum(),1)*100) if len(va) else None

    model=LGBMRegressor(**params); model.fit(feat[features],feat.y)
    work=monthly.copy()
    outputs=[]
    for month,total in zip(future_months,prophet_totals):
        rows=[]
        for entity in entities:
            hist=work[work[col]==entity].sort_values('month').y.to_numpy(dtype=float)
            r={col:entity,'month':month,'entity_code':code_map[entity],'month_num':month.month,'quarter':month.quarter,'year':month.year}
            for lag in LAGS:r[f'lag_{lag}']=hist[-lag] if len(hist)>=lag else 0.0
            for w in ROLLS:r[f'roll_{w}']=float(np.mean(hist[-w:])) if len(hist) else 0.0
            rows.append(r)
        frame=pd.DataFrame(rows)
        raw=np.maximum(0,model.predict(frame[features]))
        # Month-by-month reconciliation: detailed forecasts exactly equal Prophet total.
        if raw.sum()<=0: raw=np.ones(len(raw))
        reconciled=raw*(float(total)/raw.sum())
        frame['ForecastUnits']=reconciled
        outputs.append(frame[[col,'month','ForecastUnits']])
        add=frame[[col,'month','ForecastUnits']].rename(columns={'ForecastUnits':'y'})
        work=pd.concat([work,add],ignore_index=True)
    out=pd.concat(outputs,ignore_index=True)
    ranking=out.groupby(col,as_index=False).ForecastUnits.sum().sort_values('ForecastUnits',ascending=False).reset_index(drop=True)
    ranking['Rank']=np.arange(1,len(ranking)+1)
    ranking['ForecastUnits']=ranking.ForecastUnits.round().astype(int)
    top=ranking.head(10)[['Rank',col,'ForecastUnits']].to_dict('records')
    monthly_rows=out.copy(); monthly_rows['month']=monthly_rows.month.dt.strftime('%Y-%m-%d'); monthly_rows['ForecastUnits']=monthly_rows.ForecastUnits.round(2)
    return top,monthly_rows.to_dict('records'),{'mae_units':mae,'wape_pct':wape,'validation_start':str(cutoff.date()),'validation_end':str(feat.month.max().date())}

def main():
    pf=os.path.join(RES,'demand_forecast.json')
    if not os.path.exists(pf):raise FileNotFoundError('Run Demand_Forecast.py first so results/demand_forecast.json exists.')
    f=json.load(open(pf))
    assert_dataset_version(DATA,f,'Prophet forecast')
    future_months=[pd.Timestamp(k) for k in f['forecast'].keys()]
    totals=[max(0,float(v)) for v in f['forecast'].values()]
    pr,pm,pmet=train_and_forecast('ProductName',future_months,totals)
    dr,dm,dmet=train_and_forecast('Distributor',future_months,totals)
    result={'method':'Global LightGBM with monthly Prophet reconciliation','dataset_sha256':file_sha256(DATA),'model_params':LIGHTGBM_PARAMS,'lags':list(LAGS),'rolling_windows':list(ROLLS),'product_ranking':pr,'distributor_ranking':dr,'product_monthly_forecast':pm,'distributor_monthly_forecast':dm,'validation':{'products':pmet,'distributors':dmet},'prophet_monthly_totals':{str(k.date()):float(v) for k,v in zip(future_months,totals)}}
    with open(os.path.join(RES,'detailed_demand_forecast.json'),'w') as fh:json.dump(result,fh,indent=2)
    print('Saved results/detailed_demand_forecast.json')
    print('Product validation:',pmet); print('Distributor validation:',dmet)
    print('\nTop products:'); print(pd.DataFrame(pr).to_string(index=False))
    print('\nTop distributors:'); print(pd.DataFrame(dr).to_string(index=False))
if __name__=='__main__':main()
