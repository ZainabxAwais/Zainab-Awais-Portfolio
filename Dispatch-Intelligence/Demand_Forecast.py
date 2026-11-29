"""Prophet forecast for total monthly units, with a true 6-month holdout backtest."""
import argparse,json,os,warnings,numpy as np,pandas as pd
from prophet import Prophet
from prophet.serialize import model_to_json
from config import FORECAST_MONTHS, PROPHET_PARAMS
from data_utils import file_sha256
from sklearn.metrics import mean_absolute_error,mean_squared_error
warnings.filterwarnings('ignore')

def monthly_series(path):
    df=pd.read_excel(path); df['OrdersCreatedOn']=pd.to_datetime(df['OrdersCreatedOn'],errors='coerce'); df['Quantity']=pd.to_numeric(df['Quantity'],errors='coerce')
    s=df.dropna(subset=['OrdersCreatedOn','Quantity']).set_index('OrdersCreatedOn').resample('MS')['Quantity'].sum().sort_index()
    current=pd.Timestamp.now().normalize().replace(day=1)
    return s[s.index<current]

def make_model():
    return Prophet(**PROPHET_PARAMS)

def fit_predict(train,periods):
    m=make_model(); p=pd.DataFrame({'ds':train.index,'y':train.values}); m.fit(p)
    f=m.predict(m.make_future_dataframe(periods=periods,freq='MS')); return m,f

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--input',default='DispatchData.xlsx');ap.add_argument('--outdir',default='results');ap.add_argument('--periods',type=int,default=FORECAST_MONTHS);a=ap.parse_args();os.makedirs(a.outdir,exist_ok=True)
    s=monthly_series(a.input)
    # Backtest: last 6 complete months only
    h=min(6,max(1,len(s)//5)); bt_train=s.iloc[:-h]; bt_actual=s.iloc[-h:]; _,bt=fit_predict(bt_train,h); bp=np.maximum(0,bt.tail(h).yhat.to_numpy())
    bt_mae=float(mean_absolute_error(bt_actual,bp)); bt_rmse=float(mean_squared_error(bt_actual,bp)**.5); bt_mape=float(np.mean(np.abs((bt_actual.to_numpy()-bp)/np.maximum(bt_actual.to_numpy(),1)))*100)
    model,fc=fit_predict(s,a.periods); hist_fc=fc.iloc[:len(s)]; future=fc.tail(a.periods).copy()
    yhat=np.maximum(0,future.yhat.to_numpy()); lo=np.maximum(0,future.yhat_lower.to_numpy()); hi=np.maximum(0,future.yhat_upper.to_numpy())
    fitted=np.maximum(0,hist_fc.yhat.to_numpy()); ins_mae=float(mean_absolute_error(s,fitted)); ins_mape=float(np.mean(np.abs((s.to_numpy()-fitted)/np.maximum(s.to_numpy(),1)))*100)
    result={'model':'Prophet','dataset_sha256':file_sha256(a.input),'model_params':PROPHET_PARAMS,
            'history':{str(k.date()):float(v) for k,v in s.items()},'fitted':{str(k.date()):float(v) for k,v in zip(s.index,fitted)},
            'forecast':{str(k.date()):float(v) for k,v in zip(future.ds,yhat)},'forecast_lower':{str(k.date()):float(v) for k,v in zip(future.ds,lo)},'forecast_upper':{str(k.date()):float(v) for k,v in zip(future.ds,hi)},
            'in_sample_mae':ins_mae,'in_sample_mape_pct':ins_mape,'backtest':{'months':h,'mae_units':bt_mae,'rmse_units':bt_rmse,'mape_pct':bt_mape,'start':str(bt_actual.index.min().date()),'end':str(bt_actual.index.max().date())}}
    json.dump(result,open(os.path.join(a.outdir,'demand_forecast.json'),'w'),indent=2)
    pd.DataFrame({'month':future.ds.dt.strftime('%Y-%m'),'forecast_qty':np.round(yhat),'lower_80':np.round(lo),'upper_80':np.round(hi)}).to_csv(os.path.join(a.outdir,'demand_forecast.csv'),index=False)
    open(os.path.join(a.outdir,'prophet_model.json'),'w').write(model_to_json(model))
    print(pd.read_csv(os.path.join(a.outdir,'demand_forecast.csv')).to_string(index=False)); print('Backtest:',result['backtest'])
if __name__=='__main__':main()
