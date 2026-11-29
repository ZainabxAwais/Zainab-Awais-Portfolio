from flask import Flask,render_template,jsonify,request
import os,json,joblib,numpy as np,pandas as pd
import xgboost as xgb
from config import EXPECTED_DELIVERY_DAYS, LATE_PROBABILITY_THRESHOLD, DELAY_OUTLIER_QUANTILE
from data_utils import add_delay_columns, assert_dataset_version
app=Flask(__name__)
BASE=os.path.dirname(os.path.abspath(__file__)); DATA=os.path.join(BASE,'DispatchData.xlsx'); RES=os.path.join(BASE,'results')
_cache={}
def data():
    if 'df' not in _cache:
        d=add_delay_columns(pd.read_excel(DATA))
        _cache['df']=d
    return _cache['df']
def clean_delay(d):
    x=d.dropna(subset=['DeliveryDelayHrs']).copy(); late=x[x.DeliveryDelayHrs>0]; cap=float(late.DeliveryDelayHrs.quantile(DELAY_OUTLIER_QUANTILE)) if len(late) else 0.0
    return x[(x.DeliveryDelayHrs==0)|(x.DeliveryDelayHrs<=cap)],cap
def records(x): return json.loads(x.replace({np.nan:None}).to_json(orient='records',date_format='iso'))
@app.route('/')
def index():return render_template('index.html')
@app.route('/api/overview-stats')
def overview():
    d=data(); cd,cap=clean_delay(d); latest=d.OrdersCreatedOn.max(); recent=d[d.OrdersCreatedOn>=latest-pd.DateOffset(months=12)]
    def top(frame,col,n=10):return records(frame.groupby(col,as_index=False).agg(Units=('Quantity','sum'),Orders=('Quantity','size')).sort_values('Units',ascending=False).head(n))
    late=d[d.DeliveryDelayHrs>0].DeliveryDelayHrs
    k={'total_orders':len(d),'total_units':float(d.Quantity.sum()),'unique_products':int(d.ProductName.nunique()),'distributors':int(d.Distributor.nunique()),'warehouses':int(d.Warehouse.nunique()),'avg_qty_order':float(d.Quantity.mean()),'date_start':str(d.OrdersCreatedOn.min().date()),'date_end':str(d.OrdersCreatedOn.max().date()),'median_delay_hours':float(late.median()),'mean_delay_hours':float(late.mean()),'p90_delay_hours':float(late.quantile(.9)),'late_rows':int((d.IsLate==1).sum()),'on_time_rows':int((d.IsLate==0).sum()),'late_rate_pct':float(d.IsLate.mean()*100),'delay_outlier_cap_hours':cap}
    return jsonify(success=True,kpis=k,top_products=top(d,'ProductName'),top_distributors=top(d,'Distributor'),recent_products=top(recent,'ProductName'),recent_distributors=top(recent,'Distributor'))
def artifacts():
    clf=xgb.XGBClassifier(); clf.load_model(os.path.join(RES,'delay_late_classifier.json'))
    reg=xgb.XGBRegressor(); reg.load_model(os.path.join(RES,'delay_hours_regressor.json'))
    enc=joblib.load(os.path.join(RES,'delay_encoders.pkl'))
    with open(os.path.join(RES,'delay_model_metrics.json'),'r') as file: metrics=json.load(file)
    assert_dataset_version(DATA,metrics,'delay model')
    return clf,reg,enc,metrics
def feature_row(enc,warehouse,distributor,product,quantity,dt):
    pw=str(product)+'|||'+str(warehouse); fq=enc['freq']; lr=enc['late_rate']; ml=enc['mean_late']
    def get(m,c,v,default): return float(m.get(c,{}).get(str(v),default))
    return pd.DataFrame([{'Quantity':quantity,'LogQuantity':np.log1p(max(quantity,0)),'OrderMonth':dt.month,'OrderDayOfWeek':dt.dayofweek,'OrderYear':dt.year,'OrderHour':dt.hour,'IsWeekend':int(dt.dayofweek in [5,6]),'WarehouseFreq':get(fq,'Warehouse',warehouse,0),'DistributorFreq':get(fq,'Distributor',distributor,0),'ProductNameFreq':get(fq,'ProductName',product,0),'ProductWarehouseFreq':get(fq,'ProductWarehouse',pw,0),'WarehouseLateRate':get(lr,'Warehouse',warehouse,enc['global_late_rate']),'DistributorLateRate':get(lr,'Distributor',distributor,enc['global_late_rate']),'ProductNameLateRate':get(lr,'ProductName',product,enc['global_late_rate']),'ProductWarehouseLateRate':get(lr,'ProductWarehouse',pw,enc['global_late_rate']),'WarehouseMeanLateHrs':get(ml,'Warehouse',warehouse,enc['global_mean_late']),'DistributorMeanLateHrs':get(ml,'Distributor',distributor,enc['global_mean_late']),'ProductNameMeanLateHrs':get(ml,'ProductName',product,enc['global_mean_late']),'ProductWarehouseMeanLateHrs':get(ml,'ProductWarehouse',pw,enc['global_mean_late'])}])
@app.route('/api/delay-model')
def delay_model():
    clf,reg,enc,metrics=artifacts()
    return jsonify(success=True,metrics=metrics,options={'warehouses':enc['warehouses'],'products':enc['products'],'distributors':enc['distributors']})
@app.route('/api/predict-delay',methods=['POST'])
def predict_delay():
    q=request.get_json(silent=True) or {}; warehouse=q.get('warehouse'); product=q.get('product'); qty=float(q.get('quantity',10)); dt=pd.to_datetime(q.get('order_datetime') or pd.Timestamp.now())
    if not warehouse or not product:return jsonify(success=False,error='Select both product and warehouse.'),400
    d=data(); pair=d[(d.Warehouse.astype(str)==str(warehouse))&(d.ProductName.astype(str)==str(product))]
    if pair.empty:return jsonify(success=False,error='No historical rows for this product/warehouse combination.'),400
    distributor=q.get('distributor') or str(pair.Distributor.value_counts().index[0])
    clf,reg,enc,metrics=artifacts(); X=feature_row(enc,warehouse,distributor,product,qty,dt)
    late_prob=float(clf.predict_proba(X)[0,1]); predicted_late=late_prob>=LATE_PROBABILITY_THRESHOLD
    pred=max(0,float(reg.predict(X)[0])) if predicted_late else 0.0
    expected=dt+pd.Timedelta(days=EXPECTED_DELIVERY_DAYS); estimated=expected+pd.Timedelta(hours=pred)
    valid=pair.dropna(subset=['DeliveryDelayHrs']); late=valid[valid.DeliveryDelayHrs>0].DeliveryDelayHrs
    hist={'observations':int(len(valid)),'late_observations':int(len(late)),'late_rate_pct':float((valid.DeliveryDelayHrs>0).mean()*100),'median_hours':float(late.median()) if len(late) else 0.0,'mean_hours':float(late.mean()) if len(late) else 0.0,'p90_hours':float(late.quantile(.9)) if len(late) else 0.0}
    return jsonify(success=True,predicted_late=bool(predicted_late),late_probability=round(late_prob,4),predicted_delay_hours=round(pred,1),predicted_delay_days=round(pred/24,2),expected_delivery_datetime=expected.isoformat(),estimated_ship_datetime=estimated.isoformat(),historical_reference=hist,context={'warehouse':warehouse,'product':product,'quantity':qty,'distributor_used':distributor},model_mae_hours=metrics['combined_test']['mae_hours'])
@app.route('/api/delay-table')
def delay_table():
    x = data().copy()

    # Basic grouped statistics using ALL records
    g = x.groupby(
        ['Warehouse', 'ProductName'],
        as_index=False
    ).agg(
        Orders=('Quantity', 'size'),
        TypicalQty=('Quantity', 'median'),
        LateRate=('IsLate', 'mean')
    )

    # Delay statistics using ONLY late records
    late = x[x['IsLate'] == 1].copy()

    late_stats = late.groupby(
        ['Warehouse', 'ProductName'],
        as_index=False
    ).agg(
        HistoricalMedianHrs=('DeliveryDelayHrs', 'median'),
        HistoricalP90Hrs=(
            'DeliveryDelayHrs',
            lambda s: s.quantile(0.90)
        )
    )

    # Combine overall statistics with late-only delay statistics
    g = g.merge(
        late_stats,
        on=['Warehouse', 'ProductName'],
        how='left'
    )

    # Convert late rate from decimal to percentage if desired
    # Keep as decimal here because main.js multiplies by 100.

    g = g.sort_values(
        'Orders',
        ascending=False
    ).head(50)

    return jsonify(
        success=True,
        rows=g.to_dict('records')
    )
def detailed_forecast_rankings():
    path = os.path.join(RES, 'detailed_demand_forecast.json')

    if not os.path.exists(path):
        raise FileNotFoundError(
            'Run Detailed_Demand_Forecast.py to generate detailed forecast results.'
        )

    with open(path, 'r', encoding='utf-8') as file:
        detail = json.load(file)
    assert_dataset_version(DATA,detail,'detailed demand forecast')

    if 'product_ranking' not in detail:
        raise KeyError(
            'product_ranking not found in detailed_demand_forecast.json'
        )

    if 'distributor_ranking' not in detail:
        raise KeyError(
            'distributor_ranking not found in detailed_demand_forecast.json'
        )

    return detail
@app.route('/api/demand-forecast')
def demand_forecast():
    p = os.path.join(RES, 'demand_forecast.json')
    if not os.path.exists(p):
        return jsonify(success=False,error='Run Demand_Forecast.py to generate Prophet results.'),503

    with open(p, 'r') as file:
        f = json.load(file)
    assert_dataset_version(DATA,f,'Prophet forecast')

    table=[{'month':k,'forecast':f['forecast'][k],'lower':f['forecast_lower'][k],'upper':f['forecast_upper'][k]} for k in f['forecast']]

    try:
        detail = detailed_forecast_rankings()
        product_ranking = detail['product_ranking']
        distributor_ranking = detail['distributor_ranking']
    except (FileNotFoundError, KeyError, json.JSONDecodeError) as e:
        return jsonify(success=False,error=str(e)),503

    return jsonify(
        success=True,
        history={'labels':list(f['history']),'values':list(f['history'].values())},
        fitted={'labels':list(f['fitted']),'values':list(f['fitted'].values())},
        forecast={'labels':list(f['forecast']),'values':list(f['forecast'].values()),'lower':list(f['forecast_lower'].values()),'upper':list(f['forecast_upper'].values())},
        forecast_table=table,
        diagnostics={'in_sample_mae':f.get('in_sample_mae'),'in_sample_mape':f.get('in_sample_mape_pct'),'backtest':f.get('backtest')},
        product_ranking=product_ranking,
        distributor_ranking=distributor_ranking
    )

if __name__ == "__main__":
    app.run(debug=True, port=5051)