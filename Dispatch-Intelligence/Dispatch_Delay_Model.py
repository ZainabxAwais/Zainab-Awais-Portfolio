"""Two-stage dispatch lateness model.

Business definition:
    ExpectedDeliveryDate = OrdersCreatedOn + 5 days
    DeliveryDelayHrs = max(0, ShippedDate - ExpectedDeliveryDate)

Stage 1: XGBoost classifier predicts whether the shipment will be late.
Stage 2: XGBoost regressor predicts hours late, conditional on being late.
A chronological 80/20 split is used. Extreme positive late delays above the
training-set 99.5th percentile are excluded from the stage-2 regressor only.
"""
import argparse, json, os, joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from config import EXPECTED_DELIVERY_DAYS, LATE_PROBABILITY_THRESHOLD, DELAY_OUTLIER_QUANTILE, TRAIN_RATIO, XGB_CLASSIFIER_PARAMS, XGB_REGRESSOR_PARAMS
from data_utils import add_delay_columns, file_sha256
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, mean_absolute_error,
                             mean_squared_error, r2_score)

FEATURE_COLS = [
    'Quantity','LogQuantity','OrderMonth','OrderDayOfWeek','OrderYear','OrderHour','IsWeekend',
    'WarehouseFreq','DistributorFreq','ProductNameFreq','ProductWarehouseFreq',
    'WarehouseLateRate','DistributorLateRate','ProductNameLateRate','ProductWarehouseLateRate',
    'WarehouseMeanLateHrs','DistributorMeanLateHrs','ProductNameMeanLateHrs','ProductWarehouseMeanLateHrs'
]

def load_data(path):
    d = add_delay_columns(pd.read_excel(path))
    d = d.dropna(subset=['OrdersCreatedOn','ShippedDate','Quantity','Warehouse','Distributor','ProductName']).copy()
    d['ProductWarehouse'] = d['ProductName'].astype(str) + '|||' + d['Warehouse'].astype(str)
    d['OrderMonth'] = d['OrdersCreatedOn'].dt.month
    d['OrderDayOfWeek'] = d['OrdersCreatedOn'].dt.dayofweek
    d['OrderYear'] = d['OrdersCreatedOn'].dt.year
    d['OrderHour'] = d['OrdersCreatedOn'].dt.hour
    d['IsWeekend'] = d['OrderDayOfWeek'].isin([5,6]).astype(int)
    d['LogQuantity'] = np.log1p(d['Quantity'].clip(lower=0))
    return d.sort_values('OrdersCreatedOn').reset_index(drop=True)

def make_encoders(train):
    enc = {'freq':{}, 'late_rate':{}, 'mean_late':{}}
    enc['global_late_rate'] = float(train['IsLate'].mean())
    late = train[train['IsLate']==1]
    enc['global_mean_late'] = float(late['DeliveryDelayHrs'].mean()) if len(late) else 0.0
    for col in ['Warehouse','Distributor','ProductName','ProductWarehouse']:
        enc['freq'][col] = train[col].astype(str).value_counts(normalize=True).to_dict()
        enc['late_rate'][col] = train.groupby(col)['IsLate'].mean().to_dict()
        enc['mean_late'][col] = late.groupby(col)['DeliveryDelayHrs'].mean().to_dict()
    enc['warehouses'] = sorted(train['Warehouse'].astype(str).unique().tolist())
    enc['distributors'] = sorted(train['Distributor'].astype(str).unique().tolist())
    enc['products'] = sorted(train['ProductName'].astype(str).unique().tolist())
    return enc

def transform(df, enc):
    z=df.copy()
    for col in ['Warehouse','Distributor','ProductName','ProductWarehouse']:
        s=z[col].astype(str)
        z[f'{col}Freq']=s.map(enc['freq'][col]).fillna(0.0)
        z[f'{col}LateRate']=s.map(enc['late_rate'][col]).fillna(enc['global_late_rate'])
        z[f'{col}MeanLateHrs']=s.map(enc['mean_late'][col]).fillna(enc['global_mean_late'])
    return z

def main():
    base=os.path.dirname(os.path.abspath(__file__))
    ap=argparse.ArgumentParser()
    ap.add_argument('--input',default=os.path.join(base,'DispatchData.xlsx'))
    ap.add_argument('--outdir',default=os.path.join(base,'results'))
    a=ap.parse_args(); os.makedirs(a.outdir,exist_ok=True)
    d=load_data(a.input)
    cut=max(1,int(len(d)*TRAIN_RATIO)); train=d.iloc[:cut].copy(); test=d.iloc[cut:].copy()
    enc=make_encoders(train); train=transform(train,enc); test=transform(test,enc)
    Xtr=train[FEATURE_COLS]; Xte=test[FEATURE_COLS]
    clf=xgb.XGBClassifier(**XGB_CLASSIFIER_PARAMS)
    clf.fit(Xtr,train['IsLate'])
    prob=clf.predict_proba(Xte)[:,1]; pred_cls=(prob>=LATE_PROBABILITY_THRESHOLD).astype(int)
    train_late=train[train.IsLate==1].copy()
    cap=float(train_late.DeliveryDelayHrs.quantile(DELAY_OUTLIER_QUANTILE))
    reg_train=train_late[train_late.DeliveryDelayHrs<=cap].copy()
    reg=xgb.XGBRegressor(**XGB_REGRESSOR_PARAMS)
    reg.fit(reg_train[FEATURE_COLS],reg_train['DeliveryDelayHrs'])
    late_test=test[test.IsLate==1].copy(); reg_pred=np.maximum(0,reg.predict(late_test[FEATURE_COLS]))
    combined=np.where(pred_cls==1,np.maximum(0,reg.predict(Xte)),0.0)
    metrics={
      'model':'Two-stage XGBoost lateness model', 'expected_delivery_days':EXPECTED_DELIVERY_DAYS, 'dataset_sha256':file_sha256(a.input),
      'target':f'Hours late beyond OrdersCreatedOn + {EXPECTED_DELIVERY_DAYS} days', 'split':'chronological 80/20',
      'late_rate_all':float(d.IsLate.mean()), 'stage2_outlier_cap_hours':cap,
      'classifier_test':{
        'accuracy':float(accuracy_score(test.IsLate,pred_cls)),
        'precision':float(precision_score(test.IsLate,pred_cls,zero_division=0)),
        'recall':float(recall_score(test.IsLate,pred_cls,zero_division=0)),
        'f1':float(f1_score(test.IsLate,pred_cls,zero_division=0)),
        'roc_auc':float(roc_auc_score(test.IsLate,prob))},
      'late_regressor_test':{
        'mae_hours':float(mean_absolute_error(late_test.DeliveryDelayHrs,reg_pred)),
        'rmse_hours':float(mean_squared_error(late_test.DeliveryDelayHrs,reg_pred)**.5),
        'r2':float(r2_score(late_test.DeliveryDelayHrs,reg_pred)), 'n_late':int(len(late_test))},
      'combined_test':{
        'mae_hours':float(mean_absolute_error(test.DeliveryDelayHrs,combined)),
        'rmse_hours':float(mean_squared_error(test.DeliveryDelayHrs,combined)**.5)},
      'n_train':int(len(train)), 'n_test':int(len(test)), 'features':FEATURE_COLS
    }
    clf.save_model(os.path.join(a.outdir,'delay_late_classifier.json'))
    reg.save_model(os.path.join(a.outdir,'delay_hours_regressor.json'))
    joblib.dump(enc,os.path.join(a.outdir,'delay_encoders.pkl'))
    importance=pd.DataFrame({'Feature':FEATURE_COLS,'ClassifierImportance':clf.feature_importances_,'RegressorImportance':reg.feature_importances_}).sort_values('ClassifierImportance',ascending=False)
    importance.to_csv(os.path.join(a.outdir,'delay_feature_importance.csv'),index=False)
    with open(os.path.join(a.outdir,'delay_model_metrics.json'),'w') as f: json.dump(metrics,f,indent=2)
    sample=test[['OrdersCreatedOn','ExpectedDeliveryDate','ShippedDate','Warehouse','Distributor','ProductName','Quantity','IsLate','DeliveryDelayHrs']].copy()
    sample['PredictedLateProbability']=prob; sample['PredictedDelayHrs']=combined
    sample.head(1000).to_csv(os.path.join(a.outdir,'delay_predictions_sample.csv'),index=False)
    print(json.dumps(metrics,indent=2))

if __name__=='__main__': main()
