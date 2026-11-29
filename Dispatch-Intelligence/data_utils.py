import hashlib
import pandas as pd
from config import EXPECTED_DELIVERY_DAYS

def add_delay_columns(df):
    d=df.copy()
    d['OrdersCreatedOn']=pd.to_datetime(d['OrdersCreatedOn'],errors='coerce')
    d['ShippedDate']=pd.to_datetime(d['ShippedDate'],errors='coerce')
    d['Quantity']=pd.to_numeric(d['Quantity'],errors='coerce')
    d['ExpectedDeliveryDate']=d['OrdersCreatedOn']+pd.Timedelta(days=EXPECTED_DELIVERY_DAYS)
    raw=(d['ShippedDate']-d['ExpectedDeliveryDate']).dt.total_seconds()/3600
    d['DeliveryDelayHrs']=raw.clip(lower=0)
    d['IsLate']=(raw>0).astype(int)
    return d

def file_sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()

def assert_dataset_version(path, metadata, artifact_name='model'):
    expected=metadata.get('dataset_sha256') if isinstance(metadata,dict) else None
    if not expected:
        raise RuntimeError(f'{artifact_name} has no dataset version metadata. Regenerate it.')
    current=file_sha256(path)
    if current!=expected:
        raise RuntimeError(f'{artifact_name} is stale: DispatchData.xlsx changed. Regenerate/retrain the artifact.')
