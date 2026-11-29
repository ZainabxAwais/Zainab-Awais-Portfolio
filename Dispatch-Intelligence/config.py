EXPECTED_DELIVERY_DAYS = 5
LATE_PROBABILITY_THRESHOLD = 0.50
DELAY_OUTLIER_QUANTILE = 0.995
TRAIN_RATIO = 0.80
FORECAST_MONTHS = 6

XGB_CLASSIFIER_PARAMS = dict(n_estimators=500,max_depth=7,learning_rate=.05,subsample=.85,colsample_bytree=.85,objective='binary:logistic',eval_metric='logloss',random_state=42,n_jobs=-1)
XGB_REGRESSOR_PARAMS = dict(n_estimators=650,max_depth=7,learning_rate=.04,subsample=.85,colsample_bytree=.85,objective='reg:squarederror',eval_metric='mae',random_state=42,n_jobs=-1)
PROPHET_PARAMS = dict(yearly_seasonality=True,weekly_seasonality=False,daily_seasonality=False,seasonality_mode='multiplicative',changepoint_prior_scale=.1,interval_width=.8)
LIGHTGBM_PARAMS = dict(n_estimators=500,learning_rate=.04,num_leaves=63,subsample=.9,colsample_bytree=.9,random_state=42,n_jobs=-1,verbosity=-1)
LIGHTGBM_LAGS=(1,2,3,6,12)
LIGHTGBM_ROLLING_WINDOWS=(3,6,12)
