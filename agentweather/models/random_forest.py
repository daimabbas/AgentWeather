"""Joint multi-output Random Forest with train-only output scaling."""
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from agentweather.models.training_data import decode_channels, CHANNELS


def train_random_forest(data,*,trees=40,seed=42,jobs=2):
    mask=data['masks']['train'];y=np.concatenate([data['y'][mask],data['rain'][mask,...,None]],axis=-1)
    center=y.mean(axis=(0,1));scale=y.std(axis=(0,1));scale=np.where(scale<1e-6,1.,scale)
    scaled=((y-center)/scale).reshape(len(y),-1)
    model=RandomForestRegressor(n_estimators=trees,max_depth=10,min_samples_leaf=4,max_features=0.30,n_jobs=jobs,random_state=seed)
    model.fit(data['x'][mask],scaled)
    return {'model':model,'target_center':center,'target_scale':scale,'horizon':24,'channels':list(CHANNELS)}


def predict_random_forest(bundle,x):
    n=len(x);p=bundle['model'].predict(x).reshape(n,24,len(CHANNELS)+1)
    p=p*bundle['target_scale']+bundle['target_center']
    return decode_channels(p[...,:-1],p[...,-1])
