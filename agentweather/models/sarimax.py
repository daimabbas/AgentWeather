"""SARIMAX AR(1) with intercept and known daily Fourier regressors.
Fit once on training hours. Rolling-origin forecasts condition only on the
actual observation at the issue time (no measurement noise, AR order one).
"""
import warnings
import numpy as np
import pandas as pd
from scipy.special import ndtr
from statsmodels.tsa.statespace.sarimax import SARIMAX
from agentweather.models.training_data import raw_channels,decode_channels,CHANNELS
from agentweather.data.features import RAIN_THRESHOLD_MM
from agentweather.data.store import StoreError


def calendar_exog(timestamps):
    t=pd.DatetimeIndex(timestamps)
    h=t.hour.to_numpy()+t.minute.to_numpy()/60.
    a=2*np.pi*h/24
    return np.stack([np.sin(a),np.cos(a),np.sin(2*a),np.cos(2*a)],axis=-1)


def train_sarimax(data,*,maxiter=60):
    h=data['history'];last=int(data['indices'][data['masks']['train']].max())+24
    raw=raw_channels(h.iloc[:last+1]);exog=calendar_exog(h.timestamp_utc.iloc[:last+1]);results={}
    for j,name in enumerate(CHANNELS):
        v=raw[:,j];center=float(np.nanmean(v));scale=float(np.nanstd(v))
        if not np.isfinite([center,scale]).all():raise StoreError(f'SARIMAX training data missing: {name}')
        if scale<1e-8:
            results[name]={'constant':center,'converged':True};continue
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            fitted=SARIMAX((v-center)/scale,exog=exog,order=(1,0,0),trend='c',enforce_stationarity=True).fit(disp=False,maxiter=maxiter)
        pars=dict(zip(fitted.param_names,map(float,fitted.params)))
        if not np.isfinite(list(pars.values())).all():raise StoreError(f'SARIMAX nonfinite parameters: {name}')
        results[name]={'center':center,'scale':scale,'params':pars,'converged':bool(fitted.mle_retvals.get('converged',False)),'warning_types':sorted({type(w.message).__name__ for w in caught})}
    return {'channels':results,'order':[1,0,0],'daily_fourier_harmonics':2,'training_end':h.timestamp_utc.iloc[last].isoformat()}


def predict_sarimax(bundle,history,indices):
    idx=np.asarray(indices,dtype=int);origin=pd.DatetimeIndex(history.timestamp_utc.iloc[idx]);past=raw_channels(history)[idx]
    if not np.isfinite(past).all():raise StoreError('SARIMAX requires valid raw observations at forecast origins.')
    e0=calendar_exog(origin)
    exog=np.stack([calendar_exog(origin+pd.Timedelta(hours=h)) for h in range(1,25)],axis=1)
    means=np.zeros((len(idx),24,len(CHANNELS)));std=np.zeros_like(means)
    for j,name in enumerate(CHANNELS):
        r=bundle['channels'][name]
        if 'constant' in r: means[...,j]=r['constant'];continue
        p=r['params'];beta=np.array([p[f'x{i}'] for i in range(1,5)])
        phi=p['ar.L1'];intercept=p['intercept'];sigma2=max(p['sigma2'],0.)
        state=(past[:,j]-r['center'])/r['scale']-e0@beta
        var=0.
        for k in range(24):
            state=intercept+phi*state;var=phi**2*var+sigma2
            means[:,k,j]=r['center']+r['scale']*(state+exog[:,k,:]@beta)
            std[:,k,j]=r['scale']*np.sqrt(var)
    j=CHANNELS.index('precipitation_mm');mu=means[...,j];sd=std[...,j]
    prob=np.where(sd>1e-10,ndtr((mu-RAIN_THRESHOLD_MM)/np.maximum(sd,1e-10)),(mu>=RAIN_THRESHOLD_MM).astype(float))
    return decode_channels(means,prob)
