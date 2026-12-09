"""Model explanations from held-out inputs. RF SHAP for un-clipped raw outputs;
LSTM grouped temporal permutation sensitivity; SARIMAX coefficients.
No raw samples are uploaded with explanation or drift summaries.
"""
import numpy as np
import pandas as pd
import joblib
from agentweather.data.store import feature_columns
from agentweather.models.training_data import CHANNELS,SEQUENCE_COLUMNS
from agentweather.models.baseline import OUTPUTS
from agentweather.models.lstm import predict_lstm

CHANNEL_NAMES=(*CHANNELS,'rain_probability')

def rf_shap(bundle,x):
    import shap
    vals=shap.TreeExplainer(bundle['model']).shap_values(x)
    if isinstance(vals,list):vals=np.stack(vals,axis=-1)
    vals=np.asarray(vals)
    nout=24*len(CHANNEL_NAMES)
    if vals.shape!=(len(x),len(feature_columns()),nout):raise ValueError('Unexpected multi-output SHAP dimensions')
    vals=vals.reshape(len(x),len(feature_columns()),24,len(CHANNEL_NAMES))*bundle['target_scale']
    imp=np.abs(vals[:,:,23,:]).mean(axis=0)
    return [dict(model_name='random_forest',method='TreeSHAP mean absolute contribution (pre-clipping)',metric=m,horizon_hours=24,feature=f,importance=float(imp[i,j])) for j,m in enumerate(CHANNEL_NAMES) for i,f in enumerate(feature_columns())]

def lstm_importance(model,meta,x):
    rng=np.random.default_rng(42);base=predict_lstm(model,meta,x)[:,23,:];rows=[]
    for j,c in enumerate(SEQUENCE_COLUMNS):
        perm=x.copy();perm[:,:,j]=x[rng.permutation(len(x)),:,j]
        new=predict_lstm(model,meta,perm)[:,23,:];diff=new-base
        k=OUTPUTS.index('wind_direction_deg');diff[:,k]=(diff[:,k]+180)%360-180
        for k,m in enumerate(OUTPUTS):rows.append(dict(model_name='lstm',method='48-hour channel permutation sensitivity (mean absolute prediction change)',metric=m,horizon_hours=24,feature=c,importance=float(np.abs(diff[:,k]).mean())))
    return rows

def sarimax_coefficients(bundle):
    rows=[]
    for m,info in bundle['channels'].items():
        for k,v in info.get('params',{}).items():
            rows.append(dict(model_name='sarimax',method='Standardized channel coefficient (not SHAP)',metric=m,horizon_hours=0,feature=k,importance=abs(float(v)),coefficient=float(v)))
    return rows

def reference_distributions(x,names):
    """Train-only quantile bin edges and counts for future PSI checks."""
    out={}
    for i,name in enumerate(names):
        v=np.asarray(x[:,i],dtype=float);v=v[np.isfinite(v)]
        if not len(v):continue
        lo,hi=float(v.min()),float(v.max())
        if lo==hi:edges=np.array([lo,max(lo+1e-6, np.nextafter(lo,np.inf))])
        else:edges=np.unique(np.quantile(v,np.linspace(0,1,11)))
        # Interior boundaries plus observed range; explicit out-of-range bins.
        bins=np.r_[-np.inf,edges,np.inf];counts=np.histogram(v,bins=bins)[0]
        out[name]={'edges':edges.tolist(),'counts':counts.tolist(),'n':int(len(v)),'min':lo,'max':hi}
    return out

def generate(paths,data,dest,samples=8):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import keras
    from pathlib import Path
    dest=Path(dest);dest.mkdir(parents=True,exist_ok=True)
    ix=np.flatnonzero(data['masks']['validation']);ix=ix[np.linspace(0,len(ix)-1,min(samples,len(ix)),dtype=int)]
    rows=rf_shap(joblib.load(paths['random_forest']/'model.joblib'),data['x'][ix])
    rows+=sarimax_coefficients(joblib.load(paths['sarimax']/'model.joblib'))
    m=keras.models.load_model(paths['lstm']/'model.keras',compile=False)
    rows+=lstm_importance(m,joblib.load(paths['lstm']/'preprocessing.joblib'),data['seq'][ix])
    frame=pd.DataFrame(rows);frame.to_csv(dest/'model_explanations.csv',index=False)
    for metric,g in frame.loc[frame.model_name.eq('random_forest')].groupby('metric'):
        top=g.nlargest(10,'importance').sort_values('importance');fig,ax=plt.subplots(figsize=(9,5));ax.barh(top.feature,top.importance);ax.set_title(f'Random Forest SHAP | {metric} | +24h');ax.set_xlabel('Mean absolute contribution (raw output units)');fig.tight_layout();fig.savefig(dest/f'shap_{metric}.png',dpi=125);plt.close(fig)
    return len(rows)
