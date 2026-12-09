"""Step 13: train three candidate families, save reproducible local bundles and predictions."""
import argparse
import json
import os
import platform
from datetime import datetime,timezone
from pathlib import Path
from uuid import uuid4
import importlib.metadata as metadata
import joblib
import pandas as pd
from agentweather.config import PROJECT_ROOT,location
from agentweather.data.store import FeatureStore,StoreError,safe_error,feature_columns
from agentweather.data.cleaning import atomic_write
from agentweather.models.training_data import prepare,prediction_frame,CHANNELS,SEQUENCE_COLUMNS
from agentweather.models.baseline import OUTPUTS
from agentweather.models.sarimax import train_sarimax,predict_sarimax
from agentweather.models.random_forest import train_random_forest,predict_random_forest
from agentweather.models.lstm import train_lstm,predict_lstm


def json_save(path,obj):
    atomic_write(path,lambda f:json.dump(obj,f,indent=2,allow_nan=False))


def train_all(history,root,city,*,trees=40,epochs=15,jobs=2,verbose=2,maxiter=60):
    root=Path(root);folder=root/'data'/'processed';run_id=uuid4().hex
    base=root/'artifacts'/'step13'/run_id
    data=prepare(history,city)
    report=data['report'];eval_mask=~data['masks']['train']
    print('Common forecast origins (identical for all models):',flush=True)
    for name,info in report['splits'].items():print(f'  {name}: {info["origins"]}',flush=True)
    print('  incomplete origins excluded:',report['excluded_incomplete_common_origins'],flush=True)
    versions={'python':platform.python_version()}
    for pkg in ['numpy','pandas','scipy','scikit-learn','statsmodels','keras','tensorflow','torch','joblib']:
        try:versions[pkg]=metadata.version(pkg)
        except metadata.PackageNotFoundError:pass
    common=dict(run_id=run_id,city=city,created_at=datetime.now(timezone.utc).isoformat(),feature_columns=feature_columns(),sequence_columns=list(SEQUENCE_COLUMNS),channels=list(CHANNELS),outputs=list(OUTPUTS),horizons=24,source_pair=['open_meteo_era5','open_meteo_cams_global'],source_limitation='Training on modeled estimates; skill against live station observations is not established.',split_report=report,versions=versions)
    paths={};frames=[prediction_frame(data,'naive_24h',data['baseline'][eval_mask])]
    print('\n[1/3] Training SARIMAX...',flush=True)
    sar=train_sarimax(data,maxiter=maxiter)
    p=predict_sarimax(sar,data['history'],data['indices'][eval_mask]);frames.append(prediction_frame(data,'sarimax',p))
    dest=base/'sarimax';dest.mkdir(parents=True,exist_ok=True);joblib.dump(sar,dest/'model.joblib')
    convergence={m:r['converged'] for m,r in sar['channels'].items()}
    json_save(dest/'metadata.json',{**common,'model_name':'sarimax','order':sar['order'],'daily_fourier_harmonics':sar['daily_fourier_harmonics'],'convergence':convergence,'rain_probability_method':'Gaussian predictive distribution of precipitation; approximate probability.'});paths['sarimax']=str(dest.relative_to(root).as_posix())
    if not all(convergence.values()):print('[WARN] SARIMAX convergence warning for: '+', '.join(k for k,v in convergence.items() if not v),flush=True)
    print('[PASS] SARIMAX saved.',flush=True)
    print('\n[2/3] Training Random Forest...',flush=True)
    rf=train_random_forest(data,trees=trees,jobs=jobs)
    p=predict_random_forest(rf,data['x'][eval_mask]);frames.append(prediction_frame(data,'random_forest',p))
    dest=base/'random_forest';dest.mkdir(parents=True,exist_ok=True);joblib.dump(rf,dest/'model.joblib',compress=3)
    json_save(dest/'metadata.json',{**common,'model_name':'random_forest','n_estimators':trees,'max_depth':10,'min_samples_leaf':4,'max_features':0.30});paths['random_forest']=str(dest.relative_to(root).as_posix())
    print('[PASS] Random Forest saved.',flush=True)
    print('\n[3/3] Training LSTM...',flush=True)
    model,lstm_meta=train_lstm(data,epochs=epochs,verbose=verbose)
    p=predict_lstm(model,lstm_meta,data['seq'][eval_mask]);frames.append(prediction_frame(data,'lstm',p))
    dest=base/'lstm';dest.mkdir(parents=True,exist_ok=True);model.save(dest/'model.keras');joblib.dump(lstm_meta,dest/'preprocessing.joblib')
    json_save(dest/'metadata.json',{**common,'model_name':'lstm','lookback_hours':48,'backend':lstm_meta['backend'],'epochs_completed':len(lstm_meta['history']['loss']),'training_history':lstm_meta['history']});paths['lstm']=str(dest.relative_to(root).as_posix())
    print('[PASS] LSTM saved.',flush=True)
    predictions=pd.concat(frames,ignore_index=True)
    # Versioned outputs prevent a failed rerun from masquerading as a successful run.
    # A latest manifest is published only after all models and predictions are saved.
    pred_path=base/'model_predictions.csv'
    atomic_write(pred_path,lambda f:predictions.to_csv(f,index=False))
    manifest={**common,'model_paths':paths,'prediction_path':str(pred_path.relative_to(root).as_posix()),'prediction_rows':len(predictions),'candidate_count':3,'trees':trees,'epochs_requested':epochs,'status':'trained_not_selected','selection_note':'Step 14 evaluates common validation origins, compares naive baseline, selects champions, and registers models. Test scores must not influence selection.'}
    atomic_write(folder/'model_predictions.csv',lambda f:predictions.to_csv(f,index=False))
    json_save(folder/'model_training_manifest.json',manifest)
    print(f'\n[PASS] All 3 candidate families trained; {len(predictions):,} prediction rows including baseline.',flush=True)
    print('Saved: data/processed/model_predictions.csv',flush=True)
    print('Saved: data/processed/model_training_manifest.json',flush=True)
    print('Model bundles: '+str(base.relative_to(root)),flush=True)
    return manifest


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--local-only',action='store_true',help='Use Step 10 local historical features instead of Hopsworks.')
    parser.add_argument('--trees',type=int,default=40);parser.add_argument('--epochs',type=int,default=15);parser.add_argument('--jobs',type=int,default=2)
    parser.add_argument('--quick',action='store_true',help='Smoke test: 8 trees, 2 epochs. Not recommended for final model selection.')
    args=parser.parse_args(argv)
    if min(args.trees,args.epochs,args.jobs)<1:parser.error('trees, epochs and jobs must be positive.')
    os.environ.setdefault('KERAS_BACKEND','tensorflow');os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
    # Fail before expensive models if the local deep-learning installation is missing.
    try:
        import keras
        print('AgentWeather - candidate training; Keras backend:',keras.backend.backend(),flush=True)
    except Exception as exc:
        print('[FAIL] Keras/TensorFlow could not load: '+type(exc).__name__+'. Verify TensorFlow in .venv.');return 1
    try:
        city,*_=location();root=Path(PROJECT_ROOT)
        if args.local_only: history=pd.read_csv(root/'data'/'processed'/'historical_features.csv')
        else:
            print('Reading historical features from Hopsworks...',flush=True)
            history=FeatureStore.connect().read_training_data(city)
        train_all(history,root,city,trees=8 if args.quick else args.trees,epochs=2 if args.quick else args.epochs,jobs=args.jobs,maxiter=25 if args.quick else 60)
        if args.quick:print('[QUICK RUN] Train again without --quick before final selection.')
        print('Step 13 complete. Evaluate and register candidates in Step 14.')
        return 0
    except Exception as exc:
        print('[FAIL] '+safe_error(exc),flush=True)
        print('No new successful-run manifest was published if training did not finish.',flush=True)
        return 1

if __name__=='__main__':raise SystemExit(main())
