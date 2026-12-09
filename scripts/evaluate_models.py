"""Step 14: evaluate, explain, register and conditionally activate candidate models."""
import argparse
import json
import os
from datetime import datetime,timezone
from pathlib import Path
from uuid import uuid4
import joblib
import numpy as np
import pandas as pd
from agentweather.config import PROJECT_ROOT,location
from agentweather.data.cleaning import atomic_write
from agentweather.data.store import StoreError,safe_error,stable_id,feature_columns
from agentweather.models.baseline import OUTPUTS,score
from agentweather.models.training_data import prepare,prediction_frame
from agentweather.models.evaluate import FAMILIES,KEYS,primary,validate_predictions,evaluate,choose_initial,comparison_window,should_promote
from agentweather.models.registry import PREFIX,ACTIVE,connect_registry,latest_champions,register,download_model
from agentweather.models.explain import generate,reference_distributions


def save_json(path,obj):
    atomic_write(path,lambda f:json.dump(obj,f,indent=2,allow_nan=False))


def canonical_baseline(frame):
    """Normalize key dtypes, not their values, before comparing CSV and cloud data."""
    f=frame.copy()
    for c in ('timestamp_utc','valid_at'):
        f[c]=pd.to_datetime(f[c],utc=True,errors='raise').astype('datetime64[ns, UTC]')
    for c in ('split','metric'):
        f[c]=f[c].astype(object)
    f['horizon_hours']=f['horizon_hours'].astype('int64')
    return f.set_index(KEYS).sort_index()


def compare_baselines(expected,actual):
    expected=canonical_baseline(expected)
    actual=canonical_baseline(actual)
    if not expected.index.equals(actual.index):
        missing=len(expected.index.difference(actual.index))
        extra=len(actual.index.difference(expected.index))
        raise StoreError(f'Training forecast keys differ: expected={len(expected)}, saved={len(actual)}, missing={missing}, extra={extra}. Rerun scripts.train using the same cloud source, then evaluate without updating data.')
    # Keep the original tolerance and compare all labels and persistence predictions.
    for c in ('actual','prediction'):
        a=expected[c].to_numpy(dtype=float);b=actual[c].to_numpy(dtype=float)
        equal=np.isclose(a,b,rtol=1e-7,atol=1e-8)
        if not equal.all():
            raise StoreError(f'Training baseline {c} values differ: {int((~equal).sum())} rows. Rerun scripts.train using the same cloud source, then evaluate without updating data.')


def load_predictions(path,manifest,data):
    p=validate_predictions(pd.read_csv(path))
    expected=prediction_frame(data,'naive_24h',data['baseline'][~data['masks']['train']])
    actual=p.loc[p.model_name.eq('naive_24h')]
    compare_baselines(expected,actual)
    if len(p)!=manifest['prediction_rows']:raise StoreError('Prediction count differs from training manifest.')
    print('[PASS] Saved forecast keys, actual values and naive baseline match current data.',flush=True)
    return p


def predict_registered(registry,entry,data):
    family=entry['model_name'];mask=~data['masks']['train']
    if family=='naive_24h':return data['baseline'][mask]
    path=download_model(registry,entry['registry_name'],entry['model_version'])
    if family=='random_forest':
        from agentweather.models.random_forest import predict_random_forest
        return predict_random_forest(joblib.load(path/'model.joblib'),data['x'][mask])
    if family=='sarimax':
        from agentweather.models.sarimax import predict_sarimax
        return predict_sarimax(joblib.load(path/'model.joblib'),data['history'],data['indices'][mask])
    if family=='lstm':
        import keras
        from agentweather.models.lstm import predict_lstm
        return predict_lstm(keras.models.load_model(path/'model.keras',compile=False),joblib.load(path/'preprocessing.joblib'),data['seq'][mask])
    raise StoreError('Unknown registered model family.')


def choose_with_incumbents(p,previous,registry,data,new_refs,initial,inner_validation):
    if not previous:
        return {m:{**new_refs[v['model_name']],**v,'decision':'initial_validation_selection'} for m,v in initial.items()},[]
    fresh=comparison_window(p,previous)
    if fresh.empty:
        return {m:{**v,'decision':'retained_no_fresh_validation_window'} for m,v in previous['champions'].items()},[]
    cache={};out={};comparisons=[]
    for m in OUTPUTS:
        old=previous['champions'][m];family=old['model_name'];identity=(family,old['model_version'])
        if identity not in cache:
            cache[identity]=prediction_frame(data,'incumbent',predict_registered(registry,old,data))
        subset=fresh.loc[fresh.metric.eq(m)]
        oldp=cache[identity];oldp=oldp.loc[oldp.metric.eq(m)&oldp.split.eq('validation')&oldp.timestamp_utc.isin(subset.timestamp_utc)]
        key=primary(m);old_score=score(m,oldp.actual,oldp.prediction)[key]
        choices=[]
        for name,g in subset.groupby('model_name'):
            # Earlier Step 13 LSTM tuned on the outer validation set; do not
            # use that same window for an incumbent replacement with that bundle.
            if name=='lstm' and not inner_validation:continue
            value=score(m,g.actual,g.prediction)[key];choices.append((float(value),name))
        value,name=min(choices,key=lambda x:(x[0],x[1]!='naive_24h',x[1]))
        promote=should_promote(value,old_score)
        out[m]=({**new_refs[name],'model_name':name,'primary_score':key,'validation_score':value,'decision':'promoted_fresh_validation'} if promote else {**old,'primary_score':key,'validation_score':float(old_score),'decision':'retained_incumbent_better_or_equal'})
        comparisons.append(dict(metric=m,score_name=key,incumbent=family,incumbent_version=old['model_version'],incumbent_score=float(old_score),challenger=name,challenger_score=value,promoted=bool(promote),origins=int(subset.timestamp_utc.nunique()),period_start=subset.timestamp_utc.min().isoformat(),period_end=subset.valid_at.max().isoformat()))
    return out,comparisons


def selection_cutoff(predictions,previous,comparisons):
    """Advance the comparison watermark only after an actual selection review.

    If daily candidate-only runs advanced it to their newer test end, their
    next validation split would always lag behind and promotion would starve.
    The initial test remains excluded; later daily candidate metrics are
    diagnostic, not used to make promotion decisions without a fresh window.
    """
    latest=predictions.valid_at.max()
    if previous:
        old=pd.Timestamp(previous['last_evaluated_target'])
        return (max(old,latest) if comparisons else old).isoformat()
    return latest.isoformat()


def cloud_metrics(scores,manifest,refs,champions):
    now=datetime.now(timezone.utc).isoformat();rows=[]
    for r in scores.to_dict('records'):
        model=r['model_name'];ref=refs[model];selected=champions[r['metric']]
        rows.append({**r,'record_id':stable_id('step14',manifest['run_id'],model,r['split'],r['metric'],r['horizon_hours']),'run_id':manifest['run_id'],'city':manifest['city'],'status':'evaluated','logged_at':now,'model_version':str(ref['model_version']),'selected':'yes' if selected['model_name']==model and selected['model_version']==ref['model_version'] else 'no'})
    return pd.DataFrame(rows)


def run(root,city,store=None,registry=None,samples=8):
    root=Path(root);folder=root/'data'/'processed';manifest=json.loads((folder/'model_training_manifest.json').read_text(encoding='utf-8'))
    if manifest['city']!=city or manifest['status']!='trained_not_selected':raise StoreError('Invalid training manifest. Run Step 13.')
    paths={k:root/v for k,v in manifest['model_paths'].items()}
    if set(paths)!=set(FAMILIES)-{'naive_24h'}:raise StoreError('All three trained model bundles are required.')
    for m,path in paths.items():
        meta=json.loads((path/'metadata.json').read_text(encoding='utf-8'))
        if meta['run_id']!=manifest['run_id'] or meta['model_name']!=m:raise StoreError('Model bundle does not match the training run.')
    hist=store.read_training_data(city) if store is not None else pd.read_csv(folder/'historical_features.csv')
    data=prepare(hist,city)
    p=load_predictions(root/manifest['prediction_path'],manifest,data)
    scores=evaluate(p);initial=choose_initial(scores)
    dest=root/'artifacts'/'step14'/manifest['run_id'];dest.mkdir(parents=True,exist_ok=True)
    previous=latest_champions(registry) if registry is not None else None
    if previous and previous['city']!=city:raise StoreError('Active registry manifest belongs to another city.')
    if previous and previous['run_id']==manifest['run_id']:
        save_json(folder/'champion_manifest.json',previous)
        print('[PASS] This training run is already published; existing champion versions retained.',flush=True)
        return previous
    print('Generating SHAP and other model explanations...',flush=True)
    count=generate(paths,data,dest/'explanations',samples=samples)
    reference=reference_distributions(data['x'][data['masks']['train']],feature_columns())
    save_json(dest/'reference_distributions.json',reference)
    atomic_write(folder/'model_evaluation.csv',lambda f:scores.to_csv(f,index=False))
    # Baseline is a real persistence algorithm; its bundle contains metadata, no weights.
    baseline=dest/'naive_24h';baseline.mkdir(exist_ok=True)
    save_json(baseline/'metadata.json',{'model_name':'naive_24h','run_id':manifest['run_id'],'method':'Previous-day persistence; rain event indicator from previous-day precipitation.','outputs':list(OUTPUTS),'horizons':24,'source_pair':manifest['source_pair']})
    paths['naive_24h']=baseline
    explanation_frame=pd.read_csv(dest/'explanations'/'model_explanations.csv')
    for family,path in paths.items():
        save_json(path/'reference_distributions.json',reference)
        explanation_frame.loc[explanation_frame.model_name.eq(family)].to_csv(path/'model_explanations.csv',index=False)
        if family=='random_forest':
            import shutil
            for png in (dest/'explanations').glob('shap_*.png'):shutil.copy2(png,path/png.name)
    # The registry version identifies the model-specific explanation bundle.
    inner_validation=joblib.load(paths['lstm']/'preprocessing.joblib').get('early_stop_scope')=='inner_train'
    refs={m:{'model_name':m,'registry_name':PREFIX+m,'model_version':0,'training_run_id':manifest['run_id'],'local_path':str(paths[m].relative_to(root).as_posix())} for m in FAMILIES}
    if registry is not None:
        print('Registering four versioned bundles (including baseline)...',flush=True)
        for m in FAMILIES:
            vals=scores.loc[scores.model_name.eq(m)&scores.split.eq('validation')&scores.horizon_hours.eq(0)]
            metrics={r.metric+'_'+primary(r.metric):float(getattr(r,primary(r.metric))) for r in vals.itertuples()}
            refs[m]['model_version']=register(registry,PREFIX+m,paths[m],manifest['run_id'],metrics)
            print(f'  [PASS] {PREFIX+m} v{refs[m]["model_version"]}',flush=True)
    champions,comparisons=choose_with_incumbents(p,previous,registry,data,refs,initial,inner_validation)
    # Existing LSTM used the full validation set for early stopping. Test remains
    # untouched by selection; initial validation is a tuning/selection set.
    active={'city':city,'run_id':manifest['run_id'],'created_at':datetime.now(timezone.utc).isoformat(),'champions':champions,'source_pair':manifest['source_pair'],'last_evaluated_target':selection_cutoff(p,previous,comparisons),'last_candidate_evaluated_target':p.valid_at.max().isoformat(),'selection_rule':'Validation only: RMSE, Brier score, or angular MAE. Subsequent promotions require a common validation window after the previous selection cycle cutoff and lower error; candidate-only evaluation does not advance that cutoff.','lstm_outer_validation_used_for_early_stopping':not inner_validation,'comparisons':comparisons,'status':'local_preview' if registry is None else 'registered','source_limitation':manifest['source_limitation']}
    save_json(dest/'champion_manifest.json',active)
    if store is not None:
        result=store.write('model_evaluation',cloud_metrics(scores,manifest,refs,champions));print('Cloud evaluation readback:',result,flush=True)
        # Publish active manifest only after all candidate uploads and scores succeed.
        activation=dest/'activation';activation.mkdir(exist_ok=True)
        save_json(activation/'champion_manifest.json',active)
        import shutil
        shutil.copy2(folder/'model_evaluation.csv',activation/'model_evaluation.csv')
        shutil.copytree(dest/'explanations',activation/'explanations',dirs_exist_ok=True)
        save_json(activation/'reference_distributions.json',reference)
        version=register(registry,ACTIVE,activation,manifest['run_id'])
        print(f'[PASS] Active selection manifest: {ACTIVE} v{version}',flush=True)
    save_json(folder/'champion_manifest.json',active)
    print('\nSelected model per metric:',flush=True)
    for metric,entry in champions.items():print(f'  {metric}: {entry["model_name"]} v{entry["model_version"]} ({entry["decision"]})',flush=True)
    print(f'Explanation records: {count}; evaluation rows: {len(scores)}',flush=True)
    print('Saved: data/processed/model_evaluation.csv and champion_manifest.json',flush=True)
    print('Explanations: '+str((dest/'explanations').relative_to(root)),flush=True)
    return active


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--local-only',action='store_true',help='Evaluate and explain locally; no registry writes.');parser.add_argument('--samples',type=int,default=8,help='Number of held-out origins used for explanations.')
    args=parser.parse_args(argv)
    if not 2<=args.samples<=64:parser.error('samples must be 2..64')
    os.environ.setdefault('KERAS_BACKEND','tensorflow');os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
    try:
        city,*_=location();store,registry=(None,None) if args.local_only else connect_registry()
        run(PROJECT_ROOT,city,store,registry,args.samples)
        print('[PASS] Step 14 '+('local preview only; run again without --local-only for registration.' if args.local_only else 'evaluation and registry complete.'));return 0
    except Exception as exc:
        print('[FAIL] '+safe_error(exc));return 1

if __name__=='__main__':raise SystemExit(main())
