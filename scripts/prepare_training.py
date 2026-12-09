"""Read feature history, build targets and partitions, evaluate baseline, save results."""
import argparse
import json
from datetime import datetime,timezone
from uuid import uuid4
from pathlib import Path
import pandas as pd
from agentweather.config import PROJECT_ROOT,location
from agentweather.data.cleaning import atomic_write
from agentweather.data.store import FeatureStore, StoreError, safe_error, stable_id
from agentweather.data.targets import validate_history, make_targets, partition
from agentweather.models.baseline import predict_baseline,evaluate_baseline


def run(history,folder,city):
    history=validate_history(history,city)
    targets=make_targets(history)
    partitions,report=partition(history)
    predictions=predict_baseline(history,targets,partitions)
    scores=evaluate_baseline(predictions)
    report.update(city=city,historical_rows=len(history),target_rows=len(targets),
                  target_nonmissing={c:int(targets[c].notna().sum()) for c in targets if c.startswith('target_')},
                  baseline_note='Same valid hour on prior day; horizon 0 in scores means pooled horizons 1-24; rain event persistence is 0/1 probability. Wind regression scores use unit vectors.',
                  source_note='ERA5/CAMS model estimates; not verified station forecasting skill.')
    for name,frame in [('weather_targets.csv',targets),('training_features.csv',partitions),('baseline_predictions.csv',predictions),('baseline_metrics.csv',scores)]:
        atomic_write(folder/name,lambda f:frame.to_csv(f,index=False))
    atomic_write(folder/'split_manifest.json',lambda f:json.dump(report,f,indent=2,allow_nan=False))
    return targets,scores,report


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--local-only',action='store_true',help='Use local Step 10 CSV; no cloud reads/writes.')
    args=parser.parse_args(argv)
    try:
        city,*_=location();folder=Path(PROJECT_ROOT)/'data'/'processed'
        print('AgentWeather - targets, chronological splits and naive baseline',flush=True)
        store=None
        if args.local_only:
            history=pd.read_csv(folder/'historical_features.csv')
        else:
            print('Reading historical features from Hopsworks...',flush=True)
            store=FeatureStore.connect();history=store.read_training_data(city)
        targets,scores,report=run(history,folder,city)
        print(f'Historical hours: {report["historical_rows"]}; target rows: {len(targets)}',flush=True)
        print(f'Reserved final hours: 24; purged boundary origins: {report["purged_origins"]}',flush=True)
        for name,info in report['splits'].items(): print(f'{name}: {info["origins"]} origins',flush=True)
        print('\nPrevious-day baseline (pooled 24 horizons):')
        print(scores.loc[scores.horizon_hours.eq(0),['split','metric','rmse','mae','r2','brier','angular_mae','sample_count']].round(4).to_string(index=False),flush=True)
        if store:
            print('\nUploading and verifying weather_targets...',flush=True)
            result=store.write('weather_targets',targets)
            print(f'[PASS] Target rows verified: {result["uploaded_rows_verified"]}',flush=True)
            now=datetime.now(timezone.utc);rid=uuid4().hex
            records=[]
            for row in scores.to_dict('records'):
                info=report['splits'][row['split']]
                records.append({**row,'record_id':stable_id('baseline',rid,row['split'],row['metric'],row['horizon_hours']),
                                'city':city,'run_id':rid,'status':'evaluated','model_version':'1','logged_at':now,
                                'period_start':info['start'],'period_end':info['end'],'selected':'reference_only'})
            result=store.write_agent_logs('model_evaluation',records)
            print(f'[PASS] Baseline score records verified: {result["uploaded_rows_verified"]}',flush=True)
        else: print('[LOCAL ONLY] No cloud reads or writes.')
        print('Saved 5 files in data/processed. Step 12 preparation completed.')
        return 0
    except Exception as exc:
        print('[FAIL] '+safe_error(exc));return 1

if __name__=='__main__': raise SystemExit(main())
