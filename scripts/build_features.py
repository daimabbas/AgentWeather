"""Run Step 10 feature engineering from project root."""
from agentweather.config import PROJECT_ROOT, ConfigError, location
from agentweather.data.features import FeatureError, run_features


def main():
    try:
        city, _, _, tz = location()
        report = run_features(PROJECT_ROOT/'data'/'processed', city=city, timezone_name=tz)
    except (ConfigError, FeatureError) as exc:
        print(f'[FAIL] {exc}')
        return 1
    except Exception as exc:
        print(f'[FAIL] Feature preparation: {type(exc).__name__}. Check cleaned files and dependencies.')
        return 1
    print(f'AgentWeather - feature engineering for {city}')
    print(f'Generated {report["feature_count"]} model input columns (before later feature selection).')
    for name in ('historical', 'live'):
        r = report[name]
        print(f'{name.upper()}: {r["feature_rows"]} rows; fully populated vectors={r["fully_populated_feature_rows"]}; partial rows excluded={r["partial_rows_excluded"]}')
    for warning in report['warnings']:
        print('[WARN]', warning)
    for name in ('historical_features.csv', 'live_features.csv', 'feature_manifest.json', 'feature_report.json'):
        print('Saved: data/processed/'+name)
    return 0 if report['historical']['fully_populated_feature_rows'] else 1

if __name__ == '__main__':
    raise SystemExit(main())
