"""Generate private EDA plots and reports, using a headless plotting backend."""
import matplotlib
matplotlib.use('Agg')
from agentweather.config import PROJECT_ROOT, ConfigError, location
from agentweather.data.features import FeatureError
from agentweather.data.eda import run_eda


def main():
    try:
        city, _, _, tz = location()
        report = run_eda(PROJECT_ROOT/'data'/'processed',city=city,timezone_name=tz)
    except (ConfigError, FeatureError) as exc:
        print(f'[FAIL] {exc}')
        return 1
    except Exception as exc:
        print(f'[FAIL] EDA: {type(exc).__name__}. Check cleaned files and dependencies.')
        return 1
    print(f'AgentWeather - exploratory data analysis for {city}')
    print(f'Historical rows: {report["historical_rows"]}; closed live rows: {report["live_complete_rows"]}')
    for name, stats in report['historical'].items():
        print(f'  {name}: valid={stats["valid"]}; missing={stats["missing"]}')
    rate=report['historical_rain_event_fraction']
    print('Historical rain-event frequency: '+(f'{100*rate:.2f}%' if rate is not None else 'Unavailable'))
    print(f'Generated {len(report["figures"])} figures in data/processed/eda/figures')
    print('Saved: data/processed/eda/eda_summary.json')
    print('EDA complete. Archive estimates and live sources are analyzed separately.')
    return 0

if __name__=='__main__':
    raise SystemExit(main())
