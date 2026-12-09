"""Step 9 CLI. Read private CSVs, write cleaned hourly CSVs and quality summary."""
import sys
from agentweather.config import PROJECT_ROOT, ConfigError, location, required
from agentweather.collectors.aqicn import station_feed
from agentweather.collectors.common import CollectorError
from agentweather.data.cleaning import CleaningError, run_cleaning


def main():
    try:
        city, lat, lon, _ = location()
        _, station = station_feed(required('AQICN_STATION_ID'))
        report = run_cleaning(PROJECT_ROOT / 'data' / 'raw', PROJECT_ROOT / 'data' / 'processed', city=city, lat=lat, lon=lon, aqicn_station=station)
    except (ConfigError, CollectorError, CleaningError) as exc:
        print(f'[FAIL] {exc}')
        return 1
    except Exception as exc:
        # Never print arbitrary raw data, credentials or network URLs.
        print(f'[FAIL] Cleaning failed: {type(exc).__name__}. Check CSVs and output permissions.')
        return 1
    print(f'AgentWeather - data cleaning for {city}')
    for name in ('historical', 'live'):
        block = report[name]
        print(f'\n{name.upper()}: {block["hourly_rows"]} hourly rows; weather={block["weather_present_hours"]}, air={block["air_present_hours"]}; partial={block["partial_hours"]}')
        for metric, counts in block['metrics'].items():
            print(f'  {metric}: raw valid={counts["raw_valid_hours"]}, imputed inputs={counts["input_imputed_hours"]}, input missing={counts["input_missing_hours"]}')
    for name, counts in report['sources'].items():
        print(f'\n{name}: duplicates removed={counts["duplicates_removed"]}; bad timestamps={counts["bad_timestamp_rows"]}; invalid values={sum(counts["invalid_values"].values())}')
    for warning in report['warnings']:
        print(f'[WARN] {warning}')
    print('\nSaved: data/processed/historical_clean.csv')
    print('Saved: data/processed/live_clean.csv')
    print('Saved: data/processed/cleaning_report.json')
    required_metrics = ('temperature_c', 'humidity_pct', 'precipitation_mm', 'rain_last_1h_mm', 'wind_speed_ms', 'wind_direction_deg', 'aqi', 'uv_index')
    hist_ok = all(report['historical']['metrics'][m]['raw_valid_hours'] > 0 for m in required_metrics)
    live_ok = report['live']['weather_present_hours'] > 0 and report['live']['air_present_hours'] > 0
    print('Cleaning completed. Review missingness before modelling.' if hist_ok and live_ok else 'Cleaning outputs saved, but some required source data is missing.')
    return 0 if hist_ok and live_ok else 1


if __name__ == '__main__':
    sys.exit(main())
