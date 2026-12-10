import unittest
from types import SimpleNamespace
from unittest.mock import Mock
import pandas as pd
from agentweather.data.store import normalize, StoreError
from scripts.maintain_delta_air_quality import maintain, recent_batch

class FlightTimedOutError(Exception):
    pass

class MaintenanceTests(unittest.TestCase):
    def setUp(self):
        stamps = pd.date_range('2026-12-08T00:00:00Z', periods=49, freq='h')
        self.frame = normalize('air_quality_raw', pd.DataFrame({
            'record_id': [f'id{i}' for i in range(49)], 'city':'Karachi',
            'source':'open_meteo_cams_global_recent', 'station_id':'location:24.860700,67.001100',
            'data_kind':'recent_model_estimate_not_observation', 'observed_at':stamps,
            'ingested_at':'2026-12-10T00:20:00Z', 'aqi':92., 'uv_index':1.,
            'aqi_scale':'Open-Meteo US EPA-based AQI',
        }))
        self.fg = SimpleNamespace(version=2, time_travel_format='DELTA', stream=False,
                                  primary_key=['record_id'], delta_optimize=Mock(), delta_checkpoint=Mock(),
                                  read=Mock(return_value=self.frame.copy()), get_feature=Mock(), filter=Mock())
        self.fg.filter.return_value.read.return_value = self.frame.copy()
        self.store = SimpleNamespace(version=2, fs=SimpleNamespace(get_feature_group=Mock(return_value=self.fg)))
    def test_maintenance_checks_all_rows(self):
        self.assertEqual(maintain(self.store)['uploaded_rows_verified'],49)
        self.fg.delta_optimize.assert_called_once_with(max_concurrent_tasks=1)
        self.fg.delta_checkpoint.assert_called_once()
    def test_timeout_before_does_not_prevent_maintenance(self):
        self.fg.read.side_effect = [FlightTimedOutError(), self.frame.copy()]
        self.assertEqual(maintain(self.store)['uploaded_rows_verified'],49)
    def test_no_maintenance_when_unsupported(self):
        self.fg.delta_checkpoint=None
        with self.assertRaisesRegex(StoreError,'does not expose Delta checkpoint'):
            maintain(self.store)
        self.fg.delta_optimize.assert_not_called()
    def test_refuse_v1(self):
        self.store.version=1
        with self.assertRaises(StoreError):maintain(self.store)
        self.store.fs.get_feature_group.assert_not_called()
    def test_mismatch_rejected(self):
        bad=self.frame.copy();bad.loc[0,'aqi']=100.
        self.fg.read.side_effect=[self.frame,bad]
        with self.assertRaisesRegex(StoreError,'readback mismatch'):maintain(self.store)
    def test_filtered_timeout_not_success(self):
        self.fg.filter.return_value.read.side_effect=FlightTimedOutError()
        with self.assertRaises(FlightTimedOutError):maintain(self.store)
    def test_partial_batch_not_accepted(self):
        with self.assertRaises(StoreError):recent_batch(self.frame.head(48),'Karachi')

if __name__=='__main__':unittest.main()
