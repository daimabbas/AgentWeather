import json
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from types import SimpleNamespace
import pandas as pd
from agentweather.data import store as s
from scripts import cloud_watchdog as w
from test_feature_store import FakeFS, raw, CITY

class Tests(unittest.TestCase):
    def setUp(self):
        self.store=s.FeatureStore(FakeFS(),feature_factory=SimpleNamespace)
        self.frame=s.prepare_raw('weather_raw',[pd.DataFrame([raw()]),pd.DataFrame([raw('open_meteo_era5')])],city=CITY)
    def test_async_write_still_verified(self):
        with patch.dict('os.environ',{'AGENTWEATHER_BOUNDED_WRITES':'1'}):
            result=self.store.write('weather_raw',self.frame,normalized=True,verify=False)
        self.assertEqual(result['uploaded_rows_verified'],2)
        self.assertFalse(self.store.fs.groups['weather_raw'].last_insert['wait'])
        self.assertFalse(self.store.fs.groups['weather_raw'].last_insert['write_options']['wait_for_job'])
    def test_missing_readback_times_out(self):
        with patch.object(self.store,'read',return_value=self.frame.iloc[:0]):
            with self.assertRaisesRegex(s.StoreError,'not verified'):
                self.store.wait_for_readback('weather_raw',self.frame,timeout=0)
    def test_bad_value_fails_not_success(self):
        bad=self.frame.copy();bad.loc[bad.index[0],'temperature_c']=999
        with patch.object(self.store,'read',return_value=bad):
            with self.assertRaisesRegex(s.StoreError,'mismatch'):
                self.store.wait_for_readback('weather_raw',self.frame,timeout=0)
    def test_watchdog_timeout_marks_failed(self):
        with TemporaryDirectory() as tmp,patch.object(w,'PROJECT_ROOT',Path(tmp)),patch.object(w.subprocess,'run',side_effect=subprocess.TimeoutExpired('worker',1)):
            self.assertEqual(w.run_bounded('scripts.run_forecast',seconds=1),1)
            data=json.loads((Path(tmp)/'data/processed/forecast_status.json').read_text())
            self.assertEqual(data['forecast_status'],'failed')
    def test_watchdog_failure_propagates(self):
        with TemporaryDirectory() as tmp,patch.object(w,'PROJECT_ROOT',Path(tmp)),patch.object(w.subprocess,'run',return_value=SimpleNamespace(returncode=1)):
            self.assertEqual(w.run_bounded('scripts.run_forecast',seconds=1),1)
    def test_watchdog_success(self):
        with TemporaryDirectory() as tmp,patch.object(w,'PROJECT_ROOT',Path(tmp)),patch.object(w.subprocess,'run',return_value=SimpleNamespace(returncode=0)) as run:
            self.assertEqual(w.run_bounded('scripts.run_forecast',seconds=1),0)
            self.assertEqual(run.call_args.kwargs['env']['AGENTWEATHER_BOUNDED_WRITES'],'1')
