"""Prioritize slow commits without weakening the verified-ledger contract."""
from unittest import TestCase
from unittest.mock import patch, Mock
from scripts.hourly_parallel_watchdog import hourly_deadline,run_bounded_parallel
from agentweather.data.hourly_parallel import commit_order,COMMIT_COST_HINT,ConcurrentHourlyStore
from test_feature_store import CITY,T
import pandas as pd
import subprocess
import yaml
from pathlib import Path

class StorageScheduleTests(TestCase):
    def test_slowest_known_groups_first(self):
        names=sorted(COMMIT_COST_HINT)
        ranked=commit_order(names)
        self.assertEqual(ranked[:4],['weather_raw','air_quality_raw','agent_decision_log','weather_features'])
        self.assertEqual(set(ranked),set(names))
        def simulated(order,workers):
            lanes=[0]*workers
            for name in order:
                i=lanes.index(min(lanes));lanes[i]+=COMMIT_COST_HINT[name]
            return max(lanes)
        self.assertLess(simulated(ranked,4),simulated(names,3))
        self.assertLess(simulated(ranked,3),simulated(names,3))
    def test_parallel_defaults_and_override(self):
        with patch.dict('os.environ',{},clear=True):
            self.assertEqual(ConcurrentHourlyStore(Mock(version=2,uses_trino=True),CITY,lambda:pd.Timestamp(T)).workers,4)
        with patch.dict('os.environ',{'AGENTWEATHER_PARALLEL_WRITES':'3'}):
            self.assertEqual(ConcurrentHourlyStore(Mock(version=2,uses_trino=True),CITY,lambda:pd.Timestamp(T)).workers,3)
    def test_deadline_default_and_validation(self):
        with patch.dict('os.environ',{},clear=True):self.assertEqual(hourly_deadline(),1800)
        self.assertEqual(hourly_deadline('1200'),1200)
        for value in ('0','2401','NaN'):
            with self.assertRaises(ValueError):hourly_deadline(value)
        with patch.dict('os.environ',{'AGENTWEATHER_HOURLY_DEADLINE_SECONDS':'invalid'}),patch('scripts.hourly_parallel_watchdog.subprocess.Popen') as popen:
            self.assertEqual(run_bounded_parallel('scripts.run_hourly_fast'),1);popen.assert_not_called()
    def test_watchdog_cannot_report_killed_worker_as_success(self):
        proc=Mock(pid=12345)
        proc.wait.side_effect=[subprocess.TimeoutExpired('worker',1),0,0]
        manager=Mock();manager.__enter__=Mock(return_value=proc);manager.__exit__=Mock(return_value=False)
        with patch('scripts.hourly_parallel_watchdog.subprocess.Popen',return_value=manager),patch('scripts.hourly_parallel_watchdog.mark_status') as status,patch('scripts.hourly_parallel_watchdog.os.killpg') as kill:
            self.assertEqual(run_bounded_parallel('scripts.run_hourly_fast',seconds=1),1)
            self.assertEqual(status.call_args.args[0],'failed')
            self.assertEqual(kill.call_count,2)

    def test_workflows_preserve_schedule_and_common_writer_group(self):
        root=Path(__file__).resolve().parents[1]/'.github/workflows'
        hourly=yaml.safe_load((root/'hourly.yml').read_text());training=yaml.safe_load((root/'training.yml').read_text())
        self.assertEqual(hourly[True]['schedule'],[{'cron':'17 * * * *'}])
        self.assertEqual(training[True]['schedule'],[{'cron':'40 0 * * *'}])
        self.assertEqual(hourly['concurrency']['group'],training['concurrency']['group'])
        self.assertGreater(hourly['jobs']['hourly']['timeout-minutes']*60,2400)
