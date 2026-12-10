"""Offline tests for Delta V2 disconnect recovery; no network calls."""
import http.client
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import requests
from urllib3.exceptions import ProtocolError

from agentweather.data import store as s
from test_delta_migration import FS
from test_feature_store import raw, CITY


def disconnected():
    return requests.exceptions.ConnectionError(
        ProtocolError('secret endpoint', http.client.RemoteDisconnected('secret URL'))
    )


class DeltaTransportTests(unittest.TestCase):
    def setUp(self):
        self.fs = FS()
        self.store = s.FeatureStore(self.fs, version=2, feature_factory=SimpleNamespace)
        self.frame = s.prepare_raw('weather_raw', [pd.DataFrame([raw()]), pd.DataFrame([raw('open_meteo_era5')])], city=CITY)
        self.group = self.store.group('weather_raw')
        self.group.id = 1
        self.fs.groups['weather_raw', 2] = self.group
        self.group.data = self.frame.iloc[:0].copy()
        self.sleep = patch.object(s.time, 'sleep').start()
        self.addCleanup(patch.stopall)

    def test_disconnect_types_recognized(self):
        self.assertTrue(s.delta_transport_error(disconnected()))
        self.assertTrue(s.delta_transport_error(requests.exceptions.ReadTimeout('private URL')))
        self.assertFalse(s.delta_transport_error(requests.exceptions.SSLError('certificate')))
        self.assertFalse(s.delta_transport_error(requests.exceptions.ProxyError('proxy')))
        self.assertFalse(s.delta_transport_error(s.StoreError('schema mismatch')))
        response = requests.Response(); response.status_code = 403
        self.assertFalse(s.delta_transport_error(requests.exceptions.HTTPError('forbidden', response=response)))
        response = requests.Response(); response.status_code = 503
        self.assertTrue(s.delta_transport_error(requests.exceptions.HTTPError('unavailable', response=response)))

    def test_insert_disconnect_before_commit(self):
        original = self.group.insert
        def fail_first(frame, **kwargs):
            if insert.call_count == 1:
                raise disconnected()
            return original(frame, **kwargs)
        with patch.object(self.group, 'insert', side_effect=fail_first) as insert:
            result = self.store.write('weather_raw', self.frame, normalized=True)
        self.assertEqual(result['uploaded_rows_verified'], 2)
        self.assertEqual(insert.call_count, 2)
        self.assertTrue(insert.call_args_list[0].args[0].equals(insert.call_args_list[1].args[0]))

    def test_insert_disconnect_after_commit_no_replay(self):
        original = self.group.insert
        def commit_then_disconnect(frame, **kwargs):
            original(frame, **kwargs)
            raise disconnected()
        with patch.object(self.group, 'insert', side_effect=commit_then_disconnect) as insert:
            result = self.store.write('weather_raw', self.frame, normalized=True)
        self.assertEqual(result['uploaded_rows_verified'], 2)
        self.assertEqual(insert.call_count, 1)

    def test_partial_commit_retries_missing_only(self):
        original = self.group.insert
        def partial(frame, **kwargs):
            if insert.call_count == 1:
                original(frame.head(1), **kwargs)
                raise disconnected()
            return original(frame, **kwargs)
        with patch.object(self.group, 'insert', side_effect=partial) as insert:
            result = self.store.write('weather_raw', self.frame, normalized=True)
        self.assertEqual(result['uploaded_rows_verified'], 2)
        self.assertEqual(insert.call_count, 2)
        self.assertEqual(insert.call_args_list[1].args[0].record_id.tolist(), self.frame.record_id.iloc[1:].tolist())

    def test_read_disconnect_does_not_reinsert(self):
        original = self.group.read
        def flaky_read(**kwargs):
            if read.call_count == 1:
                raise disconnected()
            return original(**kwargs)
        with patch.object(self.group, 'read', side_effect=flaky_read) as read, patch.object(self.group, 'insert', wraps=self.group.insert) as insert:
            result = self.store.write('weather_raw', self.frame, normalized=True)
        self.assertEqual(result['uploaded_rows_verified'], 2)
        self.assertEqual(read.call_count, 2)
        self.assertEqual(insert.call_count, 1)

    def test_metadata_disconnect_retries(self):
        original = self.store.group
        def flaky_metadata(name):
            if meta.call_count == 1:
                raise disconnected()
            return original(name)
        with patch.object(self.store, 'group', side_effect=flaky_metadata) as meta:
            result = self.store.write('weather_raw', self.frame, normalized=True)
        self.assertEqual(result['uploaded_rows_verified'], 2)
        self.assertEqual(meta.call_count, 2)

    def test_unknown_outcome_no_blind_replay(self):
        with patch.object(self.group, 'insert', side_effect=disconnected()) as insert, patch.object(self.group, 'read', side_effect=disconnected()) as read:
            with self.assertRaisesRegex(s.StoreError, 'no blind resubmit'):
                self.store.write('weather_raw', self.frame, normalized=True)
        self.assertEqual(insert.call_count, 1)
        self.assertEqual(read.call_count, 3)

    def test_conflicting_value_no_replay(self):
        bad = self.frame.head(1).copy(); bad['temperature_c'] = 999.
        self.group.data = bad
        with patch.object(self.group, 'insert', side_effect=disconnected()) as insert:
            with self.assertRaisesRegex(s.StoreError, 'readback mismatch'):
                self.store.write('weather_raw', self.frame, normalized=True)
        self.assertEqual(insert.call_count, 1)
        self.assertEqual(self.group.data.temperature_c.iloc[0], 999.)

    def test_retries_exhausted(self):
        with patch.object(self.group, 'insert', side_effect=disconnected()) as insert:
            with self.assertRaisesRegex(s.StoreError, 'retries exhausted'):
                self.store.write('weather_raw', self.frame, normalized=True)
        self.assertEqual(insert.call_count, 3)

    def test_successful_insert_missing_ids_reread_only(self):
        with patch.object(self.group, 'insert', return_value=None) as insert:
            with self.assertRaisesRegex(s.StoreError, 'IDs still missing'):
                self.store.write('weather_raw', self.frame, normalized=True)
        self.assertEqual(insert.call_count, 1)

    def test_auth_error_no_retry(self):
        response = requests.Response(); response.status_code = 403
        with patch.object(self.group, 'insert', side_effect=requests.exceptions.HTTPError('secret data', response=response)) as insert:
            with self.assertRaisesRegex(s.StoreError, 'HTTP 403') as ctx:
                self.store.write('weather_raw', self.frame, normalized=True)
        self.assertEqual(insert.call_count, 1)
        self.assertNotIn('secret data', str(ctx.exception))


if __name__ == '__main__':
    unittest.main()
