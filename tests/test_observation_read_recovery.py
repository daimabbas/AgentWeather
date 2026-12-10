"""Offline tests for the V2 read-only recovery path. No cloud requests."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
from types import SimpleNamespace
import pandas as pd
from agentweather.data import store as s
from scripts import sync_observations as sync
from test_delta_migration import FS
from test_feature_store import raw, CITY


class FlightServerError(Exception):
    pass


class FlightUnavailableError(Exception):
    pass


class FlightUnauthorizedError(Exception):
    pass


class FeatureStoreException(Exception):
    pass


def wrap(inner):
    e = FeatureStoreException('Private message; do not print')
    e.__cause__ = inner
    return e


class FlightReadRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.store = s.FeatureStore(FS(), version=2, feature_factory=SimpleNamespace)
        self.frame = s.prepare_raw('weather_raw', [pd.DataFrame([raw()])], city=CITY)
        self.group = self.store.group('weather_raw')
        self.group.insert(self.frame)
        self.query = Mock()
        self.group.select = Mock(return_value=self.query)
        self.group.get_feature = Mock()
        self.query.filter.return_value = self.query
        self.addCleanup(patch.stopall)
        patch.object(s.time, 'sleep').start()

    def test_projection_only_reads_ids_and_excludes_existing(self):
        self.query.read.return_value = self.frame[['record_id']]
        with patch.object(self.store, 'read') as full:
            ids = self.store.existing_record_ids('weather_raw', self.frame.record_id)
        self.assertEqual(ids, set(self.frame.record_id))
        full.assert_not_called()
        self.group.select.assert_called_once_with(['record_id'])
        self.group.get_feature.return_value.isin.assert_called_once_with(self.frame.record_id.tolist())
        self.assertEqual(self.query.read.call_args.kwargs['read_options']['arrow_flight_config']['timeout'], 60)

    def test_generic_flight_read_error_recovers(self):
        self.query.read.side_effect = [wrap(FlightServerError('secret URL')), self.frame[['record_id']]]
        ids = self.store.existing_record_ids('weather_raw', self.frame.record_id)
        self.assertEqual(ids, set(self.frame.record_id))
        self.assertEqual(self.query.read.call_count, 2)

    def test_persistent_read_error_never_assumes_empty(self):
        self.query.read.side_effect = wrap(FlightServerError('private payload'))
        with self.assertRaisesRegex(s.StoreError, 'no insert attempted') as e:
            self.store.existing_record_ids('weather_raw', self.frame.record_id)
        self.assertNotIn('private payload', str(e.exception))
        self.assertEqual(self.query.read.call_count, 3)

    def test_unauthorized_never_retried(self):
        self.query.read.side_effect = wrap(FlightUnauthorizedError('private payload'))
        with self.assertRaisesRegex(s.StoreError, 'authorization/TLS'):
            self.store.existing_record_ids('weather_raw', self.frame.record_id)
        self.assertEqual(self.query.read.call_count, 1)

    def test_permanent_schema_error_not_retried(self):
        self.query.read.side_effect = wrap(FlightServerError('schema mismatch; private payload'))
        with self.assertRaisesRegex(s.StoreError, 'query/schema/storage error'):
            self.store.existing_record_ids('weather_raw', self.frame.record_id)
        self.assertEqual(self.query.read.call_count, 1)

    def test_full_read_retry(self):
        with patch.object(self.group, 'read', side_effect=[wrap(FlightUnavailableError('private')), self.frame]) as read:
            self.assertTrue(self.store.read('weather_raw').equals(self.frame))
        self.assertEqual(read.call_count, 2)

    def test_empty_projection_requires_schema(self):
        self.query.read.return_value = pd.DataFrame()
        with self.assertRaisesRegex(s.StoreError, 'invalid schema'):
            self.store.existing_record_ids('weather_raw', self.frame.record_id)
        self.query.read.return_value = pd.DataFrame(columns=['record_id'])
        self.assertEqual(self.store.existing_record_ids('weather_raw', self.frame.record_id), set())

    def test_unsupported_projection_falls_back_to_full(self):
        self.group.select.side_effect = NotImplementedError()
        self.assertEqual(self.store.existing_record_ids('weather_raw', self.frame.record_id), set(self.frame.record_id))

    def test_generic_flight_insert_failure_not_replayed(self):
        with patch.object(self.group, 'insert', side_effect=wrap(FlightServerError('private'))) as insert:
            with self.assertRaises(s.StoreError):
                self.store.write('weather_raw', self.frame, normalized=True)
        self.assertEqual(insert.call_count, 1)

    def test_existing_capture_is_not_overwritten_by_sync(self):
        self.query.read.return_value = self.frame[['record_id']]
        with TemporaryDirectory() as root, patch.object(sync, 'PROJECT_ROOT', Path(root)), \
                patch.object(sync.FeatureStore, 'connect', return_value=self.store), \
                patch.object(sync, 'location', return_value=(CITY,0,0,'')), \
                patch.object(sync,'read_csv',side_effect=[pd.DataFrame([raw()]),pd.DataFrame()]), \
                patch.object(sync,'prepare_failures',return_value=pd.DataFrame()), \
                patch.object(self.store, 'write') as write:
            self.assertEqual(sync.main(),0)
            write.assert_not_called()

    def test_sync_lookup_failure_stops_before_write(self):
        self.query.read.side_effect = wrap(FlightServerError('private payload'))
        with TemporaryDirectory() as root, patch.object(sync, 'PROJECT_ROOT', Path(root)), \
                patch.object(sync.FeatureStore, 'connect', return_value=self.store), \
                patch.object(sync, 'location', return_value=(CITY,0,0,'')), \
                patch.object(sync,'read_csv',return_value=pd.DataFrame([raw()])), \
                patch.object(self.store, 'write') as write:
            self.assertEqual(sync.main(),1)
            write.assert_not_called()

if __name__ == '__main__':
    unittest.main()
