import csv
import json
import tempfile
import unittest
from pathlib import Path
from scripts.finalize_project import report,public_url,number,table_scores

class FinalReportTests(unittest.TestCase):
    def test_no_data_is_not_success(self):
        with tempfile.TemporaryDirectory() as d:
            text=report(Path(d))
            self.assertIn('No valid local evaluation results found',text)
            self.assertIn('Fresh forecast at inspection: not verified',text)
            self.assertIn('Local training manifest: not verified',text)
    def test_real_aggregate(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'data'/'processed';p.mkdir(parents=True)
            (p/'cleaning_report.json').write_text(json.dumps({'historical':{'hourly_rows':4320}}))
            (p/'model_evaluation.csv').write_text('metric,model_name,split,horizon_hours,rmse,mae,r2,brier,angular_mae,sample_count\ntemperature_c,random_forest,test,0,1.23,0.8,0.9,,,100\n')
            text=report(Path(d),{'status':'read_completed','fresh':False,'verified_forecast_rows':192})
            self.assertIn('4,320',text);self.assertIn('1.23',text);self.assertIn('Fresh forecast at inspection: no',text)
    def test_private_fields_not_published(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertNotIn('PRIVATE_TOKEN',report(Path(d),{'status':'read_completed','prompt':'PRIVATE_TOKEN'}))
    def test_dashboard_url_validation(self):
        self.assertEqual(public_url('https://weather.streamlit.app'),'https://weather.streamlit.app')
        for bad in ('http://localhost:8501','https://user:pass@weather.streamlit.app','https://weather.streamlit.app?key=private','https://weather.streamlit.app/a b'):
            with self.assertRaises(ValueError):public_url(bad)
    def test_number_zero_and_missing(self):
        self.assertEqual(number(0),'0');self.assertEqual(number(100),'100');self.assertEqual(number(float('nan')),'N/A')

if __name__=='__main__':unittest.main()
