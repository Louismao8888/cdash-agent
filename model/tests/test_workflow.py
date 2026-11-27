import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from performance_model import PeltConfig,pelt_chgpts,flag_series
from performance_model.labeling import level_duration
from performance_model.workflow import propose_candidates,validate_reference
from performance_model.cli import main

class WorkflowTests(unittest.TestCase):
    def frame(self):
        return pd.DataFrame(dict(series_id=1,case='test_vel_cpu_np4',timer='Total Fill Time',
            date=pd.date_range('2020-01-01',periods=90),value=np.r_[np.ones(30),np.full(30,1.2),np.full(30,.9)]))
    def test_boundaries_and_directions(self):
        data=self.frame();events=flag_series(data)
        self.assertEqual([e['boundary_index'] for e in events],[30,60])
        self.assertEqual([e['direction'] for e in events],['slower','faster'])
        self.assertAlmostEqual(events[0]['change_percent'],20)
        self.assertEqual(events[0]['mode'],'offline')
        self.assertNotIn('alarm_time',events[0])
        json.dumps(events,allow_nan=False)
    def test_short_and_invalid_inputs(self):
        self.assertEqual(pelt_chgpts(np.ones(5)),[0])
        self.assertEqual(flag_series(self.frame().iloc[:5]),[])
        for y in [np.array([np.nan]),np.ones((2,2))]:
            with self.assertRaises(ValueError):pelt_chgpts(y)
        with self.assertRaises(ValueError):PeltConfig(c=0)
        with self.assertRaises(ValueError):PeltConfig(model='unknown')
        bad=self.frame();bad.loc[2,'value']=0
        with self.assertRaises(ValueError):flag_series(bad)
        with self.assertRaises(ValueError):flag_series(self.frame().iloc[::-1])
        bad=self.frame();bad.loc[2,'case']='other'
        with self.assertRaises(ValueError):flag_series(bad)
    def test_corrected_duration_and_proposals(self):
        for duration in [5,9,10,11,12]:
            y=np.r_[np.zeros(20),np.ones(duration),np.zeros(20)]
            self.assertEqual(level_duration(y,20,0,1),(duration,False))
        points=propose_candidates(self.frame(),extra_indices=[29,30])
        self.assertIn(29,points);self.assertEqual(points.count(30),1)
    def test_cli_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);inp=root/'observations.csv';cfg=root/'pelt.json';out=root/'events.jsonl'
            self.frame().to_csv(inp,index=False);cfg.write_text(json.dumps(dict(model='l1',c=1.,min_size=7,sigma_floor=.001)))
            args=['flag-performance-changes','--input',str(inp),'--config',str(cfg),'--output',str(out)]
            with patch('sys.argv',args):main()
            events=[json.loads(line) for line in out.read_text().splitlines()]
            self.assertEqual(len(events),2)
            with patch('sys.argv',args),self.assertRaises(SystemExit):main()
            args[-1]=str(inp);args.append('--overwrite')
            with patch('sys.argv',args),self.assertRaises(SystemExit):main()
if __name__=='__main__':unittest.main()
