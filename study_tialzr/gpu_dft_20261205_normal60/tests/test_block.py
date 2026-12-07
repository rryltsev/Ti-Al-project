"""Regression checks for the 60-hour block. Runs without Slurm, MPI or VASP."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

run_dir = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(run_dir))
sys.path.append(str(run_dir.parent/"gpu_dft_20261204"))
import progress
import worker


class BlockTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.rows = []
        for name in ("control","fail1","fail2","fail3","last"):
            case = self.root/"cases"/name
            case.mkdir(parents=True)
            for filename in worker.FILES:
                (case/filename).write_text("fixture")
            row = dict(id=name, split="control" if name=="control" else "train", mode="spe", source="",
                       input_sha256={f:worker.sha(case/f) for f in worker.FILES})
            if name=="control":
                row["reference"]="fixture"
            self.rows.append(row)

    def exercise_failures(self, control_passed):
        def evaluate(attempt,mode):
            which = attempt.parent.name
            if which.startswith("fail") or (which=="control" and not control_passed):
                raise ValueError("SCF not converged at step 1")
            return {"vasp_xml_sha256":"verified"}
        with (patch.object(worker,"ROOT",self.root), patch.object(worker,"qualify"),
              patch.object(worker,"execute",return_value=(0,False,False)),
              patch.object(worker,"validate",side_effect=evaluate), redirect_stdout(io.StringIO())):
            worker.process_worklist(self.rows,{"rows":self.rows},time.time()+216000)
            records=worker.update_results(self.rows)
        states=[worker.read(self.root/"cases"/r["id"]/"state.json")["state"] for r in self.rows]
        self.assertEqual(states[1:4],["scf_unconverged"]*3)
        return states, records

    def test_three_bad_cases_continue(self):
        states, records=self.exercise_failures(True)
        self.assertEqual(states[-1],"accepted")
        self.assertEqual([r["id"] for r in records],["last"])

    def test_bad_control_continues_and_preserves_candidate_labels(self):
        states, records=self.exercise_failures(False)
        self.assertEqual(states[-1],"converged_pending_control")
        self.assertEqual(records,[])

    def test_report_during_single_long_running_case(self):
        case=self.root/"cases"/"last"
        (case/"OSZICAR").write_text("DAV:  12    -300.03    -0.372E-05    0.10e-06\n")
        worker.save(case/"state.json",dict(state="running",workdir=str(case),time="test"))
        start=time.time()
        reporter=progress.Progress(self.root,self.rows,"test",start,start+216000,period=0.1)
        with redirect_stdout(io.StringIO()):
            reporter.begin()
            try:
                for _ in range(100):
                    if '"event": "hourly"' in (self.root/"reports/hourly.jsonl").read_text():
                        break
                    time.sleep(0.02)
            finally:
                reporter.finish("finished")
        reports=[json.loads(s) for s in (self.root/"reports/hourly.jsonl").read_text().splitlines()]
        hourly=next(r for r in reports if r["event"]=="hourly")
        self.assertEqual(hourly["cases"][-1]["iteration"]["scf"],12)
        self.assertEqual(hourly["production"],{"waiting":3,"running":1})
        self.assertEqual(reports[-1]["event"],"finished")


if __name__=="__main__":
    unittest.main()
