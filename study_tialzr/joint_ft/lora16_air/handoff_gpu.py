"""Verify and archive the prepared GPU resume before permitting any further GPU updates."""
import json
import importlib.util
from pathlib import Path
import shlex
import sys

local=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("lora_workflow",local/"run.py")
workflow=importlib.util.module_from_spec(spec)
spec.loader.exec_module(workflow)
gpu=json.loads((local/"gpu-resume/submission.json").read_bytes())
cpu=json.loads((local/"continuation/submission.json").read_bytes())
host=gpu["host"]
assert gpu["account"]==cpu["account"]=="u2626" and host==cpu["host"]
work=gpu["remote"]+"/job-"+gpu["job"]
base=cpu["remote"]+"/job-"+cpu["job"]
pref="cd "+shlex.quote(work)+" && "
read=lambda command:workflow.shared.ssh(host,pref+command)
def doc(name):
    return json.loads(read("cat "+shlex.quote(name)))

ready=doc("gpu-handoff-ready.json")
assert ready["job"]==gpu["job"] and "A100" in ready["gpu"] and ready["updates_since_restore"]==0
restart=doc("restart-details.json")
step=ready["step"]
assert 600<=step<1000 and step==restart["completed_updates"]==restart["next_loop_index"]
assert restart["restored_parameter_tensors"]==208 and restart["restored_optimizer_tensors"]==152
assert restart["sha256"]==ready["checkpoint_sha256"] and doc("restart-equivalence.json")["passed"]
cpu_ref=doc("restart-cpu-reference.json")
assert cpu_ref["passed"] and len(cpu_ref["rows"])==8
maxima=[max(row["vs_gpu_source"][k] for row in cpu_ref["rows"]) for k in range(3)]
assert all(v<=limit for v,limit in zip(maxima,(1e-5,2e-4,1e-6)))
checkpoint="checkpoints/model.ckpt-"+str(step)+".pt"
read("sha256sum --quiet -c handoff-source.sha256")
assert read("sha256sum "+shlex.quote(base+"/"+checkpoint)).decode().split()[0]==ready["checkpoint_sha256"]
dest=local/"attempts"/cpu["job"]
dest.mkdir(exist_ok=True)
snapshots={}
for n in (checkpoint,"lcurve.out","restart-details.json","restart-equivalence.json","hardware.txt","input.json"):
    blob=workflow.shared.ssh(host,"cat "+shlex.quote(base+"/"+n))
    digest=workflow.shared.checksum(blob)
    if n==checkpoint:
        assert digest==ready["checkpoint_sha256"]
    (dest/Path(n).name).write_bytes(blob)
    snapshots[Path(n).name]=digest
report=dict(gpu_job=gpu["job"],cpu_job=cpu["job"],ready=ready,restored=restart,cpu_gpu_maxima=maxima,files=snapshots)
(dest/"handoff-receipt.json").write_text(json.dumps(report,indent=2)+"\n")
print(json.dumps(report,indent=2))
