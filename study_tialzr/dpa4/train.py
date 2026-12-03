"""Keep the native optimizer checkpoint and serialize final plain Neo weights separately."""
import hashlib
import json
from pathlib import Path

import torch
from deepmd.pt.train.training import Trainer
from deepmd.main import main


def weights(module):
    return {name: hashlib.sha256(p.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()
            for name,p in module.named_parameters() if p.requires_grad}


started = Trainer.__init__
save = Trainer.save_model
target = json.loads(Path("input.json").read_text())["training"]["numb_steps"]
initial = {}


def init(trainer, *args, **kwargs):
    started(trainer, *args, **kwargs)
    assert trainer.num_steps == target and not trainer._lora_enabled
    initial.update(weights(trainer.wrapper.model["Default"]))


def save_final(trainer, save_path, lr=0., step=0, **kwargs):
    save(trainer, save_path, lr=lr, step=step, **kwargs)
    if step+1 == target and not Path("adapted.pt").exists():
        module = trainer.wrapper.model["Default"]
        final = weights(module)
        assert all(torch.isfinite(p).all().item() for p in module.parameters())
        changed = [k for k,v in final.items() if initial[k] != v]
        assert changed and any("bias" not in n.lower() for n in changed)
        trainer.save_model_merged(Path("adapted.pt"), lr=lr, step=step)
        Path("training_summary.json").write_text(json.dumps({
            "steps": target, "changed_parameters":changed, "source_optimizer_checkpoint":str(save_path),
            "lr": float(lr), "gpu":torch.cuda.get_device_name(), "precision":"checkpoint float32",
        }, indent=2))


Trainer.__init__ = init
Trainer.save_model = save_final
if __name__ == "__main__":
    assert torch.cuda.device_count() == 1 and "A100" in torch.cuda.get_device_name()
    main()
