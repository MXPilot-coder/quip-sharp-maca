"""Run the frozen project probe twice on different inputs, keeping reference logic separate."""
import importlib.metadata
import json
import os
from pathlib import Path
import random
import runpy
import sys

if sys.prefix == sys.base_prefix or sys.prefix != os.environ["MXP_VENV"]:
    raise RuntimeError("project venv was not activated")
print("ENV", sys.prefix, flush=True)
import torch

src = Path("src").resolve()
sys.path.insert(0, str(src))
assert torch.cuda.is_available() and torch.cuda.device_count() == 1
print("device", torch.cuda.get_device_name(0), torch.__version__, flush=True)
spec = runpy.run_path("case.py")
for seed in (int(os.environ["PROBE_SEED"]), int(os.environ["PROBE_SEED"])+71):
    torch.manual_seed(seed)
    random.seed(seed)
    ref = spec["reference"](seed)
    actual = spec["candidate"](seed)
    torch.cuda.synchronize()
    assert isinstance(actual, torch.Tensor) and isinstance(ref, torch.Tensor)
    assert ref.device.type == "cpu" and actual.is_cuda and actual.device.index == 0
    assert actual.shape == ref.shape and 0 < actual.numel() <= 4_194_304
    got = actual.detach().double().cpu()
    ref = ref.double()
    assert torch.isfinite(got).all() and torch.isfinite(ref).all()
    diff = (got-ref).abs()
    print("CHECK", json.dumps(dict(seed=seed, elements=got.numel(), shape=list(got.shape),
          max_error=diff.max().item(), mismatched=int((got!=ref).sum()))),flush=True)
    torch.testing.assert_close(got, ref, rtol=1e-3, atol=1e-4)
mods = sorted({str(Path(m.__file__).resolve().relative_to(src)) for m in list(sys.modules.values())
               if getattr(m, "__file__", None) and Path(m.__file__).resolve().is_relative_to(src)})
assert mods, "No module imported from pinned source"
print("MODULES", json.dumps(mods[:80]))
print("MXP_PROBE_OK")
