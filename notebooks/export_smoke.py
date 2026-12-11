# %% [markdown]
# # Export smoke test (Kaggle, a few minutes)
# Tests only the ONNX exports used by `fp2_quantization.ipynb`, on untrained models, with no
# data download. Each export runs in its own process with a time limit, so a hang is killed
# from outside; before that, the child prints the stack of the line it is stuck on.

# %%
import importlib.util, subprocess, sys
_missing = [p for p in ["onnx", "onnxruntime"] if importlib.util.find_spec(p) is None]
if _missing:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *_missing])

# %%
CHILD = r'''
import copy, faulthandler, os, sys, tempfile, time, warnings
warnings.filterwarnings("ignore")
test, mode, timeout, model_name = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
# If still running near the limit: print every thread's stack and exit (shows where it hangs).
faulthandler.dump_traceback_later(timeout - 10, exit=True)
import torch, torch.nn as nn, torchvision
from torch.nn.utils.fusion import fuse_conv_bn_eval
from torch.ao.quantization import FakeQuantize, MovingAverageMinMaxObserver, QConfig, QConfigMapping
from torch.ao.quantization.quantize_fx import convert_fx, prepare_qat_fx
import onnxruntime as ort

n_cpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
torch.set_num_threads(n_cpu)
if mode == "cuda_init" and torch.cuda.is_available():
    torch.zeros(1, device="cuda") + 1
    torch.cuda.synchronize()
engine = [e for e in ["x86", "fbgemm", "onednn", "qnnpack"] if e in torch.backends.quantized.supported_engines][0]
torch.backends.quantized.engine = engine

def fold_bn(model):
    model = copy.deepcopy(model).eval()
    def walk(p):
        names = list(p._modules.keys())
        for a, b in zip(names, names[1:]):
            if isinstance(p._modules[a], nn.Conv2d) and isinstance(p._modules[b], nn.BatchNorm2d):
                p._modules[a] = fuse_conv_bn_eval(p._modules[a], p._modules[b])
                p._modules[b] = nn.Identity()
        for c in p.children():
            walk(c)
    walk(model)
    return model

act = FakeQuantize.with_args(observer=MovingAverageMinMaxObserver, quant_min=0, quant_max=255,
                             dtype=torch.quint8, qscheme=torch.per_tensor_affine, reduce_range=False)
w = FakeQuantize.with_args(observer=MovingAverageMinMaxObserver, quant_min=-127, quant_max=127,
                           dtype=torch.qint8, qscheme=torch.per_tensor_symmetric, reduce_range=False)
x = torch.randn(8, 3, 128, 128)
base = fold_bn(getattr(torchvision.models, model_name)(num_classes=10))

def prepared():
    p = prepare_qat_fx(copy.deepcopy(base).train(), QConfigMapping().set_global(QConfig(activation=act, weight=w)),
                       example_inputs=(x[:1],))
    with torch.no_grad():
        p(x)  # observers see some data
    p.eval()
    for m in p.modules():
        if isinstance(m, FakeQuantize):
            m.disable_observer()
    return p

def set_weight_qrange(p, qmin, qmax):
    for m in p.modules():
        if isinstance(m, FakeQuantize) and m.dtype == torch.qint8:
            m.quant_min, m.quant_max = qmin, qmax
            m.activation_post_process.quant_min, m.activation_post_process.quant_max = qmin, qmax

def export(model, path):
    kw = dict(opset_version=13, input_names=["input"], output_names=["logits"],
              dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}})
    try:
        torch.onnx.export(model.cpu().eval(), (torch.randn(1, 3, 128, 128),), path, dynamo=False, **kw)
    except TypeError as e:
        if "dynamo" not in str(e):
            raise
        torch.onnx.export(model.cpu().eval(), (torch.randn(1, 3, 128, 128),), path, **kw)

path = os.path.join(tempfile.gettempdir(), f"exp_{model_name}_{test}_{mode}.onnx")
t0 = time.time()
if test == "fp32":
    export(base, path)
elif test == "qdq_orig":
    export(prepared(), path)
elif test == "qdq_m128":
    p = prepared()
    set_weight_qrange(p, -128, 127)
    export(p, path)
elif test == "int8":
    export(convert_fx(prepared()), path)
elif test == "int8_w7clamp":
    p = prepared()
    with torch.no_grad():
        for m in p.modules():
            if hasattr(m, "weight_fake_quant"):
                s = m.weight_fake_quant.scale.view(-1, *[1] * (m.weight.dim() - 1))
                m.weight.copy_(torch.maximum(torch.minimum(m.weight, 63 * s), -63 * s))
    export(convert_fx(p), path)
ort.InferenceSession(path, providers=["CPUExecutionProvider"]).run(None, {"input": x[:2].numpy()})
print(f"RESULT ok export+ORT in {time.time() - t0:.1f}s | torch {torch.__version__} engine {engine} cpus {n_cpu}")
'''

# %%
import os, subprocess, sys, tempfile, time
TIMEOUT = 180  # seconds per export test
child = os.path.join(tempfile.gettempdir(), "export_child.py")
open(child, "w").write(CHILD)

import torch
print("torch", torch.__version__, "| cuda", torch.cuda.is_available(), "| os.cpu_count", os.cpu_count())
rows = []
for model in ["mobilenet_v2", "resnet18"]:
    for mode in ["plain", "cuda_init"]:
        for test in ["fp32", "qdq_orig", "qdq_m128", "int8", "int8_w7clamp"]:
            t0 = time.time()
            try:
                r = subprocess.run([sys.executable, child, test, mode, str(TIMEOUT), model],
                                   capture_output=True, text=True, timeout=TIMEOUT + 30)
                out = r.stdout + r.stderr
                if "RESULT ok" in r.stdout:
                    status = "ok"
                elif "Timeout (" in out:
                    status = "HANG"
                else:
                    status = "error"
            except subprocess.TimeoutExpired as e:
                status, out = "HANG (killed)", str(e.stdout or "") + str(e.stderr or "")
            rows.append(dict(model=model, mode=mode, test=test, status=status, seconds=round(time.time() - t0, 1)))
            print(f"{model:13s} {mode:9s} {test:13s} {status:14s} {time.time() - t0:6.1f}s", flush=True)
            if status != "ok":
                tail = [l[:300] for l in out.strip().splitlines() if l.strip()][-25:]
                print("    " + "\n    ".join(tail), flush=True)

import pandas as pd
print(pd.DataFrame(rows).to_string(index=False))
