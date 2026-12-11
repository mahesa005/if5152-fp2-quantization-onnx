# %% [markdown]
# # IF5152 FP2, track E1: Quantization and ONNX
#
# Paper: Jacob et al., CVPR 2018, *Quantization and Training of Neural Networks for
# Efficient Integer-Arithmetic-Only Inference*.
#
# FP32 vs INT8 PTQ (ONNX Runtime, 5 variants) vs INT8 QAT (PyTorch FX) on MobileNetV2 (main)
# and ResNet-18 (control), CIFAR-10 at 128x128. Benchmark on CPU ONNX Runtime.
#
# The notebook runs top to bottom with no interaction. Each stage writes under `results/`,
# is skipped when its outputs already exist, and on error writes a traceback to
# `results/logs/<stage>_<model>.txt` and lets the run continue.
#
# This file (`fp2_quantization.py`) is the source; `tools/py_to_ipynb.py` builds the `.ipynb`.

# %% [markdown]
# ## Install guard
# Kaggle images may not ship onnx / onnxruntime. Install them only if they cannot be imported
# (same as `%pip install`, but written as plain Python so the .py source stays valid).

# %%
import importlib.util, subprocess, sys
_missing = [p for p in ["onnx", "onnxruntime"] if importlib.util.find_spec(p) is None]
if _missing:
    print("installing:", _missing)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *_missing])
else:
    print("onnx and onnxruntime already installed")

# %% [markdown]
# ## Config
# All knobs live here. If you change a value after a run, add an entry to `CHANGES`
# so the reason ends up in `results/config.json`.

# %%
SMOKE = True                       # True = tiny run to check the pipeline; False = full run
MODELS = ["mobilenet_v2", "resnet18"]
SEED = 42

# Export the fake-quant QAT model to ONNX (stage 7a). On Kaggle (torch x86 build) this export
# hung for hours twice, in the smoke run and in the full run; set False to skip it.
RUN_QAT_QDQ_EXPORT = False
# Same for the other QAT exports (converted INT8 model, 7-bit clamp test in the kernel check).
# They use the same torch exporter; off, so the full run cannot get stuck there. They are tested
# separately, in killable subprocesses, by notebooks/export_smoke.ipynb.
RUN_QAT_INT8_EXPORT = False

# Optional extras (spec section 2), off by default.
RUN_BENCH_4_THREADS = False        # extra benchmark with 4 intra-op threads
RUN_BENCH_TORCH = True             # torch CPU FP32 vs converted INT8 (cheap, helps explain E2)

CFG = dict(
    img_size=128,
    n_train=50_000, n_test=10_000, n_calib=200, n_scan=2_000,
    fp32_epochs=5, fp32_batch=128, fp32_lr=0.01, fp32_momentum=0.9, fp32_wd=5e-4, fp32_amp=True,
    qat_epochs=4, qat_batch=128, qat_momentum=0.9, qat_wd=5e-4, qat_amp=False,
    # QAT runs: name -> learning rate. "qat" is the primary run (used by the claim check);
    # "qat_lr1e-4" is a learning-rate sensitivity run, same seed, everything else equal.
    qat_runs={"qat": 1e-3, "qat_lr1e-4": 1e-4},
    # "QAT clearly fails to converge" = final fake-quant top-1 more than this many points
    # below FP32 (or a NaN loss). Then MobileNetV2 QAT is redone with per-channel weights.
    qat_fail_drop=10.0,
    wclip_percentile=99.9,
    calib_percentile=99.999,
    bench_warmup=50, bench_rounds=5, bench_runs=100,
    eval_batch=250,
)
if SMOKE:
    CFG.update(n_train=2_000, n_test=500, n_calib=20, n_scan=200,
               fp32_epochs=1, qat_epochs=2,  # 2 QAT epochs so the delayed-quant logic runs
               bench_warmup=5, bench_rounds=2, bench_runs=20)

# Log every manual change here: dict(param=..., old=..., new=..., reason=...)
CHANGES = []

# Time limit (seconds) for the stages that can hang (QAT export, kernel check). When it runs
# out, the stack of every thread is saved to results/logs/ and the run moves on.
import os
STAGE_TIMEOUT_S = int(os.environ.get("FP2_STAGE_TIMEOUT") or (600 if SMOKE else 1200))

# Testing hooks: stage names listed here raise (FP2_FORCE_FAIL) or hang (FP2_FORCE_HANG) on purpose.
FORCE_FAIL = set(filter(None, os.environ.get("FP2_FORCE_FAIL", "").split(",")))
FORCE_HANG = set(filter(None, os.environ.get("FP2_FORCE_HANG", "").split(",")))

# %% [markdown]
# ## Imports and paths

# %%
import copy, faulthandler, json, math, platform, subprocess, sys, threading, time, traceback, warnings
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torch.nn.utils.fusion import fuse_conv_bn_eval
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat,
                                      QuantType, quantize_static)
from torch.ao.quantization import (FakeQuantize, MovingAverageMinMaxObserver,
                                   MovingAveragePerChannelMinMaxObserver, QConfig, QConfigMapping)
from torch.ao.quantization.quantize_fx import convert_fx, prepare_qat_fx

IN_KAGGLE = Path("/kaggle/working").exists()
if IN_KAGGLE:
    WORK = Path("/kaggle/working")
else:  # local: the repo root (the notebook lives in notebooks/)
    WORK = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
# Env vars let a local run keep data and results outside the repo (e.g. outside OneDrive).
# On Kaggle keep the dataset out of /kaggle/working, so it is not saved with the outputs.
DATA_DIR = Path(os.environ.get("FP2_DATA_DIR", "/tmp/fp2_data" if IN_KAGGLE else WORK / "data"))
RESULTS = Path(os.environ.get("FP2_RESULTS_DIR", WORK / "results"))
LOGS = RESULTS / "logs"
FIGS = RESULTS / "figures"
for d in (DATA_DIR, RESULTS, LOGS, FIGS):
    d.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# The deprecation and ONNX-export warnings print thousands of lines; they hide the stage log.
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


def usable_cpus():
    """CPUs this process may really use. In containers (Kaggle) os.cpu_count() can report the
    host's cores; ORT and torch then start far too many spinning threads and crawl."""
    n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    try:  # cgroup v2 CPU quota, e.g. "400000 100000" = 4 CPUs
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota != "max":
            n = min(n, max(1, int(int(quota) / int(period))))
    except Exception:
        pass
    return max(1, n)


N_CPU = usable_cpus()
torch.set_num_threads(N_CPU)
print("os.cpu_count():", os.cpu_count(), "| usable CPUs:", N_CPU)
IMG = CFG["img_size"]
print("device:", DEVICE, "| smoke:", SMOKE, "| results:", RESULTS)

(RESULTS / "config.json").write_text(json.dumps(
    dict(SMOKE=SMOKE, MODELS=MODELS, SEED=SEED, CFG=CFG, CHANGES=CHANGES,
         RUN_BENCH_4_THREADS=RUN_BENCH_4_THREADS, RUN_BENCH_TORCH=RUN_BENCH_TORCH,
         RUN_QAT_QDQ_EXPORT=RUN_QAT_QDQ_EXPORT, RUN_QAT_INT8_EXPORT=RUN_QAT_INT8_EXPORT, STAGE_TIMEOUT_S=STAGE_TIMEOUT_S), indent=2))

# %% [markdown]
# ## Helpers: seeding, json, stage runner

# %%
def seed_everything(seed=SEED):
    torch.manual_seed(seed)
    np.random.seed(seed)


def save_json(obj, path):
    Path(path).write_text(json.dumps(obj, indent=2, default=str))


def load_json(path):
    return json.loads(Path(path).read_text())


def mdir(model_name):
    d = RESULTS / model_name
    d.mkdir(parents=True, exist_ok=True)
    return d


STATUS_FILE = RESULTS / "stage_status.json"


def short_traceback(max_line=2000, head=60, tail=20):
    """The ONNX exporter puts the whole graph into its error message (tens of MB). Keep the
    first and last lines (the stack and the error type and cause), and cut very long lines."""
    lines = [l if len(l) <= max_line else l[:max_line] + f" ...[{len(l) - max_line} chars cut]"
             for l in traceback.format_exc().splitlines()]
    if len(lines) > head + tail:
        lines = lines[:head] + [f"...[{len(lines) - head - tail} lines cut]"] + lines[-tail:]
    return "\n".join(lines)


TIMED_OUT = []  # stack files of stages that hit their time limit


def skip_stage(reason):
    raise RuntimeError(reason)


def run_with_timeout(fn, timeout, stack_file):
    """Run fn in a worker thread and wait at most `timeout` seconds. If it is still running,
    save the stack of every thread (shows the line it hangs on) and raise TimeoutError; the
    stuck thread is left behind (daemon) so the rest of the notebook can go on."""
    box = {}

    def target():
        try:
            fn()
        except BaseException as e:
            box["exc"] = e

    th = threading.Thread(target=target, daemon=True)
    th.start()
    th.join(timeout)
    if th.is_alive():
        with open(stack_file, "w") as f:
            faulthandler.dump_traceback(file=f, all_threads=True)
        TIMED_OUT.append(str(stack_file))
        raise TimeoutError(f"stage still running after {timeout}s; thread stacks saved to {stack_file}")
    if "exc" in box:
        raise box["exc"]


def run_stage(stage, model_name, outputs, fn, timeout=None):
    """Run fn() unless all outputs exist. An exception is logged, not raised,
    so stages that do not depend on this one still run. With a timeout, a hanging stage is
    stopped waiting for (see run_with_timeout)."""
    status = load_json(STATUS_FILE) if STATUS_FILE.exists() else {}
    key = f"{stage}/{model_name}"
    if outputs and all(Path(p).exists() for p in outputs):
        print(f"[skip] {key} (outputs exist)")
        return True
    print(f"[run ] {key}" + (f" (time limit {timeout}s)" if timeout else ""), flush=True)
    t0 = time.time()
    try:
        if stage in FORCE_FAIL:
            raise RuntimeError(f"FP2_FORCE_FAIL asked stage '{stage}' to fail (error-handling test)")
        if stage in FORCE_HANG:
            fn = lambda: time.sleep(10**6)  # hang-handling test
        seed_everything()
        if timeout:
            run_with_timeout(fn, timeout, LOGS / f"{stage}_{model_name}_stacks.txt")
        else:
            fn()
        status[key] = dict(ok=True, seconds=round(time.time() - t0, 1))
        print(f"[ ok ] {key} in {time.time() - t0:.1f}s")
        return True
    except Exception:
        log = LOGS / f"{stage}_{model_name}.txt"
        tb = short_traceback()
        log.write_text(tb)
        status[key] = dict(ok=False, seconds=round(time.time() - t0, 1), log=str(log))
        print(f"[FAIL] {key}: see {log}\n" + tb.splitlines()[-1][:500])
        return False
    finally:
        save_json(status, STATUS_FILE)


def need(*paths):
    """Fail early with a clear message if an earlier stage did not produce its output."""
    for p in paths:
        if not Path(p).exists():
            raise FileNotFoundError(f"missing input from an earlier stage: {p}")

# %% [markdown]
# ## Weight fake-quantizer and ranking helpers (+ self-tests)
# These are used by the sensitivity scan (stage 5) and the M3b check. They are tested here on
# toy inputs, before anything expensive runs.

# %%
def fake_quant_weight(w, per_channel):
    """Symmetric int8 fake-quant of a conv weight, range [-127, 127] as in the paper.
    Per-tensor: one scale for the layer. Per-channel: one scale per output channel."""
    if per_channel:
        s = w.abs().amax(dim=tuple(range(1, w.dim())), keepdim=True) / 127
    else:
        s = w.abs().max() / 127
    s = s.clamp(min=1e-12)  # dead channels would give s = 0
    return torch.clamp(torch.round(w / s), -127, 127) * s


def spearman(a, b):
    """Spearman = Pearson correlation of the ranks (pandas only, no scipy)."""
    return float(pd.Series(list(a)).rank().corr(pd.Series(list(b)).rank()))


def topk_overlap(df, col_a, k_a, col_b, k_b):
    top_a = list(df.nlargest(k_a, col_a)["layer"])
    top_b = list(df.nlargest(k_b, col_b)["layer"])
    return len(set(top_a) & set(top_b)), top_a, top_b


def self_tests():
    # 1) per-tensor: scale = max|w|/127, every value lands on the grid k*s with |k| <= 127
    w = torch.tensor([[[[1.0, -0.5]]], [[[0.01, 0.002]]]])          # shape (2,1,1,2)
    q = fake_quant_weight(w, per_channel=False)
    s = 1.0 / 127
    k = q / s
    assert torch.allclose(k, k.round(), atol=1e-4) and k.abs().max() <= 127
    assert abs(q[0, 0, 0, 0].item() - 1.0) < 1e-6
    assert q[1, 0, 0, 1].item() == 0.0      # 0.002 < s/2: small channel is wiped out per-tensor
    # 2) per-channel: channel 1 gets its own scale 0.01/127, so it keeps its values
    qc = fake_quant_weight(w, per_channel=True)
    s1 = 0.01 / 127
    k1 = qc[1] / s1
    assert torch.allclose(k1, k1.round(), atol=1e-3)
    assert abs(qc[1, 0, 0, 1].item() - 0.002) < s1 / 2 + 1e-9
    # 3) ranking: known overlap and known Spearman values
    df = pd.DataFrame(dict(layer=list("abcdef"), r=[6, 5, 4, 3, 2, 1], d=[1, 6, 5, 2, 3, 4]))
    n, top_r, top_d = topk_overlap(df, "r", 2, "d", 3)  # top_r={a,b}, top_d={b,c,f}
    assert n == 1 and set(top_r) == {"a", "b"} and set(top_d) == {"b", "c", "f"}
    assert abs(spearman([1, 2, 3, 4], [4, 3, 2, 1]) + 1) < 1e-12
    assert abs(spearman([1, 2, 3, 4, 5], [2, 1, 4, 3, 5]) - 0.8) < 1e-12  # 1 - 6*4/(5*24)
    print("self-tests passed")


self_tests()

# %% [markdown]
# ## Stage 0: environment audit

# %%
def sh(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=120).stdout
    except Exception as e:
        return f"<{cmd[0]} not available: {e}>"


def cpu_info_text():
    if platform.system() == "Linux":
        return sh(["lscpu"])
    return f"<lscpu not available on {platform.system()}> processor={platform.processor()}"


def cpu_flags():
    """CPU feature flags from /proc/cpuinfo (Linux). None means unknown."""
    p = Path("/proc/cpuinfo")
    if not p.exists():
        return None
    for line in p.read_text().splitlines():
        if line.startswith("flags"):
            return set(line.split(":", 1)[1].split())
    return None


def stage0_env():
    flags = cpu_flags()
    vnni = None if flags is None else {f: (f in flags) for f in
                                       ["avx512_vnni", "avx_vnni", "amx_int8", "amx_tile", "avx512f", "avx2"]}
    has_vnni = bool(vnni) and (vnni["avx512_vnni"] or vnni["avx_vnni"] or vnni["amx_int8"])
    env = dict(
        python=sys.version, platform=platform.platform(),
        torch=torch.__version__, torchvision=torchvision.__version__,
        onnx=onnx.__version__, onnxruntime=ort.__version__,
        numpy=np.__version__, pandas=pd.__version__, matplotlib=matplotlib.__version__,
        cuda_available=torch.cuda.is_available(),
        gpu_name=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        cpu_count=os.cpu_count(), usable_cpus=N_CPU, quantized_engines=torch.backends.quantized.supported_engines,
        cpu_flags_checked=vnni, has_vnni=has_vnni,
        # ORT CPU guidance: no VNNI -> 7-bit weights (reduce_range=True) to avoid int16 overflow
        ptq_reduce_range=not has_vnni,
        ptq_reduce_range_reason=("VNNI found" if has_vnni else
                                 "no VNNI flag found" if flags is not None else "CPU flags unknown, assume no VNNI"),
        in_kaggle=IN_KAGGLE,
    )
    (RESULTS / "nvidia_smi.txt").write_text(sh(["nvidia-smi"]))
    (RESULTS / "lscpu.txt").write_text(cpu_info_text())
    (RESULTS / "pip_freeze.txt").write_text(sh([sys.executable, "-m", "pip", "freeze"]))
    save_json(env, RESULTS / "env.json")
    print(json.dumps({k: env[k] for k in ["torch", "onnxruntime", "gpu_name", "has_vnni", "ptq_reduce_range"]}))


run_stage("env", "all", [RESULTS / "env.json"], stage0_env)
REDUCE_RANGE = load_json(RESULTS / "env.json")["ptq_reduce_range"]

# %% [markdown]
# ## Data
# CIFAR-10 is kept as uint8 tensors at 32x32. Augmentation (random crop with 4 px zero padding,
# horizontal flip) is done at 32x32, then the batch is upsampled to 128x128 on the device.
# Cropping at 32 with padding 4 and then resizing is the same as cropping at 128 with padding 16,
# and it avoids a slow per-image PIL pipeline.

# %%
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load_cifar(train):
    ds = torchvision.datasets.CIFAR10(str(DATA_DIR), train=train, download=True)
    x = torch.from_numpy(ds.data).permute(0, 3, 1, 2).contiguous()  # N,3,32,32 uint8
    y = torch.tensor(ds.targets)
    return x, y


def preprocess(x_uint8, train=False):
    x = x_uint8.float() / 255
    if train:
        n = x.shape[0]
        x = F.pad(x, (4, 4, 4, 4))
        ox, oy = torch.randint(0, 9, (n,)).tolist(), torch.randint(0, 9, (n,)).tolist()
        x = torch.stack([x[k, :, oy[k]:oy[k] + 32, ox[k]:ox[k] + 32] for k in range(n)])
        flip = (torch.rand(n) < 0.5).to(x.device).view(-1, 1, 1, 1)
        x = torch.where(flip, x.flip(3), x)
    x = F.interpolate(x, size=(IMG, IMG), mode="bilinear", align_corners=False)
    return (x - MEAN.to(x.device)) / STD.to(x.device)


def batches(x, y, bs, shuffle=False):
    idx = torch.randperm(len(x)) if shuffle else torch.arange(len(x))
    for i in range(0, len(x), bs):
        j = idx[i:i + bs]
        yield x[j], y[j]


x_train_all, y_train_all = load_cifar(train=True)
x_test_all, y_test_all = load_cifar(train=False)

# Fixed subsets, chosen by seed (a separate generator per subset so they do not shift each other).
def pick(n_total, n, offset):
    return torch.randperm(n_total, generator=torch.Generator().manual_seed(SEED + offset))[:n].sort().values

train_idx = pick(len(x_train_all), CFG["n_train"], 0)
test_idx = pick(len(x_test_all), CFG["n_test"], 1)
calib_idx = train_idx[pick(len(train_idx), CFG["n_calib"], 2)]     # from the training data
scan_idx = test_idx[pick(len(test_idx), CFG["n_scan"], 3)]         # from the test data (diagnosis only)

x_train, y_train = x_train_all[train_idx], y_train_all[train_idx]
x_test, y_test = x_test_all[test_idx], y_test_all[test_idx]
x_calib = x_train_all[calib_idx]
x_scan, y_scan = x_test_all[scan_idx], y_test_all[scan_idx]
save_json(dict(calib_idx=calib_idx.tolist(), scan_idx=scan_idx.tolist(),
               n_train=len(x_train), n_test=len(x_test)), RESULTS / "data_indices.json")
print("train", tuple(x_train.shape), "test", tuple(x_test.shape),
      "calib", tuple(x_calib.shape), "scan", tuple(x_scan.shape))

# %% [markdown]
# ## Models, training and evaluation helpers

# %%
def build_model(name, pretrained=True):
    if name == "mobilenet_v2":
        m = torchvision.models.mobilenet_v2(weights="IMAGENET1K_V1" if pretrained else None)
        m.classifier[1] = nn.Linear(m.last_channel, 10)
    elif name == "resnet18":
        m = torchvision.models.resnet18(weights="IMAGENET1K_V1" if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, 10)
    else:
        raise ValueError(name)
    return m


def load_fp32(name):
    need(mdir(name) / "fp32.pt")
    m = build_model(name, pretrained=False)
    m.load_state_dict(torch.load(mdir(name) / "fp32.pt", map_location="cpu"))
    return m.eval()


@torch.no_grad()
def evaluate(model, x, y, device=DEVICE, bs=None):
    model.eval()
    correct = 0
    for xb, yb in batches(x, y, bs or CFG["eval_batch"]):
        logits = model(preprocess(xb.to(device)))
        correct += (logits.argmax(1).cpu() == yb).sum().item()
    return 100.0 * correct / len(x)


def train(model, epochs, lr, momentum, wd, bs, amp, epoch_hook=None, eval_fn=None):
    """Plain SGD + cosine schedule (stepped per iteration). Returns per-epoch history."""
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum, weight_decay=wd)
    steps = epochs * math.ceil(len(x_train) / bs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    amp = amp and DEVICE.type == "cuda"
    scaler = torch.amp.GradScaler(DEVICE.type, enabled=amp)
    history = []
    for ep in range(epochs):
        if epoch_hook:
            epoch_hook(model, ep, epochs)
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for xb, yb in batches(x_train, y_train, bs, shuffle=True):
            xb, yb = preprocess(xb.to(DEVICE), train=True), yb.to(DEVICE)
            with torch.autocast(DEVICE.type, dtype=torch.float16, enabled=amp):
                loss = F.cross_entropy(model(xb), yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item() * len(yb)
            n += len(yb)
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        sec = time.time() - t0
        acc = eval_fn(model) if eval_fn else None
        history.append(dict(epoch=ep, loss=tot / n, test_top1=acc, seconds=round(sec, 1)))
        print(f"  epoch {ep}: loss {tot / n:.4f}  test top-1 {acc}  ({sec:.0f}s)")
    return history


def peak_gpu_mb():
    return torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else None


def reset_gpu_peak():
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

# %% [markdown]
# ## Stage 1: FP32 fine-tune

# %%
def stage1_fp32(name):
    model = build_model(name, pretrained=True).to(DEVICE)
    reset_gpu_peak()
    hist = train(model, CFG["fp32_epochs"], CFG["fp32_lr"], CFG["fp32_momentum"], CFG["fp32_wd"],
                 CFG["fp32_batch"], CFG["fp32_amp"], eval_fn=lambda m: evaluate(m, x_test, y_test))
    peak = peak_gpu_mb()
    torch.save(model.state_dict(), mdir(name) / "fp32.pt")
    save_json(dict(top1=hist[-1]["test_top1"], epochs=CFG["fp32_epochs"], history=hist,
                   seconds_per_epoch=float(np.mean([h["seconds"] for h in hist])),
                   peak_gpu_mem_mb=peak, amp=CFG["fp32_amp"] and DEVICE.type == "cuda",
                   device=str(DEVICE), n_test=len(x_test)),
              mdir(name) / "fp32_metrics.json")


for name in MODELS:
    run_stage("fp32_train", name, [mdir(name) / "fp32.pt", mdir(name) / "fp32_metrics.json"],
              lambda: stage1_fp32(name))

# %% [markdown]
# ## Stage 2: BN folding and FP32 ONNX export
# Folding (paper Eq. 14) is done once here, so every exported model (FP32 baseline, all PTQ
# variants) and the QAT model start from the same folded weights.

# %%
def fold_bn(model):
    """Fold each BatchNorm2d into the Conv2d right before it (neighbouring children)."""
    model = copy.deepcopy(model).eval()

    def walk(parent):
        names = list(parent._modules.keys())
        for a, b in zip(names, names[1:]):
            ca, cb = parent._modules[a], parent._modules[b]
            if isinstance(ca, nn.Conv2d) and isinstance(cb, nn.BatchNorm2d):
                parent._modules[a] = fuse_conv_bn_eval(ca, cb)
                parent._modules[b] = nn.Identity()
        for child in parent.children():
            walk(child)

    walk(model)
    left = [n for n, m in model.named_modules() if isinstance(m, nn.BatchNorm2d)]
    assert not left, f"BatchNorm layers not folded: {left}"
    return model


def export_onnx(model, path):
    dummy = torch.randn(1, 3, IMG, IMG)
    kw = dict(opset_version=13, input_names=["input"], output_names=["logits"],
              dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}})
    model = model.cpu().eval()
    try:
        torch.onnx.export(model, (dummy,), str(path), dynamo=False, **kw)  # legacy TorchScript exporter
    except TypeError as e:
        if "dynamo" not in str(e):
            raise
        torch.onnx.export(model, (dummy,), str(path), **kw)  # older torch without the keyword


def ort_session(path, threads=None, optimized_path=None, exact=False):
    """ORT CPU session. threads defaults to the usable CPUs (not ORT's own guess, which can be
    the host's core count inside a container). exact=True turns graph optimizations off."""
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads or N_CPU
    so.inter_op_num_threads = threads or 1
    so.graph_optimization_level = (ort.GraphOptimizationLevel.ORT_DISABLE_ALL if exact
                                   else ort.GraphOptimizationLevel.ORT_ENABLE_ALL)
    if optimized_path:
        so.optimized_model_filepath = str(optimized_path)
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def evaluate_onnx(path, x, y, exact=False):
    """exact=False: normal ORT (graph optimizations on, QDQ fused into integer kernels).
    exact=True: optimizations off, so ORT runs DequantizeLinear + float ops, an exact float
    simulation of the quantized model, with no integer-kernel effects such as int16 saturation."""
    t0 = time.time()
    sess = ort_session(path, exact=exact)
    correct = 0
    for xb, yb in batches(x, y, CFG["eval_batch"]):
        logits = sess.run(None, {"input": preprocess(xb).numpy()})[0]
        correct += (logits.argmax(1) == yb.numpy()).sum()
    acc = 100.0 * float(correct) / len(x)
    print(f"    eval {Path(path).name} ({'exact' if exact else 'on-kernel'}, {len(x)} images): "
          f"{acc:.2f}% in {time.time() - t0:.0f}s")
    return acc


def stage2_fold_export(name):
    model = load_fp32(name)
    folded = fold_bn(model)
    xb = preprocess(x_test[:64])
    with torch.no_grad():
        ref, out = model(xb), folded(xb)
    fold_diff = (ref - out).abs().max().item()
    path = mdir(name) / "fp32.onnx"
    export_onnx(folded, path)
    onnx_out = ort_session(path).run(None, {"input": xb.numpy()})[0]
    onnx_diff = float(np.abs(onnx_out - out.numpy()).max())
    res = dict(fold_max_abs_diff=fold_diff, fold_ok=fold_diff < 1e-4,
               onnx_max_abs_diff=onnx_diff, onnx_ok=onnx_diff < 1e-3,
               top1_torch_folded=evaluate(folded, x_test, y_test, "cpu"),
               top1_onnx=evaluate_onnx(path, x_test, y_test),
               size_bytes=path.stat().st_size)
    print(res)
    save_json(res, mdir(name) / "fp32_onnx.json")
    assert res["fold_ok"], f"BN folding changed logits by {fold_diff}"
    assert res["onnx_ok"], f"ONNX FP32 logits differ from torch by {onnx_diff}"


for name in MODELS:
    run_stage("fold_export", name, [mdir(name) / "fp32.onnx", mdir(name) / "fp32_onnx.json"],
              lambda: stage2_fold_export(name))

# %% [markdown]
# ## Stage 3: PTQ with ONNX Runtime `quantize_static` (QDQ)
# Weights int8 symmetric, activations uint8 asymmetric. The calibrators only look at
# activations (ORT skips initializers), so weight outliers get their own variant (`wclip`),
# where conv weights are clipped in PyTorch before export.

# %%
PTQ_VARIANTS = {
    "ptq_pt_minmax":       dict(per_channel=False, method=CalibrationMethod.MinMax, wclip=False),
    "ptq_pc_minmax":       dict(per_channel=True, method=CalibrationMethod.MinMax, wclip=False),
    "ptq_pc_percentile":   dict(per_channel=True, method=CalibrationMethod.Percentile, wclip=False,
                                extra={"CalibPercentile": CFG["calib_percentile"]}),
    "ptq_pc_entropy":      dict(per_channel=True, method=CalibrationMethod.Entropy, wclip=False),
    "ptq_pc_minmax_wclip": dict(per_channel=True, method=CalibrationMethod.MinMax, wclip=True),
    # Same as the first two, but always 8-bit weights (reduce_range=False), like the paper and
    # the QAT model, whatever the CPU flags say. The others follow the VNNI rule of stage 0.
    "ptq_pt_minmax_rr0":   dict(per_channel=False, method=CalibrationMethod.MinMax, wclip=False, reduce_range=False),
    "ptq_pc_minmax_rr0":   dict(per_channel=True, method=CalibrationMethod.MinMax, wclip=False, reduce_range=False),
}


class CalibReader(CalibrationDataReader):
    def __init__(self, x_uint8, bs=20):
        self.data = [preprocess(x_uint8[i:i + bs]).numpy() for i in range(0, len(x_uint8), bs)]
        self.i = 0

    def get_next(self):
        if self.i >= len(self.data):
            return None
        self.i += 1
        return {"input": self.data[self.i - 1]}


def clip_conv_weights(model, pct):
    """Clip each conv's weights at the pct-th percentile of |w| (per layer). Returns stats."""
    stats = []
    with torch.no_grad():
        for n, m in model.named_modules():
            if isinstance(m, nn.Conv2d):
                w = m.weight
                t = float(np.percentile(w.abs().numpy(), pct))
                stats.append(dict(layer=n, threshold=t, max_abs_before=float(w.abs().max()),
                                  n_clipped=int((w.abs() > t).sum())))
                w.clamp_(-t, t)
    return stats


def stage3_ptq(name, variant):
    v = PTQ_VARIANTS[variant]
    d = mdir(name)
    need(d / "fp32.onnx", d / "fp32_onnx.json")
    src = d / "fp32.onnx"
    clip_stats = None
    if v["wclip"]:
        folded = fold_bn(load_fp32(name))
        clip_stats = clip_conv_weights(folded, CFG["wclip_percentile"])
        src = d / "fp32_wclip.onnx"
        export_onnx(folded, src)
    out = d / f"{variant}.onnx"
    rr = v.get("reduce_range", REDUCE_RANGE)
    quantize_static(str(src), str(out), CalibReader(x_calib),
                    quant_format=QuantFormat.QDQ, per_channel=v["per_channel"], reduce_range=rr,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                    calibrate_method=v["method"],
                    extra_options={"WeightSymmetric": True, "ActivationSymmetric": False, **v.get("extra", {})})
    fp32 = load_json(d / "fp32_onnx.json")
    acc = evaluate_onnx(out, x_test, y_test)
    acc_exact = evaluate_onnx(out, x_test, y_test, exact=True)
    size = out.stat().st_size
    res = dict(variant=variant, top1=acc, drop=fp32["top1_onnx"] - acc,
               top1_exact=acc_exact, drop_exact=fp32["top1_onnx"] - acc_exact, size_bytes=size,
               size_ratio=size / fp32["size_bytes"], per_channel=v["per_channel"],
               calibrate_method=str(v["method"]), reduce_range=rr,
               n_calib=len(x_calib), wclip_stats=clip_stats)
    print({k: res[k] for k in ["variant", "top1", "top1_exact", "reduce_range", "size_ratio"]})
    save_json(res, d / f"{variant}.json")


for name in MODELS:
    for variant in PTQ_VARIANTS:
        d = mdir(name)
        run_stage(variant, name, [d / f"{variant}.onnx", d / f"{variant}.json"],
                  lambda: stage3_ptq(name, variant))

# %% [markdown]
# ## Stage 4: weight analysis (M3, M4 diagnostics)
# Per conv layer: per-output-channel max |w|, range ratio (max/min over channels, dead channels
# ignored), outlier ratio (max|w| / 99.9th percentile of |w|), kernel type. Computed on the
# folded weights (what the quantizer sees) and, for the range ratio, on the unfolded ones too.

# %%
def kernel_type(conv):
    if conv.groups == conv.in_channels and conv.in_channels > 1:
        return "depthwise"
    if conv.kernel_size == (1, 1):
        return "pointwise"
    return "regular"


def range_ratio(w):
    ch_max = w.abs().flatten(1).amax(1)
    alive = ch_max > 1e-8 * ch_max.max()
    return float(ch_max[alive].max() / ch_max[alive].min()), int((~alive).sum())


def weight_table(model):
    rows = []
    for n, m in model.named_modules():
        if isinstance(m, nn.Conv2d):
            w = m.weight.detach()
            rr, dead = range_ratio(w)
            a = w.abs().flatten().numpy()
            rows.append(dict(layer=n, kind=kernel_type(m), in_ch=m.in_channels, out_ch=m.out_channels,
                             groups=m.groups, kernel=m.kernel_size[0], n_params=w.numel(),
                             max_abs=float(a.max()), range_ratio=rr, dead_channels=dead,
                             outlier_ratio=float(a.max() / np.percentile(a, 99.9))))
    return pd.DataFrame(rows)


def stage4_weights(name):
    fp32 = load_fp32(name)
    folded = weight_table(fold_bn(fp32))
    unfolded = weight_table(fp32)[["layer", "range_ratio", "dead_channels"]]
    unfolded.columns = ["layer", "range_ratio_unfolded", "dead_channels_unfolded"]
    df = folded.merge(unfolded, on="layer")
    df.to_csv(mdir(name) / "weight_ranges.csv", index=False)
    print(df.sort_values("range_ratio", ascending=False).head(5)[["layer", "kind", "range_ratio",
                                                                  "range_ratio_unfolded", "outlier_ratio"]])


for name in MODELS:
    run_stage("weights", name, [mdir(name) / "weight_ranges.csv"], lambda: stage4_weights(name))

# %% [markdown]
# ## Stage 5: per-layer sensitivity scan
# Fake-quantize the weights of one conv at a time (everything else FP32) and measure the top-1
# drop on the fixed scan subset of the test set. Diagnosis only: nothing is selected with it.

# %%
def stage5_sensitivity(name):
    d = mdir(name)
    need(d / "weight_ranges.csv")
    model = fold_bn(load_fp32(name)).to(DEVICE)
    base = evaluate(model, x_scan, y_scan)
    rows = []
    convs = [(n, m) for n, m in model.named_modules() if isinstance(m, nn.Conv2d)]
    for n, m in convs:
        w = m.weight.data.clone()
        row = dict(layer=n)
        for mode, pc in [("per_tensor", False), ("per_channel", True)]:
            m.weight.data = fake_quant_weight(w, per_channel=pc)
            row[f"drop_{mode}"] = base - evaluate(model, x_scan, y_scan)
            m.weight.data = w.clone()
        rows.append(row)
    df = pd.DataFrame(rows).merge(pd.read_csv(d / "weight_ranges.csv"), on="layer")
    df.insert(1, "base_top1_scan", base)
    df.to_csv(d / "sensitivity.csv", index=False)

    overlap, top_ratio, top_drop = topk_overlap(df, "range_ratio", 5, "drop_per_tensor", 10)
    check = dict(n_conv=len(df), n_scan=len(x_scan), base_top1_scan=base,
                 top5_range_ratio=top_ratio, top10_drop_per_tensor=top_drop, overlap=overlap,
                 m3b_match=overlap >= 3,
                 spearman_ratio_vs_drop_per_tensor=spearman(df.range_ratio, df.drop_per_tensor),
                 spearman_ratio_vs_drop_per_channel=spearman(df.range_ratio, df.drop_per_channel),
                 spearman_outlier_vs_drop_per_tensor=spearman(df.outlier_ratio, df.drop_per_tensor))
    print(check)
    save_json(check, d / "m3_check.json")


for name in MODELS:
    run_stage("sensitivity", name, [mdir(name) / "sensitivity.csv", mdir(name) / "m3_check.json"],
              lambda: stage5_sensitivity(name))

# %% [markdown]
# ## Stage 6: QAT with PyTorch FX
# The QConfig is written out in full instead of using a default one (defaults may be per-channel
# or reduced-range). Weights: per-tensor symmetric int8 in [-127, 127]. Activations: per-tensor
# uint8 affine. Both use moving-average min-max observers.
#
# Schedule (paper section 3.1): epoch 0 activation fake-quant off (observers still collect
# ranges), from epoch 1 on, last epoch observers frozen. Weight vs activation FakeQuantize
# modules are told apart by dtype (qint8 vs quint8).

# %%
# The plan said "x86 if available, else fbgemm". Some torch builds have neither (the torch 2.15
# Windows CPU wheel only has onednn), so take the first one this build supports and record it.
QENGINE = [e for e in ["x86", "fbgemm", "onednn", "qnnpack"]
           if e in torch.backends.quantized.supported_engines][0]
torch.backends.quantized.engine = QENGINE
print("quantized engine:", QENGINE, "| supported:", torch.backends.quantized.supported_engines)


def make_qconfig(per_channel):
    act = FakeQuantize.with_args(observer=MovingAverageMinMaxObserver, quant_min=0, quant_max=255,
                                 dtype=torch.quint8, qscheme=torch.per_tensor_affine, reduce_range=False)
    if per_channel:
        w = FakeQuantize.with_args(observer=MovingAveragePerChannelMinMaxObserver, quant_min=-127,
                                   quant_max=127, dtype=torch.qint8, qscheme=torch.per_channel_symmetric,
                                   ch_axis=0, reduce_range=False)
    else:
        w = FakeQuantize.with_args(observer=MovingAverageMinMaxObserver, quant_min=-127, quant_max=127,
                                   dtype=torch.qint8, qscheme=torch.per_tensor_symmetric, reduce_range=False)
    return QConfig(activation=act, weight=w)


def prepare_qat(name, per_channel):
    folded = fold_bn(load_fp32(name)).train()
    return prepare_qat_fx(folded, QConfigMapping().set_global(make_qconfig(per_channel)),
                          example_inputs=(torch.randn(1, 3, IMG, IMG),))


def fake_quants(model, dtype=None):
    return [m for m in model.modules()
            if isinstance(m, FakeQuantize) and (dtype is None or m.dtype == dtype)]


@contextmanager
def observers_frozen(model):
    """Evaluation must not move the observers' ranges (FakeQuantize observes in eval mode too)."""
    fqs = fake_quants(model)
    state = [bool(m.observer_enabled[0]) for m in fqs]
    for m in fqs:
        m.disable_observer()
    try:
        yield
    finally:
        for m, s in zip(fqs, state):
            m.enable_observer(s)


def qat_epoch_hook(model, ep, n_epochs):
    for m in fake_quants(model, torch.quint8):           # activations
        m.enable_fake_quant(ep >= 1)                      # delayed activation quantization
    for m in fake_quants(model, torch.qint8):            # weights: quantized from the start
        m.enable_fake_quant(True)
    if ep == n_epochs - 1:
        for m in fake_quants(model):
            m.disable_observer()                          # freeze ranges for the last epoch
    print(f"  [qat] epoch {ep}: act fake-quant {'on' if ep >= 1 else 'off'}, "
          f"observers {'frozen' if ep == n_epochs - 1 else 'on'}")


def eval_fq(model, x=None, y=None, device=DEVICE):
    with observers_frozen(model):
        return evaluate(model, x_test if x is None else x, y_test if y is None else y, device)


QAT_RUNS = CFG["qat_runs"]   # run name -> learning rate
PRIMARY_QAT = "qat"           # the run used by the claim check


def run_qat(name, per_channel, lr):
    model = prepare_qat(name, per_channel).to(DEVICE)
    hist = train(model, CFG["qat_epochs"], lr, CFG["qat_momentum"], CFG["qat_wd"],
                 CFG["qat_batch"], CFG["qat_amp"], epoch_hook=qat_epoch_hook, eval_fn=eval_fq)
    return model, hist


def load_qat(name, run=PRIMARY_QAT):
    """Rebuild the prepared QAT model of one run from disk, and the converted INT8 model (CPU)."""
    d = mdir(name)
    need(d / f"{run}_prepared.pt", d / f"{run}_metrics.json")
    met = load_json(d / f"{run}_metrics.json")
    prepared = prepare_qat(name, met["per_channel"])
    prepared.load_state_dict(torch.load(d / f"{run}_prepared.pt", map_location="cpu"))
    prepared.eval()
    for m in fake_quants(prepared):
        m.disable_observer()
    torch.backends.quantized.engine = QENGINE
    int8 = convert_fx(copy.deepcopy(prepared))
    return prepared, int8


def stage6_qat(name, run):
    d = mdir(name)
    need(d / "fp32_onnx.json")
    lr = QAT_RUNS[run]
    fp32_top1 = load_json(d / "fp32_onnx.json")["top1_onnx"]
    reset_gpu_peak()
    per_channel, fallback = False, None
    model, hist = run_qat(name, per_channel=False, lr=lr)
    final = hist[-1]
    failed = math.isnan(final["loss"]) or final["test_top1"] < fp32_top1 - CFG["qat_fail_drop"]
    if failed and name == "mobilenet_v2":
        save_json(dict(history=hist, fp32_top1=fp32_top1, lr=lr), d / f"{run}_per_tensor_failed_log.json")
        fallback = (f"per-tensor QAT ended at {final['test_top1']:.2f} top-1 (loss {final['loss']:.4f}), "
                    f"more than {CFG['qat_fail_drop']} points below FP32 {fp32_top1:.2f}: "
                    f"switched to per-channel weights")
        print("  [qat] " + fallback)
        per_channel = True
        model, hist = run_qat(name, per_channel=True, lr=lr)
    peak = peak_gpu_mb()
    model.eval()
    fq_top1 = eval_fq(model)
    torch.save(model.state_dict(), d / f"{run}_prepared.pt")

    cpu_model = copy.deepcopy(model).cpu()
    for m in fake_quants(cpu_model):
        m.disable_observer()
    torch.backends.quantized.engine = QENGINE
    int8 = convert_fx(cpu_model)
    int8_top1 = evaluate(int8, x_test, y_test, "cpu")
    res = dict(run=run, lr=lr, per_channel=per_channel, fallback=fallback, qengine=QENGINE,
               epochs=CFG["qat_epochs"], history=hist, top1_fakequant=fq_top1, top1_int8_torch_cpu=int8_top1,
               drop_int8_torch=fp32_top1 - int8_top1, drop_fakequant=fp32_top1 - fq_top1,
               fp32_top1_onnx=fp32_top1,
               seconds_per_epoch=float(np.mean([h["seconds"] for h in hist])), peak_gpu_mem_mb=peak,
               n_weight_fq=len(fake_quants(model, torch.qint8)), n_act_fq=len(fake_quants(model, torch.quint8)))
    print({k: res[k] for k in ["run", "lr", "per_channel", "top1_fakequant", "top1_int8_torch_cpu"]})
    save_json(res, d / f"{run}_metrics.json")  # written last: marks the stage as done


for name in MODELS:
    for run in QAT_RUNS:
        run_stage(run, name, [mdir(name) / f"{run}_prepared.pt", mdir(name) / f"{run}_metrics.json"],
                  lambda: stage6_qat(name, run))

# %% [markdown]
# ## Stage 7: QAT to ONNX, op counts, kernel check
# (a) the fake-quant (prepared) model as QDQ. The exporter only accepts (quant_min, quant_max) in
# (0, 127), (0, 255), (-128, 127), so the paper's weight range (-127, 127) is rejected. The
# original error is kept in `results/logs/`, then the weight FakeQuantize quant_min is set to
# -128 just for the export. Scale and zero point stay the same, so a weight only changes if its
# integer value was below -127 (counted in `n_weight_ints_below_-127`), and the exported logits
# are compared with the fake-quant model.
# (b) the converted INT8 model.
#
# Then, for every ONNX file, ORT optimizes the graph (ORT_ENABLE_ALL) and saves it; counting
# the op types shows whether integer kernels (QLinearConv etc.) are really used.

# %%
def weight_modules(model):
    return [m for m in model.modules() if hasattr(m, "weight_fake_quant")]


def weight_scale(m):
    """Scale of a module's weight FakeQuantize, shaped to broadcast over the weight."""
    s = m.weight_fake_quant.scale.detach()
    return s.view(-1, *[1] * (m.weight.dim() - 1))


def set_weight_qrange(model, qmin, qmax):
    for fq in fake_quants(model, torch.qint8):
        fq.quant_min, fq.quant_max = qmin, qmax
        fq.activation_post_process.quant_min, fq.activation_post_process.quant_max = qmin, qmax


def stage7_export(name, run, which):
    d = mdir(name)
    prepared, int8 = load_qat(name, run)
    model = prepared if which == "qdq" else int8
    path = d / f"{run}_{which}.onnx"
    info = {}
    try:
        export_onnx(model, path)
    except Exception:
        tb = short_traceback()
        (d / f"{run}_{which}_export_error.txt").write_text(tb)
        path.unlink(missing_ok=True)
        if which != "qdq":
            raise
        # Evidence of the original failure, then retry with quant_min = -128 for the weights.
        (LOGS / f"{run}_export_qdq_original_{name}.txt").write_text(tb)
        below = sum(int((torch.round(m.weight.detach() / weight_scale(m)) < -127).sum())
                    for m in weight_modules(model))
        set_weight_qrange(model, -128, 127)
        export_onnx(model, path)
        info = dict(original_export_failed=True,
                    original_error=[l for l in tb.splitlines() if "Error" in l][-1][:400],
                    weight_quant_min_patched=-128, **{"n_weight_ints_below_-127": below})
    # Exported model vs torch model, on one test batch, through the exact (unoptimized) ORT path.
    xb = preprocess(x_test[:64])
    with torch.no_grad():
        ref = model(xb).numpy()
    out = ort_session(path, exact=True).run(None, {"input": xb.numpy()})[0]
    info.update(max_abs_logit_diff_vs_torch=float(np.abs(out - ref).max()),
                argmax_agreement_vs_torch=float((out.argmax(1) == ref.argmax(1)).mean()))
    acc = evaluate_onnx(path, x_test, y_test)
    acc_exact = evaluate_onnx(path, x_test, y_test, exact=True)
    fp32 = load_json(d / "fp32_onnx.json")
    res = dict(run=run, top1=acc, drop=fp32["top1_onnx"] - acc, top1_exact=acc_exact,
               drop_exact=fp32["top1_onnx"] - acc_exact, size_bytes=path.stat().st_size,
               size_ratio=path.stat().st_size / fp32["size_bytes"], **info)
    print(res)
    save_json(res, d / f"{run}_{which}.json")


def op_counts(graph_path):
    g = onnx.load(str(graph_path))
    return dict(Counter(n.op_type if n.domain in ("", "ai.onnx") else f"{n.domain}:{n.op_type}"
                        for n in g.graph.node))


def summarize_ops(c):
    get = lambda *ks: sum(v for k, v in c.items() if k.split(":")[-1] in ks)
    return dict(int8_conv=get("QLinearConv", "ConvInteger"), float_conv=get("Conv", "FusedConv", "NhwcConv"),
                quantize=get("QuantizeLinear"), dequantize=get("DequantizeLinear"),
                int8_matmul=get("QLinearMatMul", "MatMulInteger", "QGemm"), float_clip=get("Clip"))


def stage7_ops(name):
    d = mdir(name)
    opt_dir = d / "optimized"
    opt_dir.mkdir(exist_ok=True)
    out = {}
    for p in sorted(d.glob("*.onnx")):
        opt = opt_dir / f"{p.stem}_opt.onnx"
        ort_session(p, optimized_path=opt)
        orig, optc = op_counts(p), op_counts(opt)
        out[p.stem] = dict(original=orig, optimized=optc,
                           original_summary=summarize_ops(orig), optimized_summary=summarize_ops(optc))
        print(p.stem, "optimized:", out[p.stem]["optimized_summary"])
    save_json(out, d / "onnx_ops.json")


def stage7_kernel_check(name):
    """Every INT8 ONNX file, two ways, on the scan subset: exact (graph optimizations off, ORT runs
    DequantizeLinear + float ops) vs on-kernel (fused QLinearConv integer kernels). A gap means
    the integer kernels themselves lose accuracy.

    Extra test: the primary QAT model with its weights clamped to +-63 integer units (7-bit),
    no retraining, converted and exported. With uint8 activations, the worst-case sum of two
    products is 2*255*127 = 64770 for 8-bit weights and 2*255*63 = 32130 for 7-bit, against an
    int16 maximum of 32767. If the 8-bit model loses accuracy on-kernel and the 7-bit one does
    not, that points to int16 saturation in the u8 x s8 kernels."""
    d = mdir(name)
    pair = dict(int16_max=2**15 - 1, worst_pair_sum_8bit=2 * 255 * 127, worst_pair_sum_7bit=2 * 255 * 63)
    pair.update(overflows_8bit=pair["worst_pair_sum_8bit"] > pair["int16_max"],
                overflows_7bit=pair["worst_pair_sum_7bit"] > pair["int16_max"])
    try:
        if not RUN_QAT_INT8_EXPORT:
            raise RuntimeError("7-bit clamp test skipped: RUN_QAT_INT8_EXPORT = False")
        prepared, _ = load_qat(name, PRIMARY_QAT)
        n_clamped = n_total = 0
        with torch.no_grad():
            for m in weight_modules(prepared):
                lim = 63 * weight_scale(m)
                n_clamped += int((m.weight.abs() > lim).sum())
                n_total += m.weight.numel()
                m.weight.copy_(torch.maximum(torch.minimum(m.weight, lim), -lim))
        torch.backends.quantized.engine = QENGINE
        export_onnx(convert_fx(copy.deepcopy(prepared)), d / f"{PRIMARY_QAT}_int8_w7clamp.onnx")
        pair.update(w7clamp_fraction_of_weights_clamped=n_clamped / n_total)
    except Exception:
        pair["w7clamp_error"] = short_traceback().splitlines()[-1][:400]
    rows = []
    for p in sorted(d.glob("*.onnx")):
        if p.stem.startswith("fp32"):
            continue
        exact = evaluate_onnx(p, x_scan, y_scan, exact=True)
        kern = evaluate_onnx(p, x_scan, y_scan)
        rows.append(dict(variant=p.stem, top1_exact=exact, top1_on_kernel=kern,
                         kernel_loss=exact - kern, n_scan=len(x_scan)))
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    print(pair)
    save_json(pair, d / "kernel_check.json")
    df.to_csv(d / "kernel_check.csv", index=False)


for name in MODELS:
    d = mdir(name)
    for run in QAT_RUNS:
        # If one QDQ export hung, the next ones would most likely hang too: skip them.
        qdq_hung = [s for s in TIMED_OUT if "_export_qdq_" in s]
        if not RUN_QAT_QDQ_EXPORT:
            qdq_fn = lambda: skip_stage("skipped: RUN_QAT_QDQ_EXPORT = False (this export hung on Kaggle)")
        elif qdq_hung:
            qdq_fn = lambda: skip_stage(f"skipped: an earlier QDQ export hung, see {qdq_hung[0]}")
        else:
            qdq_fn = lambda: stage7_export(name, run, "qdq")
        run_stage(f"{run}_export_qdq", name, [d / f"{run}_qdq.onnx", d / f"{run}_qdq.json"],
                  qdq_fn, timeout=STAGE_TIMEOUT_S)
        if RUN_QAT_INT8_EXPORT:
            int8_fn = lambda: stage7_export(name, run, "int8")
        else:
            int8_fn = lambda: skip_stage("skipped: RUN_QAT_INT8_EXPORT = False (see export_smoke.ipynb)")
        run_stage(f"{run}_export_int8", name, [d / f"{run}_int8.onnx", d / f"{run}_int8.json"],
                  int8_fn, timeout=STAGE_TIMEOUT_S)
    run_stage("onnx_ops", name, [d / "onnx_ops.json"], lambda: stage7_ops(name), timeout=STAGE_TIMEOUT_S)
    run_stage("kernel_check", name, [d / "kernel_check.csv", d / "kernel_check.json"],
              lambda: stage7_kernel_check(name), timeout=STAGE_TIMEOUT_S)

# %% [markdown]
# ## Stage 8: GPU INT8 evidence
# PyTorch's quantized kernels are CPU-only (fbgemm/x86, qnnpack). Running the converted model on
# CUDA is expected to fail; the error text is the evidence.

# %%
def stage8_gpu(name):
    d = mdir(name)
    peak = lambda f: load_json(d / f).get("peak_gpu_mem_mb") if (d / f).exists() else None
    res = dict(cuda_available=torch.cuda.is_available(), peak_gpu_mem_mb_fp32_train=peak("fp32_metrics.json"),
               **{f"peak_gpu_mem_mb_{run}_train": peak(f"{run}_metrics.json") for run in QAT_RUNS})
    if not torch.cuda.is_available():
        res["result"] = "not tested: no CUDA device in this session"
    else:
        _, int8 = load_qat(name)
        try:
            with torch.no_grad():
                int8.to("cuda")(preprocess(x_test[:2]).to("cuda"))
            res["result"] = "ran on CUDA without error"
        except Exception as e:
            res["result"] = "error"
            res["error"] = f"{type(e).__name__}: {e}"
            (d / "gpu_int8_error.txt").write_text(short_traceback())
    print({k: (v[:300] if isinstance(v, str) else v) for k, v in res.items()})
    save_json(res, d / "gpu_int8.json")


for name in MODELS:
    run_stage("gpu_int8", name, [mdir(name) / "gpu_int8.json"], lambda: stage8_gpu(name))

# %% [markdown]
# ## Stage 9: latency benchmark (CPU ONNX Runtime)
# 1 intra-op and 1 inter-op thread, batch 1, fixed seeded input, 50 warm-up runs per model, then
# 5 rounds; in each round every model runs 100 timed calls, models in a shuffled order, so slow
# drift of a shared machine hits all models alike. lscpu is saved again in this same session.

# %%
def bench_targets():
    out = []
    for name in MODELS:
        d = mdir(name)
        for v in ["fp32"] + list(PTQ_VARIANTS) + [f"{run}_{w}" for run in QAT_RUNS for w in ["qdq", "int8"]]:
            if (d / f"{v}.onnx").exists():
                out.append((name, v, d / f"{v}.onnx"))
    return out


def stage9_bench(threads, out_csv):
    (RESULTS / "lscpu_benchmark.txt").write_text(cpu_info_text())
    targets = bench_targets()
    x = np.random.default_rng(SEED).standard_normal((1, 3, IMG, IMG)).astype(np.float32)
    sessions = {(n, v): ort_session(p, threads=threads) for n, v, p in targets}
    for s in sessions.values():
        for _ in range(CFG["bench_warmup"]):
            s.run(None, {"input": x})
    rng = np.random.default_rng(SEED)
    raw = []
    keys = list(sessions)
    for r in range(CFG["bench_rounds"]):
        for i in rng.permutation(len(keys)):
            key, s = keys[i], sessions[keys[i]]
            for _ in range(CFG["bench_runs"]):
                t0 = time.perf_counter()
                s.run(None, {"input": x})
                raw.append(dict(model=key[0], variant=key[1], round=r, ms=(time.perf_counter() - t0) * 1e3))
    raw = pd.DataFrame(raw)
    raw.to_csv(out_csv.with_name(out_csv.stem + "_raw.csv"), index=False)
    g = raw.groupby(["model", "variant"])["ms"]
    df = pd.DataFrame(dict(median_ms=g.median(), p95_ms=g.quantile(0.95), mean_ms=g.mean(), std_ms=g.std(),
                           n=g.size())).reset_index()
    fp32_med = df[df.variant == "fp32"].set_index("model")["median_ms"]
    df["speedup_vs_fp32"] = df.model.map(fp32_med) / df.median_ms
    df["latency_change_pct"] = 100 * (df.median_ms / df.model.map(fp32_med) - 1)
    df["size_bytes"] = [(mdir(m) / f"{v}.onnx").stat().st_size for m, v in zip(df.model, df.variant)]
    df["threads"] = threads
    df.to_csv(out_csv, index=False)
    print(df.to_string(index=False))


def bench_torch():
    """Torch CPU FP32 (folded) vs converted INT8 (fbgemm/x86), same protocol, 1 thread."""
    torch.set_num_threads(1)
    x = torch.from_numpy(np.random.default_rng(SEED).standard_normal((1, 3, IMG, IMG)).astype(np.float32))
    models = {}
    for name in MODELS:
        models[(name, "torch_fp32_folded")] = fold_bn(load_fp32(name)).cpu().eval()
        try:
            models[(name, "torch_qat_int8")] = load_qat(name)[1]
        except Exception as e:
            print(f"  skip torch int8 for {name}: {e}")
    raw = []
    with torch.no_grad():
        for m in models.values():
            for _ in range(CFG["bench_warmup"]):
                m(x)
        for r in range(CFG["bench_rounds"]):
            for key, m in models.items():
                for _ in range(CFG["bench_runs"]):
                    t0 = time.perf_counter()
                    m(x)
                    raw.append(dict(model=key[0], variant=key[1], round=r, ms=(time.perf_counter() - t0) * 1e3))
    torch.set_num_threads(N_CPU)
    g = pd.DataFrame(raw).groupby(["model", "variant"])["ms"]
    df = pd.DataFrame(dict(median_ms=g.median(), p95_ms=g.quantile(0.95), mean_ms=g.mean(), std_ms=g.std())).reset_index()
    df["qengine"] = QENGINE
    df.to_csv(RESULTS / "benchmark_torch.csv", index=False)
    print(df.to_string(index=False))


run_stage("benchmark", "all", [RESULTS / "benchmark.csv"], lambda: stage9_bench(1, RESULTS / "benchmark.csv"))
if RUN_BENCH_4_THREADS:
    run_stage("benchmark_4threads", "all", [RESULTS / "benchmark_4threads.csv"],
              lambda: stage9_bench(4, RESULTS / "benchmark_4threads.csv"))
if RUN_BENCH_TORCH:
    run_stage("benchmark_torch", "all", [RESULTS / "benchmark_torch.csv"], bench_torch)

# %% [markdown]
# ## Stage 10: summary, claim check, figures
# The claim check only applies the frozen thresholds to measured numbers. A difference under
# 0.5 points is a tie. Missing numbers give "n/a" (the stage that should produce them failed).

# %%
TIE = 0.5  # points


def summary_rows():
    """One row per model and variant. Two accuracies for every INT8 model:
    top1 = on-kernel (normal ORT with integer kernels, or the converted PyTorch INT8 model);
    top1_exact = exact (ORT with graph optimizations off, or the fake-quant PyTorch model)."""
    bench = pd.read_csv(RESULTS / "benchmark.csv") if (RESULTS / "benchmark.csv").exists() else None
    cols = ["model", "variant", "backend", "top1", "drop", "top1_exact", "drop_exact",
            "reduce_range", "qat_lr", "size_bytes", "size_ratio"]
    rows = []
    for name in MODELS:
        d = mdir(name)
        if not (d / "fp32_onnx.json").exists():
            continue
        fp32 = load_json(d / "fp32_onnx.json")
        base = fp32["top1_onnx"]
        sub = lambda a: None if a is None else base - a

        def add(variant, backend, top1, top1_exact, size=None, reduce_range=None, qat_lr=None):
            rows.append(dict(model=name, variant=variant, backend=backend, top1=top1, drop=sub(top1),
                             top1_exact=top1_exact, drop_exact=sub(top1_exact), reduce_range=reduce_range,
                             qat_lr=qat_lr, size_bytes=size,
                             size_ratio=None if size is None else size / fp32["size_bytes"]))

        add("fp32", "onnxruntime", base, base, fp32["size_bytes"])
        if (d / "fp32_metrics.json").exists():
            t = load_json(d / "fp32_metrics.json")["top1"]
            add("fp32_torch", "torch", t, t)
        for v in PTQ_VARIANTS:
            if (d / f"{v}.json").exists():
                r = load_json(d / f"{v}.json")
                add(v, "onnxruntime", r["top1"], r.get("top1_exact"), r["size_bytes"], r["reduce_range"])
        for run, lr in QAT_RUNS.items():
            if (d / f"{run}_metrics.json").exists():
                q = load_json(d / f"{run}_metrics.json")
                add(f"{run}_fakequant_torch", "torch", q["top1_fakequant"], q["top1_fakequant"],
                    reduce_range=False, qat_lr=lr)
                add(f"{run}_int8_torch", "torch", q["top1_int8_torch_cpu"], q["top1_fakequant"],
                    reduce_range=False, qat_lr=lr)
            for w in ["qdq", "int8"]:
                if (d / f"{run}_{w}.json").exists():
                    r = load_json(d / f"{run}_{w}.json")
                    add(f"{run}_{w}", "onnxruntime", r["top1"], r.get("top1_exact"), r["size_bytes"],
                        reduce_range=False, qat_lr=lr)
    df = pd.DataFrame(rows, columns=cols)
    if bench is not None and len(df):
        df = df.merge(bench[["model", "variant", "median_ms", "p95_ms", "speedup_vs_fp32"]],
                      on=["model", "variant"], how="left")
    return df


def compare(diff, need_at_least=TIE):
    """diff > 0 means the claim's direction holds. Under TIE points -> tie."""
    if diff is None or pd.isna(diff):
        return "n/a"
    if abs(diff) < TIE:
        return "tie"
    return "match" if diff >= need_at_least else "gap"


def combine(*verdicts):
    if "n/a" in verdicts:
        return "n/a"
    if "gap" in verdicts:
        return "gap"
    return "tie" if "tie" in verdicts else "match"


# Accuracy basis -> which drop column the claim uses.
BASES = {"on_kernel": "drop", "exact": "drop_exact"}


def claim_check(df):
    def val(model, variant, col="drop"):
        if col not in df.columns:  # e.g. no latency columns when the benchmark stage failed
            return None
        r = df[(df.model == model) & (df.variant == variant)]
        return None if r.empty or pd.isna(r[col].iloc[0]) else float(r[col].iloc[0])

    M, R = "mobilenet_v2", "resnet18"
    QAT = f"{PRIMARY_QAT}_int8_torch"  # primary QAT row: converted INT8 (on-kernel), fake-quant (exact)
    QAT_ONNX = [f"{PRIMARY_QAT}_qdq", f"{PRIMARY_QAT}_int8"]
    rows = []

    def add(claim, model, basis, measured, verdict):
        rows.append(dict(claim=claim, model=model, basis=basis, measured=measured, verdict=verdict))

    # M1: size. The QAT QDQ export stores float weights (+ QuantizeLinear on them), so it is not
    # an INT8 file; it is listed in "measured" but left out of the verdict.
    for m in MODELS:
        ratios = {v: val(m, v, "size_ratio") for v in list(PTQ_VARIANTS) + [f"{PRIMARY_QAT}_int8"]}
        ratios = {k: v for k, v in ratios.items() if v is not None}
        worst = max(ratios.values()) if ratios else None
        qdq = val(m, f"{PRIMARY_QAT}_qdq", "size_ratio")
        add("M1 INT8 size <= 0.30x FP32", m, "file size",
            json.dumps({k: round(v, 4) for k, v in ratios.items()}) +
            f"; not in verdict (float weights stored): {PRIMARY_QAT}_qdq={qdq}",
            "n/a" if worst is None else ("match" if worst <= 0.30 else "gap"))
    # M2, on both bases; the _rr0 row compares 8-bit PTQ weights with the 8-bit QAT weights
    for basis, col in BASES.items():
        for pt in ["ptq_pt_minmax", "ptq_pt_minmax_rr0"]:
            pt_m, qat_m, pt_r = val(M, pt, col), val(M, QAT, col), val(R, pt, col)
            d1 = None if None in (pt_m, qat_m) else pt_m - qat_m
            d2 = None if None in (pt_m, pt_r) else pt_m - pt_r
            add(f"M2 PTQ(per-tensor) drop - QAT drop >= 1 pt on MBv2, and R18 PTQ drop < MBv2 PTQ drop [{pt}]",
                M, basis, f"drop_{pt}_mbv2={pt_m}, drop_qat_mbv2={qat_m}, diff={d1}; "
                          f"drop_{pt}_r18={pt_r}, diff={d2}",
                combine(compare(d1, need_at_least=1.0), compare(d2)))
    # M3a, M4: on-kernel numbers (as in the original plan)
    pt_m, pc_m = val(M, "ptq_pt_minmax"), val(M, "ptq_pc_minmax")
    add("M3a per-channel drop < per-tensor drop", M, "on_kernel", f"drop_pt={pt_m}, drop_pc={pc_m}",
        compare(None if None in (pt_m, pc_m) else pt_m - pc_m))
    p = mdir(M) / "m3_check.json"
    if p.exists():
        c = load_json(p)
        add("M3b >= 3 of top-5 range-ratio layers in top-10 sensitivity", M, "sensitivity scan",
            f"overlap={c['overlap']}, spearman(ratio, drop_pt)={c['spearman_ratio_vs_drop_per_tensor']:.3f}",
            "match" if c["overlap"] >= 3 else "gap")
    else:
        add("M3b >= 3 of top-5 range-ratio layers in top-10 sensitivity", M, "sensitivity scan", None, "n/a")
    others = {v: val(M, v) for v in ["ptq_pc_minmax_wclip", "ptq_pc_percentile", "ptq_pc_entropy"]}
    others = {k: v for k, v in others.items() if v is not None}
    best = min(others.values()) if others else None
    add("M4 best of {wclip, percentile, entropy} drop < pc_minmax drop", M, "on_kernel",
        f"drop_pc_minmax={pc_m}, " + ", ".join(f"{k}={v}" for k, v in others.items()),
        compare(None if None in (pc_m, best) else pc_m - best))
    # M5 and E1a, on both bases
    for basis, col in BASES.items():
        for m in MODELS:
            for qat_variant in [QAT] + QAT_ONNX:
                q = val(m, qat_variant, col)
                if q is None and qat_variant != QAT:
                    continue
                ptqs = {v: val(m, v, col) for v in PTQ_VARIANTS}
                diffs = [None if (q is None or d is None) else abs(d) - abs(q) for d in ptqs.values()]
                add(f"M5 QAT closer to FP32 than every PTQ variant [{qat_variant}]", m, basis,
                    f"|drop| qat={q}, ptq=" + json.dumps(ptqs), combine(*[compare(x) for x in diffs]))
        for qat_variant in [QAT] + QAT_ONNX:
            q = val(R, qat_variant, col)
            if q is None and qat_variant != QAT:
                continue
            add(f"E1a ResNet-18 QAT drop <= 2 pts [{qat_variant}]", R, basis, f"drop={q}",
                "n/a" if q is None else ("match" if q <= 2.0 else "gap"))
    # E2 / E3a: latency, verdict on ptq_pc_minmax and the QAT ONNX models that exported
    for m in MODELS:
        for v in ["ptq_pc_minmax"] + QAT_ONNX:
            fp, iq = val(m, "fp32", "median_ms"), val(m, v, "median_ms")
            if iq is None and v != "ptq_pc_minmax":
                continue
            red = None if None in (fp, iq) else 1 - iq / fp
            add(f"E2/E3a INT8 latency >= 10% below FP32 [{v}]", m, "latency",
                f"fp32_median_ms={fp}, int8_median_ms={iq}, reduction={red}",
                "n/a" if red is None else ("match" if red >= 0.10 else "gap"))
    return pd.DataFrame(rows)


def make_figures(df):
    colors = {"mobilenet_v2": "tab:blue", "resnet18": "tab:orange"}
    # 1) latency vs accuracy (paper Fig. 4.1 style)
    sub = df.dropna(subset=["median_ms", "top1"]) if "median_ms" in df else pd.DataFrame()
    if len(sub):
        fig, ax = plt.subplots(figsize=(7, 5))
        for _, r in sub.iterrows():
            ax.scatter(r.median_ms, r.top1, color=colors.get(r.model, "k"),
                       marker="o" if r.variant == "fp32" else ("s" if r.variant.startswith("qat") else "^"))
            ax.annotate(r.variant, (r.median_ms, r.top1), fontsize=7, xytext=(3, 3), textcoords="offset points")
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.xaxis.set_minor_formatter(matplotlib.ticker.ScalarFormatter())
        ax.set_xlabel("latency, ms (median, batch 1, 1 thread, ONNX Runtime CPU)")
        ax.set_ylabel("top-1 accuracy (%)")
        ax.set_title("Latency vs accuracy (circle FP32, triangle PTQ, square QAT)")
        for m, c in colors.items():
            ax.scatter([], [], color=c, label=m)
        ax.legend()
        fig.tight_layout()
        fig.savefig(FIGS / "latency_vs_accuracy.png", dpi=150)
        plt.close(fig)
    # 2) sensitivity vs range ratio
    fig, axes = plt.subplots(1, len(MODELS), figsize=(6 * len(MODELS), 4.5), squeeze=False)
    for ax, m in zip(axes[0], MODELS):
        p = mdir(m) / "sensitivity.csv"
        if not p.exists():
            continue
        s = pd.read_csv(p)
        for kind, mk in [("depthwise", "x"), ("pointwise", "o"), ("regular", "s")]:
            k = s[s.kind == kind]
            ax.scatter(k.range_ratio, k.drop_per_tensor, marker=mk, label=kind, alpha=0.8)
        ax.set_xscale("log")
        ax.set_xlabel("per-channel range ratio (max/min), folded weights")
        ax.set_ylabel("top-1 drop on scan subset (points), per-tensor weight quant of one layer")
        ax.set_title(m)
        ax.legend()
    fig.tight_layout()
    fig.savefig(FIGS / "sensitivity_vs_range_ratio.png", dpi=150)
    plt.close(fig)
    # 3) accuracy bars
    if len(df):
        piv = df.pivot_table(index="variant", columns="model", values=["top1", "top1_exact"])
        piv.columns = [f"{m} {'exact' if v == 'top1_exact' else 'on-kernel'}" for v, m in piv.columns]
        piv = piv[sorted(piv.columns)]
        order = [v for v in df.variant.unique() if v in piv.index]  # order of summary.csv
        ax = piv.loc[order].plot.bar(figsize=(13, 5))
        lo = np.nanmin(piv.values)
        ax.set_ylim(max(0, lo - 5), 100)
        ax.set_ylabel("top-1 accuracy (%)")
        ax.set_title("Top-1 per variant, on-kernel and exact (CIFAR-10 test, %d images)" % len(x_test))
        plt.tight_layout()
        plt.savefig(FIGS / "accuracy_per_variant.png", dpi=150)
        plt.close()


def stage10_summary():
    df = summary_rows()
    df.to_csv(RESULTS / "summary.csv", index=False)
    claims = claim_check(df)
    claims.to_csv(RESULTS / "claim_check.csv", index=False)
    make_figures(df)
    with pd.option_context("display.max_colwidth", 120, "display.width", 200):
        print(df.to_string(index=False))
        print(claims.to_string(index=False))


# Always rebuilt (cheap), so it reflects whatever the earlier stages produced.
for p in [RESULTS / "summary.csv", RESULTS / "claim_check.csv"]:
    p.unlink(missing_ok=True)
run_stage("summary", "all", [RESULTS / "summary.csv", RESULTS / "claim_check.csv"], stage10_summary)

# %% [markdown]
# ## Run status
# Any stage marked failed has its full traceback in `results/logs/`.

# %%
status = load_json(STATUS_FILE)
print(pd.DataFrame([dict(stage=k, **v) for k, v in status.items()]).to_string(index=False))
print("failed stages:", [k for k, v in status.items() if not v["ok"]] or "none")
