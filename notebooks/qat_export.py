# %% [markdown]
# # QAT to ONNX (run AFTER fp2_quantization.ipynb has finished)
# Loads the trained QAT models from the main run's output and exports them to ONNX. Each export
# runs in its own Python process with a hard time limit: on Kaggle the export hung for hours,
# and a hung process is killed from outside (its stack is printed first). Exported models get
# accuracy (exact and on-kernel), op counts, and a latency benchmark next to FP32 and PTQ.
#
# Kaggle: Add Input -> Your Work -> Notebooks -> the main notebook's output. Then Run All.

# %%
import importlib.util, subprocess, sys
_missing = [p for p in ["onnx", "onnxruntime"] if importlib.util.find_spec(p) is None]
if _missing:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *_missing])

# %%
import glob, io, json, os, tempfile, time, warnings
from collections import Counter
from pathlib import Path
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import torch, torch.nn.functional as F, torchvision
import onnx, onnxruntime as ort

IMG, SEED = 128, 42
EXPORT_TIMEOUT_S = 300
MODELS = ["mobilenet_v2", "resnet18"]
N_TEST = int(os.environ.get("FP2_N_TEST") or 10_000)  # smaller only for a local test
BENCH = dict(warmup=50, rounds=5, runs=100) if N_TEST == 10_000 else dict(warmup=5, rounds=2, runs=20)

# Main run's results: found under /kaggle/input on Kaggle, or given by FP2_INPUT_RESULTS locally.
if os.environ.get("FP2_INPUT_RESULTS"):
    IN = Path(os.environ["FP2_INPUT_RESULTS"])
else:
    hits = glob.glob("/kaggle/input/**/mobilenet_v2/qat_prepared.pt", recursive=True)
    assert hits, "main run output not found: add it as an input (Add Input -> Your Work -> Notebooks)"
    IN = Path(hits[0]).parent.parent
OUT = Path(os.environ.get("FP2_QAT_EXPORT_DIR") or "/kaggle/working/qat_export")
LOGS, TMP = OUT / "logs", Path(tempfile.mkdtemp())
for p in (OUT, LOGS):
    p.mkdir(parents=True, exist_ok=True)

N_CPU = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
torch.set_num_threads(N_CPU)
QENGINE = [e for e in ["x86", "fbgemm", "onednn", "qnnpack"] if e in torch.backends.quantized.supported_engines][0]
torch.backends.quantized.engine = QENGINE
QAT_RUNS = json.loads((IN / "config.json").read_text())["CFG"]["qat_runs"]
print("input:", IN, "| output:", OUT, "| torch", torch.__version__, "| engine", QENGINE, "| cpus", N_CPU)

# %% [markdown]
# ## Model code (same as the main notebook)
# Written to a small module, `qat_lib.py`, so the export process can rebuild the model itself:
# the prepared QAT model cannot be pickled and sent to another process.

# %%
QAT_LIB = r'''
import copy, json
from pathlib import Path
import torch, torch.nn as nn, torchvision
from torch.nn.utils.fusion import fuse_conv_bn_eval
from torch.ao.quantization import (FakeQuantize, MovingAverageMinMaxObserver,
                                   MovingAveragePerChannelMinMaxObserver, QConfig, QConfigMapping)
from torch.ao.quantization.quantize_fx import convert_fx, prepare_qat_fx

IMG = 128


def build_model(name):
    if name == "mobilenet_v2":
        m = torchvision.models.mobilenet_v2(weights=None)
        m.classifier[1] = nn.Linear(m.last_channel, 10)
    else:
        m = torchvision.models.resnet18(weights=None)
        m.fc = nn.Linear(m.fc.in_features, 10)
    return m


def fold_bn(model):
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
    return model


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


def load_qat(in_dir, name, run):
    """Trained QAT (fake-quant) model of one run, from the main run's output."""
    d = Path(in_dir) / name
    met = json.loads((d / f"{run}_metrics.json").read_text())
    fp32 = build_model(name)
    fp32.load_state_dict(torch.load(d / "fp32.pt", map_location="cpu"))
    prepared = prepare_qat_fx(fold_bn(fp32).train(), QConfigMapping().set_global(make_qconfig(met["per_channel"])),
                              example_inputs=(torch.randn(1, 3, IMG, IMG),))
    prepared.load_state_dict(torch.load(d / f"{run}_prepared.pt", map_location="cpu"))
    prepared.eval()
    for m in prepared.modules():
        if isinstance(m, FakeQuantize):
            m.disable_observer()
    return prepared


def make_variant(prepared, attempt):
    """qdq_orig: fake-quant model as trained (weights in [-127, 127], expected to be rejected);
    qdq_m128: same, weight quant_min set to -128 for the exporter (scale unchanged);
    int8: converted INT8 model; int8_w7clamp: weights clamped to +-63 integer units, converted."""
    m = copy.deepcopy(prepared)
    if attempt == "qdq_m128":
        for fq in m.modules():
            if isinstance(fq, FakeQuantize) and fq.dtype == torch.qint8:
                fq.quant_min = fq.activation_post_process.quant_min = -128
    if attempt == "int8_w7clamp":
        with torch.no_grad():
            for mod in m.modules():
                if hasattr(mod, "weight_fake_quant"):
                    s = mod.weight_fake_quant.scale.view(-1, *[1] * (mod.weight.dim() - 1))
                    mod.weight.copy_(torch.maximum(torch.minimum(mod.weight, 63 * s), -63 * s))
    if attempt in ("int8", "int8_w7clamp"):
        m = convert_fx(m)
    return m
'''
(TMP / "qat_lib.py").write_text(QAT_LIB)
sys.path.insert(0, str(TMP))
from qat_lib import load_qat, make_variant

# %% [markdown]
# ## Export in a separate, killable process

# %%
CHILD = r'''
import faulthandler, sys, warnings
warnings.filterwarnings("ignore")
in_dir, name, run, attempt, dst, timeout, engine, lib_dir = sys.argv[1:9]
faulthandler.dump_traceback_later(int(timeout) - 10, exit=True)  # print the stuck stack, then exit
sys.path.insert(0, lib_dir)
import torch
torch.backends.quantized.engine = engine
from qat_lib import IMG, load_qat, make_variant
model = make_variant(load_qat(in_dir, name, run), attempt)
kw = dict(opset_version=13, input_names=["input"], output_names=["logits"],
          dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}})
x = torch.randn(1, 3, IMG, IMG)
try:
    torch.onnx.export(model, (x,), dst, dynamo=False, **kw)
except TypeError as e:
    if "dynamo" not in str(e):
        raise
    torch.onnx.export(model, (x,), dst, **kw)
print("EXPORT OK")
'''
CHILD_PATH = TMP / "export_child.py"
CHILD_PATH.write_text(CHILD)


def cut(text, head=60, tail=25, width=300):
    lines = [l[:width] for l in text.splitlines()]
    if len(lines) > head + tail:
        lines = lines[:head] + [f"...[{len(lines) - head - tail} lines cut]"] + lines[-tail:]
    return "\n".join(lines)


def export_in_subprocess(name, run, attempt, dst):
    """Returns (status, seconds); status is ok / error / hang. Child output saved to logs/."""
    t0 = time.time()
    cmd = [sys.executable, str(CHILD_PATH), str(IN), name, run, attempt, str(dst),
           str(EXPORT_TIMEOUT_S), QENGINE, str(TMP)]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=EXPORT_TIMEOUT_S + 30)
        out = r.stdout + r.stderr
        status = "ok" if ("EXPORT OK" in r.stdout and Path(dst).exists()) else ("hang" if "Timeout (" in out else "error")
    except subprocess.TimeoutExpired as e:
        status, out = "hang (killed)", f"{e.stdout or ''}{e.stderr or ''}"
    (LOGS / f"{name}_{run}_{attempt}.txt").write_text(cut(out))
    if status != "ok":
        Path(dst).unlink(missing_ok=True)
    return status, round(time.time() - t0, 1)

# %% [markdown]
# ## Data and ONNX helpers (same preprocessing as the main notebook)

# %%
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load_test():
    """Full CIFAR-10 test set. Hugging Face mirror first (fast), torchvision as fallback."""
    try:
        import urllib.request
        from PIL import Image
        path = TMP / "test.parquet"
        urllib.request.urlretrieve("https://huggingface.co/datasets/uoft-cs/cifar10/resolve/main/"
                                   "plain_text/test-00000-of-00001.parquet", path)
        df = pd.read_parquet(path)
        x = np.stack([np.array(Image.open(io.BytesIO(b["bytes"])).convert("RGB")) for b in df["img"]])
        y, src = df["label"].to_numpy(), "huggingface"
    except Exception as e:
        print("HF mirror failed:", repr(e)[:200])
        ds = torchvision.datasets.CIFAR10(str(TMP / "data"), train=False, download=True)
        x, y, src = ds.data, np.array(ds.targets), "torchvision"
    assert x.shape == (10_000, 32, 32, 3)
    print("test set from", src)
    return torch.from_numpy(x).permute(0, 3, 1, 2).contiguous(), torch.from_numpy(y)


def preprocess(x_uint8):
    x = F.interpolate(x_uint8.float() / 255, size=(IMG, IMG), mode="bilinear", align_corners=False)
    return (x - MEAN) / STD


def session(path, exact=False, threads=None, optimized_path=None):
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads or N_CPU
    so.inter_op_num_threads = threads or 1
    so.graph_optimization_level = (ort.GraphOptimizationLevel.ORT_DISABLE_ALL if exact
                                   else ort.GraphOptimizationLevel.ORT_ENABLE_ALL)
    if optimized_path:
        so.optimized_model_filepath = str(optimized_path)
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def evaluate_onnx(path, exact):
    t0, sess, correct = time.time(), session(path, exact=exact), 0
    for i in range(0, len(x_test), 250):
        logits = sess.run(None, {"input": preprocess(x_test[i:i + 250]).numpy()})[0]
        correct += int((logits.argmax(1) == y_test[i:i + 250].numpy()).sum())
    acc = 100.0 * correct / len(x_test)
    print(f"    eval {Path(path).name} ({'exact' if exact else 'on-kernel'}): {acc:.2f}% in {time.time() - t0:.0f}s", flush=True)
    return acc


def op_summary(path):
    opt = TMP / (Path(path).stem + "_opt.onnx")
    session(path, optimized_path=opt)
    c = Counter(n.op_type for n in onnx.load(str(opt)).graph.node)
    return dict(int8_conv=c["QLinearConv"], float_conv=c["Conv"], quantize=c["QuantizeLinear"],
                dequantize=c["DequantizeLinear"], float_clip=c["Clip"])


x_test, y_test = load_test()
x_test, y_test = x_test[:N_TEST], y_test[:N_TEST]

# %% [markdown]
# ## Export and evaluate every trained QAT model

# %%
rows = []
for name in MODELS:
    fp32_top1 = json.loads((IN / name / "fp32_onnx.json").read_text())["top1_onnx"]
    fp32_size = (IN / name / "fp32.onnx").stat().st_size
    for run in QAT_RUNS:
        if not (IN / name / f"{run}_prepared.pt").exists():
            print("no trained model for", name, run)
            continue
        prepared = load_qat(IN, name, run)
        for attempt in ["qdq_orig", "qdq_m128", "int8"] + (["int8_w7clamp"] if run == "qat" else []):
            tag = f"{name}_{run}_{attempt}"
            dst = OUT / f"{tag}.onnx"
            status, secs = export_in_subprocess(name, run, attempt, dst)
            row = dict(model=name, run=run, attempt=attempt, export=status, export_seconds=secs, log=f"logs/{tag}.txt")
            print(f"{tag}: export {status} in {secs}s", flush=True)
            if status == "ok":
                model = make_variant(prepared, attempt)  # same model, built here for the logit check
                xb = preprocess(x_test[:64])
                with torch.no_grad():
                    ref = model(xb).numpy()
                out = session(dst, exact=True).run(None, {"input": xb.numpy()})[0]
                top1, top1_exact = evaluate_onnx(dst, exact=False), evaluate_onnx(dst, exact=True)
                row.update(max_abs_logit_diff_vs_torch=float(np.abs(out - ref).max()),
                           argmax_agreement_vs_torch=float((out.argmax(1) == ref.argmax(1)).mean()),
                           top1=top1, drop=fp32_top1 - top1, top1_exact=top1_exact, drop_exact=fp32_top1 - top1_exact,
                           kernel_loss=top1_exact - top1, size_ratio=dst.stat().st_size / fp32_size, **op_summary(dst))
            rows.append(row)
            pd.DataFrame(rows).to_csv(OUT / "qat_export.csv", index=False)  # saved after every attempt

print(pd.DataFrame(rows).drop(columns=["log"]).to_string(index=False))

# %% [markdown]
# ## Latency: exported QAT models next to FP32 and PTQ (same protocol as the main notebook)
# 1 thread, batch 1, seeded input, warm-up, rounds with shuffled model order. Compare within
# this table only (a different session from the main run's benchmark).

# %%
targets = []
for name in MODELS:
    for v in ["fp32", "ptq_pc_minmax", "ptq_pc_minmax_rr0"]:
        if (IN / name / f"{v}.onnx").exists():
            targets.append((name, v, IN / name / f"{v}.onnx"))
    for r in rows:
        if r["model"] == name and r["export"] == "ok" and r["attempt"] != "int8_w7clamp":
            targets.append((name, f"{r['run']}_{r['attempt']}", OUT / f"{name}_{r['run']}_{r['attempt']}.onnx"))
x = np.random.default_rng(SEED).standard_normal((1, 3, IMG, IMG)).astype(np.float32)
sessions = {(n, v): session(p, threads=1) for n, v, p in targets}
for s in sessions.values():
    for _ in range(BENCH["warmup"]):
        s.run(None, {"input": x})
rng, raw, keys = np.random.default_rng(SEED), [], list(sessions)
for rnd in range(BENCH["rounds"]):
    for i in rng.permutation(len(keys)):
        for _ in range(BENCH["runs"]):
            t0 = time.perf_counter()
            sessions[keys[i]].run(None, {"input": x})
            raw.append(dict(model=keys[i][0], variant=keys[i][1], ms=(time.perf_counter() - t0) * 1e3))
g = pd.DataFrame(raw).groupby(["model", "variant"])["ms"]
bench = pd.DataFrame(dict(median_ms=g.median(), p95_ms=g.quantile(0.95), mean_ms=g.mean(), std_ms=g.std())).reset_index()
fp = bench[bench.variant == "fp32"].set_index("model")["median_ms"]
bench["speedup_vs_fp32"] = bench.model.map(fp) / bench.median_ms
bench.to_csv(OUT / "benchmark_qat_export.csv", index=False)
print(bench.to_string(index=False))
