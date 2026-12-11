# IF5152 FP2, track E1: Quantization and ONNX

Reproducibility study of Jacob et al., CVPR 2018, *Quantization and Training of Neural Networks
for Efficient Integer-Arithmetic-Only Inference*. FP32 vs INT8 post-training quantization (PTQ,
ONNX Runtime) vs INT8 quantization-aware training (QAT, PyTorch FX) on MobileNetV2 (main) and
ResNet-18 (control), CIFAR-10 resized to 128x128, benchmarked on CPU ONNX Runtime.

Report draft: `reports/report-draft.md`. Results: `results/` (from the full Kaggle run).

## Repo layout

```
notebooks/fp2_quantization.py      main notebook source (# %% cells), edit this one
notebooks/fp2_quantization.ipynb   built from the .py by tools/py_to_ipynb.py; upload this to Kaggle
notebooks/if5152-fp2-track-e1.ipynb  the main notebook as executed on Kaggle (saved outputs)
notebooks/qat_export.py/.ipynb     second notebook: exports the trained QAT models to ONNX (run after the main one)
notebooks/export_smoke.py/.ipynb   small test of the ONNX exports on untrained models (killable processes)
tools/py_to_ipynb.py               .py -> .ipynb converter (python tools/py_to_ipynb.py [file.py])
docs/ai-audit-log.md               AI-tool audit log
docs/differences-from-paper.md     where this setup differs from the paper, and why
docs/spec.md                       assignment spec (placeholder)
reports/report-draft.md            report draft (markdown)
results/                           outputs of the full run (csv, json, png, logs; no weights, no .onnx)
requirements.txt                   versions of the Kaggle run (local versions in its comment)
```

## What ran where (the full run)

| Stages | Where | Notes |
| --- | --- | --- |
| 0-7: env audit, FP32 fine-tune, BN fold + FP32 ONNX, 7 PTQ variants, weight analysis, sensitivity scan, 2 QAT runs per model, op counts, kernel check | Kaggle, Tesla T4 GPU, 4-core Xeon @ 2.00GHz without VNNI, torch 2.11.0+cu130, ORT 1.32.0 | `SMOKE = False`; the QAT ONNX export stages were switched off (see below) and show as "skipped" in `stage_status.json` |
| 8: GPU INT8 | Kaggle | running the converted INT8 model on CUDA killed the Python kernel; evidence in `results/gpu_int8_kaggle_crash.txt` |
| QAT to ONNX (`qat_export.ipynb`): export, accuracy, op counts, latency of the QAT models | local laptop, on the full-run models | `results/qat_export/`; a Kaggle run of it used the smoke models by mistake and is kept only for its export status (`results/qat_export_kaggle_smoke_input/`) |
| 9-10: ORT and torch latency benchmark, summary, claim check, figures | local laptop (Windows 11, AMD Ryzen 5 7535HS, torch 2.15.0+cpu, ORT 1.32.0) on the Kaggle results | finished stages were skipped; `results/lscpu_benchmark.txt` names the benchmark CPU; `results/config_kaggle.json` and `data_indices_kaggle.json` are the Kaggle originals |

QAT to ONNX: on Kaggle the export of the fake-quant QAT model hung for hours (twice, at the same
line), and a thread-based time limit could not stop it. The main notebook therefore has two
switches, `RUN_QAT_QDQ_EXPORT` and `RUN_QAT_INT8_EXPORT`, both `False`. The exports are done by
`notebooks/qat_export.ipynb`, which runs every export in a separate process that is killed after
5 minutes (its stack is saved), then measures exact and on-kernel accuracy, op counts and latency.

## Pipeline stages (main notebook)

Each stage writes under `results/` and is skipped on a re-run if its outputs exist. A failing
stage writes its traceback to `results/logs/<stage>_<model>.txt`, and the run continues.
`results/stage_status.json` lists every stage, ok/failed and its time.

| # | Stage | Main outputs (per model in `results/<model>/`) |
| --- | --- | --- |
| 0 | Environment audit: versions, GPU, CPU flags (VNNI), pip freeze. No VNNI -> PTQ `reduce_range=True` | `results/env.json`, `lscpu.txt`, `nvidia_smi.txt`, `pip_freeze.txt` |
| 1 | FP32 fine-tune from ImageNet weights | `fp32.pt`, `fp32_metrics.json` |
| 2 | Fold BN into conv, check logits, export FP32 ONNX (opset 13), check ORT logits, accuracy | `fp32.onnx`, `fp32_onnx.json` |
| 3 | PTQ with ORT `quantize_static` (QDQ): 5 variants with the VNNI rule for `reduce_range`, plus `ptq_pt_minmax_rr0` and `ptq_pc_minmax_rr0` (always 8-bit weights). Exact and on-kernel accuracy each | `ptq_*.onnx`, `ptq_*.json` |
| 4 | Weight analysis: per-channel range ratio, outlier ratio, kernel type (folded and unfolded) | `weight_ranges.csv` |
| 5 | Sensitivity scan: fake-quantize one conv at a time, per-tensor and per-channel | `sensitivity.csv`, `m3_check.json` |
| 6 | QAT with FX, delayed activation quantization; runs `qat` (lr 1e-3, used by the claim check) and `qat_lr1e-4` | `<run>_prepared.pt`, `<run>_metrics.json` |
| 7 | QAT to ONNX (switched off, see above); op counts of ORT-optimized graphs; kernel check (exact vs on-kernel for every INT8 ONNX file, int16 pair-sum numbers) | `onnx_ops.json`, `kernel_check.csv`, `kernel_check.json` |
| 8 | GPU INT8 evidence | `gpu_int8.json` |
| 9 | Latency benchmark, ORT CPU, 1 thread, batch 1, 50 warm-up, 5 rounds x 100 runs, shuffled order | `results/benchmark.csv`, `benchmark_raw.csv`, `benchmark_torch.csv`, `lscpu_benchmark.txt` |
| 10 | Summary, claim check against the frozen thresholds, figures | `results/summary.csv`, `claim_check.csv`, `figures/*.png` |

"Exact" = ORT with graph optimizations off (DequantizeLinear + float ops) or, for the PyTorch QAT
model, the fake-quant model. "On-kernel" = normal ORT (fused integer kernels) or the converted
PyTorch INT8 model. The first code cell installs `onnx`/`onnxruntime` only if they are missing.

## Run on Kaggle

Main notebook:
1. Create -> New Notebook -> File -> Import Notebook -> `notebooks/fp2_quantization.ipynb`.
2. In the config cell set **`SMOKE = False`** (the file's default is `True`, a short pipeline test).
3. Right panel: Accelerator = **GPU T4**, Internet = **On** (CIFAR-10 and ImageNet weights are
   downloaded; Kaggle usually requires a phone-verified account).
4. Save Version -> Save & Run All (Commit). In the log, check `device: cuda | smoke: False` and
   that the first FP32 epoch takes about 30-45 s; a CPU session takes over 15 min per epoch.
5. Output tab -> download `results/`.

QAT export notebook (after the main run): new notebook -> import `notebooks/qat_export.ipynb` ->
Add Input -> Your Work -> Notebooks -> the main notebook -> Accelerator None, Internet On ->
Run All. Outputs in `/kaggle/working/qat_export/` (`qat_export.csv`, `benchmark_qat_export.csv`,
`logs/`).

## Run locally

```powershell
python -m venv C:\Users\Mahesa\fp2-work\venv
C:\Users\Mahesa\fp2-work\venv\Scripts\pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
C:\Users\Mahesa\fp2-work\venv\Scripts\pip install onnx onnxruntime numpy pandas matplotlib nbformat nbconvert ipykernel
$env:FP2_DATA_DIR = "C:\Users\Mahesa\fp2-work\data"           # keep data outside OneDrive
$env:FP2_RESULTS_DIR = "C:\Users\Mahesa\fp2-work\results_smoke"
C:\Users\Mahesa\fp2-work\venv\Scripts\python tools\py_to_ipynb.py
cd notebooks
C:\Users\Mahesa\fp2-work\venv\Scripts\jupyter nbconvert --to notebook --execute --inplace `
    --ExecutePreprocessor.timeout=-1 fp2_quantization.ipynb
```

Test hooks: `FP2_FORCE_FAIL=<stage>` / `FP2_FORCE_HANG=<stage>` make stages fail or hang on
purpose; `FP2_STAGE_TIMEOUT` overrides the time limit. Local smoke tests read CIFAR-10 rebuilt
from the Hugging Face mirror with torchvision's md5 check switched off by a local
`sitecustomize.py` (not in the repo); on Kaggle the notebook downloads CIFAR-10 normally.

## Timing (measured)

Kaggle T4: FP32 fine-tune 32-45 s/epoch (MobileNetV2) and 25 s/epoch (ResNet-18); QAT about
102 s/epoch (MobileNetV2) and 72 s/epoch (ResNet-18). Peak GPU memory: FP32 1,645 / 746 MB,
QAT about 2,950 / 1,500 MB. Stages 0-7 finished at about 5,810 s (1 h 37 min) into the run,
including the CIFAR-10 download.

## Findings while building it (details in `docs/ai-audit-log.md`)

- torch 2.15 on Windows only has the `onednn` quantized engine (Kaggle's torch 2.11 has x86,
  fbgemm, onednn, qnnpack); `torch.ao.quantization` FX QAT is deprecated but works.
- The exporter rejects the paper's weight range: "ONNX allows only (0, 127), (0, 255) and
  (-128, 127). Got (-127, 127)". With quant_min = -128 the export works. It hung twice inside the
  long Kaggle notebook process, but in a fresh process every export finished in 5-10 s on Kaggle
  too (`results/qat_export_kaggle_smoke_input/`).
- QAT models in ONNX Runtime (`results/qat_export/`, full-run models, run on the laptop): about
  95% top-1 on both models; ResNet-18 QAT INT8 is 1.83x faster than FP32, MobileNetV2 QAT INT8 is
  slower (0.78x) because 35 ReLU6 `Clip` nodes stay in float.
- ORT fuses QDQ Conv (with float bias) into `QLinearConv`: 52/52 convs in MobileNetV2, 20/20 in
  ResNet-18 (`onnx_ops.json`).
- Running the converted PyTorch INT8 model on CUDA crashes the Python process on Kaggle.
- On the local laptop (onednn) the QAT INT8 MobileNetV2 lost about 20 points only on integer
  kernels; on Kaggle (x86 engine) the loss was 0.03 points. Backend-specific, not a property of QAT.
