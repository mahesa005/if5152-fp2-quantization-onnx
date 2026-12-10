# IF5152 FP2, track E1: Quantization and ONNX

Reproducibility study of Jacob et al., CVPR 2018, *Quantization and Training of Neural Networks
for Efficient Integer-Arithmetic-Only Inference*. FP32 vs INT8 post-training quantization (PTQ,
ONNX Runtime) vs INT8 quantization-aware training (QAT, PyTorch FX) on MobileNetV2 (main) and
ResNet-18 (control), CIFAR-10 resized to 128x128, benchmarked on CPU ONNX Runtime.

Everything is in one notebook: `notebooks/fp2_quantization.ipynb`.

## Repo layout

```
notebooks/fp2_quantization.py     notebook source (# %% cells), edit this one
notebooks/fp2_quantization.ipynb  built from the .py by tools/py_to_ipynb.py; upload this to Kaggle
tools/py_to_ipynb.py              .py -> .ipynb converter
docs/ai-audit-log.md              AI-tool audit log
docs/differences-from-paper.md    where this setup differs from the paper, and why
docs/spec.md                      assignment spec (placeholder)
results/                          written by the notebook (csv, json, png, logs; no weights, no .onnx)
requirements.txt                  pinned versions (see "Versions" below)
```

## Pipeline stages

Each stage writes under `results/` and is skipped on a re-run if its outputs exist. A failing
stage writes its traceback to `results/logs/<stage>_<model>.txt`, and the run continues with the
stages that do not need its output. `results/stage_status.json` lists every stage, ok/failed
and its time.

| # | Stage | Main outputs (per model in `results/<model>/`) |
| --- | --- | --- |
| 0 | Environment audit: versions, GPU, CPU flags (VNNI), pip freeze. No VNNI -> PTQ `reduce_range=True` | `results/env.json`, `lscpu.txt`, `nvidia_smi.txt`, `pip_freeze.txt` |
| 1 | FP32 fine-tune from ImageNet weights | `fp32.pt`, `fp32_metrics.json` |
| 2 | Fold BN into conv, check logits, export FP32 ONNX (opset 13), check ORT logits, accuracy | `fp32.onnx`, `fp32_onnx.json` |
| 3 | PTQ with ORT `quantize_static` (QDQ), 5 variants with the VNNI-based `reduce_range` rule, plus `ptq_pt_minmax_rr0` and `ptq_pc_minmax_rr0` (always 8-bit weights, like QAT). Each gets an on-kernel and an exact accuracy | `ptq_*.onnx`, `ptq_*.json` |
| 4 | Weight analysis: per-channel range ratio, outlier ratio, kernel type (folded and unfolded) | `weight_ranges.csv` |
| 5 | Sensitivity scan: fake-quantize one conv at a time, per-tensor and per-channel | `sensitivity.csv`, `m3_check.json` |
| 6 | QAT with FX (`prepare_qat_fx`, `convert_fx`), delayed activation quantization. Two runs from `CFG["qat_runs"]`: `qat` (lr 1e-3, primary, used by the claim check) and `qat_lr1e-4` (sensitivity) | `<run>_prepared.pt`, `<run>_metrics.json` |
| 7 | QAT to ONNX per run: (a) fake-quant model as QDQ (the original export error is kept in `results/logs/<run>_export_qdq_original_<model>.txt`, then the weight quant_min is set to -128 for the export and the logits are checked), (b) converted INT8 model; op counts of ORT-optimized graphs; kernel check (exact vs on-kernel accuracy for every INT8 ONNX file, plus the 7-bit weight-clamp test and the int16 pair-sum numbers) | `<run>_qdq.onnx`/`.json`, `<run>_int8.onnx`/`.json`, `onnx_ops.json`, `kernel_check.csv`, `kernel_check.json` |
| 8 | GPU INT8 evidence (run converted INT8 on CUDA, keep the error) | `gpu_int8.json` |
| 9 | Latency benchmark, ORT CPU, 1 thread, batch 1, interleaved rounds | `results/benchmark.csv`, `benchmark_raw.csv`, `lscpu_benchmark.txt`, `benchmark_torch.csv` |
| 10 | Summary, claim check against the frozen thresholds, figures. `summary.csv` has `top1` (on-kernel) and `top1_exact` per row; `claim_check.csv` has a `basis` column and computes M2, M5 and E1a on both | `results/summary.csv`, `claim_check.csv`, `figures/*.png` |

"Exact" means ORT with graph optimizations off (DequantizeLinear + float ops, an exact float
simulation of the quantized model) or, for the PyTorch QAT model, the fake-quant model.
"On-kernel" means normal ORT (fused integer kernels) or the converted PyTorch INT8 model.
The first code cell installs `onnx` and `onnxruntime` only if they are missing.

## Run on Kaggle (the real run)

1. Go to kaggle.com -> Create -> New Notebook.
2. File -> Import Notebook -> upload `notebooks/fp2_quantization.ipynb`.
3. Right panel, Session options: Accelerator = **GPU T4 x2** (or any GPU), Internet = **On**.
   Internet is needed to download CIFAR-10 and the ImageNet weights. Kaggle usually asks for a
   phone-verified account before it allows GPU and Internet.
4. Check the run works first: in the first code cell keep `SMOKE = True`, click **Run All**.
   This takes a few minutes. At the end, the "Run status" cell should say `failed stages: none`
   (or list what failed; open the file in `/kaggle/working/results/logs/`).
5. Delete the smoke results, so the full run does not skip stages:
   add a cell with `!rm -rf /kaggle/working/results` and run it, then delete that cell.
6. Set `SMOKE = False` in the first code cell. Click **Save Version** -> **Save & Run All
   (Commit)**. This runs in the background; the browser can be closed.
7. When the version finishes, open it -> **Output** tab. Everything is under `results/`.
   Download `results/` (there is a download-all button) and copy it into this repo's
   `results/` folder. The `.pt` and `.onnx` files are ignored by git.
8. Also download the executed notebook (File -> Download) and replace
   `notebooks/fp2_quantization.ipynb` with it, so the repo has a notebook with saved outputs.

The session limit and GPU quota are Kaggle's; check them before starting. The expected run
time is in "Timing" below.

## Run locally (what was used for testing)

```powershell
python -m venv C:\Users\Mahesa\fp2-work\venv
C:\Users\Mahesa\fp2-work\venv\Scripts\pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
C:\Users\Mahesa\fp2-work\venv\Scripts\pip install -r requirements.txt nbconvert ipykernel
# keep data and results outside OneDrive
$env:FP2_DATA_DIR = "C:\Users\Mahesa\fp2-work\data"
$env:FP2_RESULTS_DIR = "C:\Users\Mahesa\fp2-work\results_smoke"
C:\Users\Mahesa\fp2-work\venv\Scripts\python tools\py_to_ipynb.py
cd notebooks
C:\Users\Mahesa\fp2-work\venv\Scripts\jupyter nbconvert --to notebook --execute --inplace `
    --ExecutePreprocessor.timeout=-1 fp2_quantization.ipynb
```

`FP2_FORCE_FAIL=<stage>` (comma-separated) makes those stages raise on purpose; it is only for
testing the error handling.

To change the notebook: edit `notebooks/fp2_quantization.py`, then run
`python tools/py_to_ipynb.py`.

Local-test note: the official CIFAR-10 server was too slow from the test machine, so the local
smoke test read CIFAR-10 rebuilt from the Hugging Face mirror (`uoft-cs/cifar10`, same images and
order), with torchvision's md5 check switched off by a `sitecustomize.py` on `PYTHONPATH`. None of
this is in the repo or the notebook; on Kaggle the notebook downloads CIFAR-10 normally.

## Versions

- `requirements.txt` now holds the versions of the **local smoke test** (torch 2.15.0+cpu,
  torchvision 0.29.2, onnx 1.23.2, onnxruntime 1.32.0, numpy 2.5.4, pandas 3.1.2,
  matplotlib 3.11.2, Python 3.12.4, Windows 11).
- The **Kaggle run** uses whatever Kaggle has installed. The notebook writes them to
  `results/env.json` and `results/pip_freeze.txt`. After the Kaggle run, open
  `results/pip_freeze.txt`, find the lines for `torch`, `torchvision`, `onnx`, `onnxruntime`,
  `numpy`, `pandas`, `matplotlib`, and paste them into `requirements.txt` in place of the local
  ones (keep the comment, change it to say "from the Kaggle run").

## Timing

Measured (local, CPU, `SMOKE = True`, 2,000 training images, 12 threads): FP32 fine-tune about
40 s per epoch, QAT 55 to 108 s per epoch, whole smoke run about 13 minutes.

Estimate for the full run on a Kaggle T4 (not measured): FP32 about 1 min per epoch, QAT
2 to 4 min per epoch, two QAT runs per model, so training about 45 to 70 min for both models.
The CPU stages (ONNX evaluation on 10,000 images per variant, on-kernel and exact, kernel check,
INT8 torch evaluation, benchmark) are likely another 1 to 2 hours on Kaggle's 4 CPU cores.
Total roughly 2 to 3.5 hours.

## Things found while building it (details in `docs/ai-audit-log.md`)

- torch 2.15: `torch.ao.quantization` (FX QAT) still works but is deprecated. The Windows CPU
  wheel has only the `onednn` quantized engine; the notebook picks the first of x86, fbgemm,
  onednn, qnnpack that exists and records it.
- Exporting the fake-quant QAT model fails: the exporter only accepts (quant_min, quant_max) in
  (0, 127), (0, 255), (-128, 127), and the paper's weight range is (-127, 127). The notebook
  keeps that error as evidence and then exports with quant_min = -128 (same scale and zero
  point). The converted INT8 model also exports (`qat_int8.onnx`).
- ORT fuses QDQ Conv (with float bias) into `QLinearConv` (52/52 convs in MobileNetV2,
  20/20 in ResNet-18), see `onnx_ops.json`.
- `kernel_check.csv` compares each INT8 ONNX model run as a float simulation (graph optimizations
  off) against integer kernels (optimizations on). On the local CPU (no VNNI) the MobileNetV2 QAT
  models lost 19 to 30 points only on integer kernels, while all PTQ variants, including the
  8-bit-weight `_rr0` ones, lost at most about 3 (noise on 200 images). So 8-bit weights alone
  do not explain it; the cause is still open. Smoke-run numbers, small subsets; the Kaggle run
  measures it properly.
