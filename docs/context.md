# Project context (hand-over for another assistant)

IF5152 Final Project 2 (reproducibility), track E1: Quantization and ONNX. Student: Mahesa
(ITB Informatics, NIM 13523140). Deadline: Fri 11 Dec 2026, 23:59 WIB. Closed-book written exam
on 15 Dec, so the student must be able to explain every part.

Repo: `github.com/mahesa005/if5152-fp2-quantization-onnx` (private), branch `master`.
Everything below is backed by files in the repo; numbers come from `results/`.

## 1. The assignment

Paper: Jacob et al., CVPR 2018, *Quantization and Training of Neural Networks for Efficient
Integer-Arithmetic-Only Inference*. Track E1 asks for FP32 vs INT8 PTQ vs INT8 QAT on ResNet-18 /
MobileNetV2 (CIFAR-10 or ImageNette), export to ONNX Runtime, benchmark of latency, size and
accuracy. Mandatory ablation: FP32 vs PTQ vs QAT accuracy and latency on CPU ONNX Runtime, plus a
diagnosis of quantization-sensitive layers. Known friction: fbgemm (x86) vs qnnpack (ARM); no INT8
speedup on GPU without TensorRT.

Report: 4-6 pages with paper claim summary, environment and implementation gap, replication
results or failure analysis, ablation, AI-tool audit. A negative result is rewarded if the root
cause is isolated with evidence. Rubric: execution and rigor 30%, root-cause analysis 30%,
ablation 20%, AI-tool audit 10%, clarity 10%. Repo rules: private repo, pinned requirements,
`.gitignore` for data/weights/onnx/zip, notebooks with saved outputs, README with exact commands.

## 2. Frozen decisions (planned in a chat before any code)

- Models: MobileNetV2 (main), ResNet-18 (control); torchvision ImageNet weights, new 10-class head.
- Data: CIFAR-10 full train/test, resized to 128x128, ImageNet normalization, random crop + flip.
  200 calibration images (train), 2,000-image sensitivity scan subset (test). Seed 42.
- FP32 fine-tune: 5 epochs, batch 128, SGD lr 0.01, momentum 0.9, wd 5e-4, cosine, AMP.
- QAT: PyTorch FX (`prepare_qat_fx`, `convert_fx`) on the BN-folded model; 4 epochs, batch 128,
  SGD momentum 0.9, cosine, no AMP. Weights per-tensor symmetric int8 in [-127, 127], activations
  per-tensor uint8, moving-average min-max observers, `reduce_range=False`. Activation fake-quant
  off in epoch 0, observers frozen in the last epoch. Fallback to per-channel weights if
  MobileNetV2 per-tensor QAT fails (it did not fail).
- PTQ: ONNX Runtime `quantize_static`, QDQ, weights int8 symmetric, activations uint8. Variants:
  `ptq_pt_minmax`, `ptq_pc_minmax`, `ptq_pc_percentile` (99.999), `ptq_pc_entropy`,
  `ptq_pc_minmax_wclip` (conv weights clipped at the 99.9th percentile of |w| before export).
  `reduce_range=True` if the CPU has no VNNI (ORT guidance).
- BN folded in PyTorch before every export and before QAT (paper Eq. 14).
- Benchmark: ORT CPU, 1 intra/1 inter thread, batch 1, seeded input, 50 warm-up, 5 rounds x 100
  runs, models interleaved (shuffled) per round; median, p95, mean, std.
- Success criteria (frozen; "tie" = difference under 0.5 points):
  M1 INT8 size <= 0.30x FP32; M2 MBv2 drop(PTQ per-tensor) - drop(QAT) >= 1 pt and R18 PTQ drop
  smaller than MBv2's; M3a per-channel drop < per-tensor drop; M3b >= 3 of top-5 range-ratio
  layers in top-10 sensitivity (+ Spearman); M4 best of {wclip, percentile, entropy} < pc_minmax;
  M5 QAT closer to FP32 than every PTQ variant; E1a ResNet-18 QAT drop <= 2; E2/E3a INT8 latency
  >= 10% below FP32.

## 3. Additions made later (by request, thresholds unchanged)

1. Two accuracies per INT8 model: "exact" (ORT with graph optimizations off = float simulation of
   the QDQ graph, or the PyTorch fake-quant model) and "on-kernel" (normal ORT with fused integer
   kernels, or the converted PyTorch INT8 model). M2, M5, E1a are checked on both.
2. `ptq_pt_minmax_rr0`, `ptq_pc_minmax_rr0`: `reduce_range=False` (8-bit weights like QAT).
3. QAT learning rate as config: runs `qat` (lr 1e-3, primary) and `qat_lr1e-4`.
4. QAT QDQ export retried with weight quant_min = -128 (the exporter rejects -127).
5. Kernel check: exact vs on-kernel per INT8 file; 7-bit weight clamp test; int16 pair sums
   (2*255*127 = 64,770 > 32,767; 2*255*63 = 32,130 < 32,767).
6. Install guard for onnx/onnxruntime.
7. `docs/differences-from-paper.md`.
8. Robustness after Kaggle problems: thread cap at usable CPUs, warnings silenced, per-eval
   timing, stage time limits with stack dumps, switches `RUN_QAT_QDQ_EXPORT` and
   `RUN_QAT_INT8_EXPORT` (both False in the main run), separate `qat_export.ipynb` that exports in
   killable subprocesses, `export_smoke.ipynb` (export test on untrained models).

## 4. What happened (chronology, 10-11 Dec 2026)

1. Claude Code built the notebook (`notebooks/fp2_quantization.py` -> `.ipynb`), probed the APIs
   on the laptop (Windows 11, torch 2.15.0+cpu, ORT 1.32.0) and ran local smoke tests. Probe
   findings: the Windows torch build only has the `onednn` quantized engine; the exporter rejects
   the paper's (-127, 127) weight range; ORT fuses QDQ convs into `QLinearConv`.
2. Local smoke test showed the QAT MobileNetV2 losing ~21 points when converted to INT8 (onednn),
   only on integer kernels. First explained as int16 saturation; the 8-bit PTQ control did not
   reproduce it, so that explanation was withdrawn. On Kaggle (x86 engine) the loss was 0.03.
3. Kaggle smoke run (GPU) hung at `qat_export_qdq/mobilenet_v2` for ~28,000 s (locally ~10 s).
4. Fixes (thread cap, time limit). A committed full run then ran on CPU (Kaggle version settings
   had no GPU; 18 min/epoch) and was cancelled.
5. Full run on GPU: training fine, hung again at `qat_export_qdq/mobilenet_v2`; the thread-based
   time limit did not fire (counter past 8,600 s). Cancelled. QAT exports switched off.
6. A completed Kaggle version turned out to be a smoke run on CPU (file default `SMOKE = True`
   after re-import); caught from accuracy in 0.2 steps and `config.json`. Not used.
7. Another committed run started on CPU (992 s/epoch) and was cancelled.
8. Final full run on Kaggle (Tesla T4, `SMOKE = False`): stages 0-7 completed (~5,810 s); the
   kernel died at stage 8 (running the PyTorch INT8 model on CUDA). Output downloaded with the
   Kaggle CLI.
9. Stages 9-10 (benchmarks, summary, claim check, figures) run on the laptop on those results.
10. `qat_export.ipynb` on Kaggle: every export worked in a fresh process (5-10 s), but its input
    was the smoke run (Kaggle attaches the latest successful version). Re-run on the laptop with
    the full-run models -> `results/qat_export/`.

## 5. Environment

- Kaggle: Intel Xeon @ 2.00GHz, 2 cores / 4 threads, AVX2, no VNNI/AVX512/AMX; Tesla T4;
  Python 3.13.16; torch 2.11.0+cu130 (engines x86, fbgemm, onednn, qnnpack); ORT 1.32.0. No VNNI
  -> PTQ `reduce_range=True` (7-bit weights).
- Laptop (benchmarks, summary, QAT export): AMD Ryzen 5 7535HS, Windows 11, torch 2.15.0+cpu
  (engine onednn only), ORT 1.32.0. All latency numbers are from this CPU.

## 6. Results (10,000 test images; drop = FP32 minus variant, in points)

FP32: MobileNetV2 95.21, ResNet-18 95.20. Training on T4: FP32 32-45 s/epoch (MBv2), 25 s
(R18); QAT ~102 s and ~72 s/epoch; peak GPU memory FP32 1,645 / 746 MB, QAT ~2,950 / ~1,500 MB.

| Variant | MBv2 on-kernel / exact | R18 on-kernel / exact |
| --- | --- | --- |
| PTQ per-tensor min-max (7-bit) | 93.70 / 93.79 | 95.10 / 95.11 |
| PTQ per-channel min-max (7-bit) | 94.94 / 94.85 | 95.03 / 95.06 |
| PTQ per-channel percentile | 94.95 / 94.91 | 95.06 / 95.06 |
| PTQ per-channel entropy | 94.94 / 94.85 | 95.03 / 95.06 |
| PTQ per-channel + weight clip | 94.70 / 94.74 | 94.45 / 94.42 |
| PTQ per-tensor rr0 (8-bit) | 94.27 / 94.52 | 95.07 / 95.19 |
| PTQ per-channel rr0 (8-bit) | 94.46 / 95.18 | 94.87 / 95.23 |
| QAT lr 1e-3, PyTorch INT8 / fake-quant | 94.97 / 95.00 | 95.31 / 95.44 |
| QAT lr 1e-4, PyTorch | 95.08 / 95.04 | 95.19 / 95.23 |
| QAT lr 1e-3 in ORT, INT8 export | 95.09 / 95.03 | 95.34 / 95.38 |
| QAT lr 1e-3 in ORT, QDQ (-128) export | 94.97 / 95.06 | 95.33 / 95.40 |

Size: INT8 0.270x / 0.295x (MBv2 per-tensor / per-channel), 0.251x / 0.253x (R18). QDQ export of
the fake-quant model stores float weights (1.01x). All convs fuse to `QLinearConv` (52 / 20).

Latency, laptop, ORT 1 thread, median (main benchmark): MBv2 FP32 3.10 ms, PTQ 2.05-2.11 ms
(1.47-1.51x); R18 FP32 14.17 ms, PTQ 7.23-7.41 ms (1.91-1.96x). Second session with QAT models:
MBv2 FP32 2.89, PTQ 2.04, QAT INT8 3.70 ms (0.78x, slower); R18 FP32 13.77, PTQ 7.11, QAT INT8
7.54 ms (1.83x). PyTorch (onednn, laptop): MBv2 9.17 -> 8.46 ms, R18 24.88 -> 10.92 ms (QAT INT8).

Claim check (`results/claim_check.csv`, plus two hand-applied rows for QAT in ORT):

| Claim | Verdict |
| --- | --- |
| M1 | match (both) |
| M2 with 7-bit PTQ | match (diff 1.27 on-kernel, 1.21 exact) |
| M2 with 8-bit PTQ (rr0) | gap on-kernel (0.70), tie exact (0.48) |
| M3a | match (1.51 -> 0.27) |
| M3b | gap (overlap 2/5; Spearman -0.06 MBv2, -0.12 R18) |
| M4 | tie (percentile 0.26, entropy 0.27, clip 0.51 vs min-max 0.27) |
| M5 | tie (both models, both bases; also with QAT in ORT) |
| E1a | match (R18 QAT -0.11) |
| E2/E3a, PTQ | match (-33% MBv2, -49% R18) |
| E2/E3a, QAT in ORT | gap MBv2 (+28%), match R18 (-45%) |

## 7. Key findings and root causes

- Per-layer (per-tensor) PTQ hurts MobileNetV2 (1.51) much more than ResNet-18 (0.10), as the
  paper says. BN folding spreads per-channel weight ranges: 16 of 52 MBv2 convs have a range
  ratio > 100 after folding vs 2 before (median 14.8 vs 4.7); top: first depthwise conv 1,717
  (744 unfolded). Per-channel PTQ fixes it (0.27).
- QAT's advantage over PTQ depends on the PTQ bit width: no VNNI forces 7-bit PTQ weights; with
  8-bit PTQ weights (rr0) the MBv2 drop is 0.94, and M2 no longer matches. Per-channel PTQ is
  already within 0.3 points, so M5 is a tie.
- Integer kernels vs exact: 7-bit variants agree within 0.09; 8-bit PTQ variants lose 0.12-0.72
  on-kernel, consistent with int16 pair saturation without VNNI (not profiled directly).
- Sensitivity scan (one conv's weights quantized at a time) barely moves accuracy (max 0.35 pt
  MBv2, 34/52 layers 0; resolution 0.05 pt), so M3b is a gap: per-tensor loss is collective and
  includes activations. ResNet-18 `conv1` ratio 1.8e7 comes from near-dead channels.
- Weight clipping hurt (0.51 vs 0.27 MBv2; 0.75 vs 0.17 R18); outlier ratios in the most
  sensitive layers are ~1.0-1.1, so large weights are signal here.
- QAT learning rate 1e-4 vs 1e-3: no meaningful difference.
- QAT MobileNetV2 in ORT is slower than FP32: 35 ReLU6 `Clip` nodes stay in float with 36 Q/DQ
  pairs (PTQ graph: no Clip, 1 pair). The paper fuses ReLU6 into the uint8 saturating cast
  (Sec. 2.4). ResNet-18 (ReLU) has no Clip left and gets 1.83x.
- Export: the exporter rejects (-127, 127): "ONNX allows only (0, 127), (0, 255) and (-128, 127)".
  quant_min = -128 works. The export hung twice inside the long Kaggle notebook process, but works
  in a fresh process on Kaggle; cause of the hang in-process not isolated.
- PyTorch INT8 on CUDA kills the Python process (Kaggle); quantized kernels are CPU-only.
- onednn on the Windows laptop loses ~21 points on QAT INT8 (smoke model); x86 on Kaggle 0.03.

## 8. Repo state

```
notebooks/fp2_quantization.py/.ipynb   main notebook (source + built); SMOKE default True
notebooks/if5152-fp2-track-e1.ipynb    main notebook executed on Kaggle (saved outputs)
notebooks/qat_export.py/.ipynb         QAT -> ONNX in killable subprocesses + eval + benchmark
notebooks/export_smoke.py/.ipynb       export test on untrained models
tools/py_to_ipynb.py                   .py -> .ipynb
docs/ai-audit-log.md                   16 AI mistakes (what, how noticed, fix)
docs/differences-from-paper.md         10 differences with reasons
docs/context.md                        this file
reports/report-draft.md                report draft (English, markdown, all sections filled)
results/                               full-run outputs (Kaggle stages 0-7, laptop stages 9-10)
results/qat_export/                    QAT ONNX results (laptop, full-run models)
results/qat_export_kaggle_smoke_input/ Kaggle qat_export run (smoke input; export status only)
results/gpu_int8_kaggle_crash.txt      evidence of the CUDA INT8 crash
results/config_kaggle.json, data_indices_kaggle.json   originals from Kaggle
requirements.txt                       Kaggle versions (laptop versions in a comment)
```

Weights (`*.pt`) and `.onnx` files are git-ignored; full copies are on the laptop in
`C:\Users\Mahesa\fp2-work\kaggle_full_run\results` and `...\qat_export_full`.

## 9. AI-tool audit summary (details in `docs/ai-audit-log.md`)

Wrong API assumptions in the plan (engine names, QDQ export); a planned M4 test that only covered
activations (fixed with weight clipping); claims stated with more certainty than the evidence
(int16 saturation, "the time limit prevents the hang"); engineering mistakes that cost runs
(88 MB tracebacks, no time limit, GPU INT8 test not isolated, `SMOKE = True` default, `qat_export`
input instructions); wrong section citations. Each was caught by a probe, a log, or a result file
that did not add up.

## 10. Caveats to keep in the report

- Latency numbers are from the laptop CPU, not Kaggle's; compare within a table only.
- The QAT-in-ORT verdicts (E2/E3a, M5) were applied by hand with the frozen thresholds.
- Paper claims from arXiv Appendix B/D (e.g. learning rates) are not verified (CVPR PDF only).
- M5 uses |drop|, so a QAT model above FP32 counts as "away from FP32".

## 11. Still open

- Report: draft is complete; may need translation (written in English) and formatting into the
  required template, and figures (`results/figures/*.png`) placed.
- Cause of the in-process export hang on Kaggle is not isolated.
- No Kaggle-CPU latency numbers (benchmark stage did not run there).
