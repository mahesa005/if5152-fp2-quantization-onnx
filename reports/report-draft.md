# Reproducing Integer-Only Quantization (Jacob et al., CVPR 2018) on CIFAR-10 with ONNX Runtime

IF5152 Final Project 2, track E1 (Quantization and ONNX). Mahesa, 13523140.
Repository: `if5152-fp2-quantization-onnx` (results in `results/`, executed notebook in
`notebooks/if5152-fp2-track-e1.ipynb`).

## 1. Paper claims tested

Jacob et al. propose an integer-only inference scheme: 8-bit weights and activations, an affine
mapping r = S(q - Z), int32 accumulation, batch norm folded into the weights, and
quantization-aware training (QAT) that simulates quantization in the forward pass. We do not
reproduce their ImageNet/phone numbers. We test the qualitative claims on a smaller setup and
explain each gap with measurements. The thresholds below were fixed before the run, and
`results/claim_check.csv` applies them automatically ("tie" = difference under 0.5 points).

| ID | Claim (paper) | Test (frozen threshold) |
| --- | --- | --- |
| M1 | INT8 storage is about 4x smaller | INT8 file size <= 0.30x FP32, both models |
| M2 | Post-training quantization works for large models but drops accuracy for small ones; QAT fixes this (Sec. 3) | MobileNetV2: drop(PTQ per-tensor) - drop(QAT) >= 1 point, and the PTQ drop on ResNet-18 is smaller |
| M3 | Failure mode 1: weight ranges differing by more than 100x between output channels, with one scale per layer (Sec. 3) | M3a: per-channel PTQ drops less than per-tensor; M3b: >= 3 of the 5 layers with the largest channel range ratio are among the 10 most sensitive layers |
| M4 | Failure mode 2: outlier weight values (Sec. 3) | best of {weight clipping, percentile, entropy calibration} drops less than per-channel min-max |
| M5 | QAT gives the best INT8 accuracy | QAT closer to FP32 than every PTQ variant |
| E1a | QAT on a large model loses little accuracy | ResNet-18: drop(QAT) <= 2 points |
| E2/E3a | Integer inference is faster than float on CPU | INT8 latency >= 10% below FP32, both models |

## 2. Setup and implementation gap

**Data and models.** CIFAR-10 (50,000 train, 10,000 test) resized to 128x128, ImageNet
normalization, random crop and flip. MobileNetV2 (main) and ResNet-18 (control) from torchvision,
ImageNet-pretrained, new 10-class head. Seed 42 everywhere.

**Training (Kaggle, Tesla T4).** FP32 fine-tune: 5 epochs, SGD lr 0.01, cosine, AMP. QAT: PyTorch
FX on the BN-folded model, 4 epochs, lr 1e-3 (primary) and 1e-4 (sensitivity run), per-tensor
symmetric int8 weights in [-127, 127], uint8 activations, moving-average min-max observers,
activation quantization off in epoch 0 and observers frozen in the last epoch. QAT did not need
the planned per-channel fallback.

**PTQ.** ONNX Runtime `quantize_static`, QDQ format, 200 calibration images: per-tensor and
per-channel min-max, per-channel percentile (99.999) and entropy, and per-channel min-max after
clipping each conv's weights at the 99.9th percentile of |w|. The Kaggle CPU (Intel Xeon @
2.00 GHz, 2 cores / 4 threads) has no VNNI (`avx512_vnni`, `avx_vnni`, `amx` all absent), so,
following ONNX Runtime's CPU guidance, these variants use `reduce_range=True` (7-bit weights).
Two extra variants, `ptq_pt_minmax_rr0` and `ptq_pc_minmax_rr0`, use 8-bit weights like QAT.

**Two accuracies per INT8 model.** "Exact" runs the quantized graph as a float simulation (ORT
with graph optimizations off, or the PyTorch fake-quant model). "On-kernel" runs the real integer
kernels (ORT `QLinearConv`, or the converted PyTorch INT8 model). Their difference isolates
effects of the CPU kernels from effects of the quantization scheme.

**Where things ran.** Stages up to the kernel check ran on Kaggle (torch 2.11.0+cu130, ORT
1.32.0). The notebook then crashed in the GPU-INT8 stage (Section 3.4), so the latency benchmark
and summary were run on a laptop (AMD Ryzen 5 7535HS, Windows 11, torch 2.15.0+cpu, ORT 1.32.0)
on the Kaggle results. All latency numbers are therefore from the laptop CPU. All models were
measured in the same session (1 thread, batch 1, 50 warm-up runs, 5 rounds x 100 runs, shuffled
order), so they are comparable with each other but not with Kaggle's CPU.

**Gaps to the paper** (full list in `docs/differences-from-paper.md`): CIFAR-10 instead of
ImageNet; x86 ORT instead of ARM gemmlowp; symmetric weights instead of min/max with a zero
point; BN folded once before QAT instead of simulated folding during training; a 1-epoch
activation-quantization delay instead of the paper's 50 thousand to 2 million steps; the paper's
QAT learning rates (Appendix D) not verified; and requantization details (fixed-point M0 and
shift, Sec. 2.2) not checked in ORT or PyTorch.

## 3. Results

### 3.1 Accuracy and size (10,000 test images)

FP32 top-1: MobileNetV2 95.21%, ResNet-18 95.20%. Drop = FP32 minus the variant, in points.

| Variant | weight bits | MBv2 on-kernel | MBv2 exact | MBv2 drop | R18 on-kernel | R18 exact | R18 drop |
| --- | --- | --- | --- | --- | --- | --- | --- |
| PTQ per-tensor min-max | 7 | 93.70 | 93.79 | 1.51 | 95.10 | 95.11 | 0.10 |
| PTQ per-channel min-max | 7 | 94.94 | 94.85 | 0.27 | 95.03 | 95.06 | 0.17 |
| PTQ per-channel percentile | 7 | 94.95 | 94.91 | 0.26 | 95.06 | 95.06 | 0.14 |
| PTQ per-channel entropy | 7 | 94.94 | 94.85 | 0.27 | 95.03 | 95.06 | 0.17 |
| PTQ per-channel + weight clip | 7 | 94.70 | 94.74 | 0.51 | 94.45 | 94.42 | 0.75 |
| PTQ per-tensor min-max (rr0) | 8 | 94.27 | 94.52 | 0.94 | 95.07 | 95.19 | 0.13 |
| PTQ per-channel min-max (rr0) | 8 | 94.46 | 95.18 | 0.75 | 94.87 | 95.23 | 0.33 |
| QAT, lr 1e-3 (PyTorch INT8 / fake-quant) | 8 | 94.97 | 95.00 | 0.24 | 95.31 | 95.44 | -0.11 |
| QAT, lr 1e-4 | 8 | 95.08 | 95.04 | 0.13 | 95.19 | 95.23 | 0.01 |

INT8 file size: 0.270x (per-tensor) and 0.295x (per-channel) of FP32 for MobileNetV2, 0.251x and
0.253x for ResNet-18. ORT fuses every conv into an integer `QLinearConv` (52/52 and 20/20), with
one QuantizeLinear and one DequantizeLinear per graph (`onnx_ops.json`).

### 3.2 Latency (laptop CPU, 1 thread, median of 500 runs)

| | MBv2 FP32 | MBv2 PTQ (range over 7 variants) | R18 FP32 | R18 PTQ |
| --- | --- | --- | --- | --- |
| ONNX Runtime | 3.10 ms | 2.05-2.11 ms (1.47-1.51x) | 14.17 ms | 7.23-7.41 ms (1.91-1.96x) |
| PyTorch (onednn), FP32 vs QAT INT8 | 9.17 ms | 8.46 ms (QAT INT8) | 24.88 ms | 10.92 ms (QAT INT8) |

QAT models in ONNX Runtime were timed in a second session on the same laptop with the same
protocol, together with FP32 and per-channel PTQ (`results/qat_export/benchmark_qat_export.csv`).
Compare within this table only:

| ONNX Runtime, 1 thread | MBv2 | vs FP32 | R18 | vs FP32 |
| --- | --- | --- | --- | --- |
| FP32 | 2.89 ms | 1.00x | 13.77 ms | 1.00x |
| PTQ per-channel min-max | 2.04 ms | 1.42x | 7.11 ms | 1.94x |
| QAT INT8 (converted model) | 3.70 ms | 0.78x | 7.54 ms | 1.83x |
| QAT QDQ (fake-quant model, quant_min -128) | 3.77 ms | 0.77x | 7.83 ms | 1.76x |

### 3.3 Claim check

| Claim | Verdict | Numbers |
| --- | --- | --- |
| M1 | match (both) | 0.25-0.29x |
| M2 (PTQ 7-bit) | match | MBv2 PTQ drop 1.51 vs QAT 0.24 (difference 1.27); R18 PTQ drop 0.10 < 1.51 |
| M2 (PTQ 8-bit, rr0) | gap (on-kernel), tie (exact) | MBv2 PTQ drop 0.94 vs QAT 0.24 (difference 0.70; exact 0.48) |
| M3a | match | per-channel 0.27 vs per-tensor 1.51 |
| M3b | gap | overlap 2 of 5; Spearman(range ratio, drop) = -0.06 (MBv2), -0.12 (R18) |
| M4 | tie | percentile 0.26, entropy 0.27, clipping 0.51 vs min-max 0.27 |
| M5 | tie (both models, both bases) | QAT 0.24 vs best PTQ 0.26 (MBv2); R18 all within 0.5 points |
| E1a | match | ResNet-18 QAT -0.11 (exact -0.24) |
| E2/E3a (PTQ) | match (both) | latency -33% (MBv2), -49% (R18), ORT per-channel min-max |
| E2/E3a (QAT in ORT)* | gap (MBv2), match (R18) | QAT INT8 latency +28% (MBv2), -45% (R18) |
| M5 (QAT in ORT)* | tie | MBv2 QAT INT8 drop 0.12 vs best PTQ 0.26 |

*Verdicts with the frozen thresholds applied by hand to `results/qat_export/`, because the QAT
ONNX models were made after the main run's automatic claim check.

### 3.4 Failures and their causes

**QAT to ONNX export.** (1) The PyTorch exporter rejects the paper's weight range: "For
(quant_min, quant_max), ONNX allows only (0, 127), (0, 255) and (-128, 127). Got (-127, 127)".
The paper's [-127, 127] range (Sec. 3.1, chosen for a kernel optimization) has no direct ONNX
equivalent. Setting quant_min to -128 for the export, with the same scale, exports fine on
Windows (torch 2.15); in that local test no weight integer fell below -127, so the values did
not change. (2) On Kaggle (torch 2.11) the same
export hung: once for about 8 hours in a smoke run and again in the full run, both times at
the same stage, with no Python exception. A thread-based time limit could not stop it, which
suggests the hang holds the Python interpreter. The main notebook therefore skips the QAT
exports. `notebooks/qat_export.ipynb` repeats each export in a fresh process that is killed
after 5 minutes. Run that way on Kaggle (same torch 2.11), every export finished in 5-10 s:
`qdq_orig` failed with the error above, and `qdq_m128` and `int8` succeeded for both models and
both QAT runs (`results/qat_export_kaggle_smoke_input/`; that run's input was the smoke models,
so only its export status is used). So the exporter does not hang in a fresh process. The hang
needs something in the state of the long-running notebook process (after GPU training and many ORT sessions); we did not
isolate which part of that state.

The QAT models of the full run were then exported and evaluated on the laptop
(`results/qat_export/qat_export.csv`, 10,000 test images):

| QAT model in ORT | MBv2 on-kernel | MBv2 exact | R18 on-kernel | R18 exact |
| --- | --- | --- | --- | --- |
| INT8 (converted), lr 1e-3 | 95.09 | 95.03 | 95.34 | 95.38 |
| QDQ (quant_min -128), lr 1e-3 | 94.97 | 95.06 | 95.33 | 95.40 |
| INT8, lr 1e-4 | 94.95 | 95.10 | 95.21 | 95.30 |
| INT8 with weights clamped to +-63 (no retraining) | 74.33 | 74.39 | 94.45 | 94.44 |

The ONNX QAT models keep the PyTorch QAT accuracy (95.00 and 95.44 fake-quant), and on-kernel
differs from exact by at most 0.15 points. In the optimized graphs all convs are `QLinearConv`
(52 and 20), but MobileNetV2's QAT graph keeps 35 float `Clip` nodes (ReLU6) and 36
QuantizeLinear/DequantizeLinear pairs; the PTQ graph has no Clip and one pair. The ReLU6
clamps stay as float ops between quantize/dequantize nodes instead of being fused into the
integer conv. ResNet-18 uses ReLU and has no Clip left; its QAT graph keeps 10 pairs. Clamping the
weights to 7 bits without retraining costs 20.8 points on MobileNetV2 and 0.8 on ResNet-18, so
the 8-bit range matters more for the small model.

**INT8 on GPU.** Running the converted PyTorch INT8 model on CUDA killed the Python kernel on
Kaggle ("Kernel died while waiting for execute reply"; `results/gpu_int8_kaggle_crash.txt`).
PyTorch's quantized kernels (x86/fbgemm, onednn, qnnpack) are CPU-only. Without a GPU INT8
backend such as TensorRT, INT8 gives no GPU speedup here; it does not even run.

**Backend-dependent INT8 accuracy.** In an earlier smoke test on the laptop (onednn engine, small
model trained on 2,000 images, 500 test images), the QAT MobileNetV2 lost about 21 points when
converted to INT8 (79.0 to 57.8), while its exact version did not.
On Kaggle with the x86 engine the same conversion lost 0.03 points (95.00 to 94.97). The loss
belongs to that backend on that CPU, not to QAT.

## 4. Ablation and diagnosis

**PTQ vs QAT (M2, M5).** QAT stays within 0.24 points of FP32 on both models (drop 0.24 and -0.11). PTQ
per-tensor on MobileNetV2 loses 1.51 points and on ResNet-18 only 0.10, the pattern the paper
describes for small vs large models. But the size of the PTQ loss depends on the weight bit
width forced by the CPU: with 8-bit weights (rr0) the MobileNetV2 drop falls to 0.94. Then M2
is no longer a match (difference 0.70 < 1). Per-channel PTQ is already within 0.3 points of
FP32, so QAT has nothing left to win (M5 tie). On this easy 10-class task, PTQ per-channel is
enough.

**Weight bit width and integer kernels.** For the 7-bit variants, exact and on-kernel agree
within 0.09 points. For the 8-bit variants the integer kernels lose more: 0.72 points
(per-channel) and 0.25 (per-tensor) on MobileNetV2, 0.36 and 0.12 on ResNet-18. With uint8
activations and int8 weights, the worst-case sum of two products is 2 x 255 x 127 = 64,770, above
the int16 maximum of 32,767. With 7-bit weights it is 2 x 255 x 63 = 32,130, below it. This
matches ORT's advice to use 7-bit weights on CPUs without VNNI, where the u8 x s8 instructions
add pairs of products in int16. The effect here is small (under 1 point), and we did not profile
the kernels directly.

**Which layers are sensitive (M3).** BN folding multiplies each output channel by gamma/sigma and
widens the spread of channel ranges. In MobileNetV2, 16 of 52 convs have a channel range ratio
above 100 after folding, against 2 before (median 14.8 vs 4.7). For ResNet-18 it is 3 vs 1. The
largest ratios are in MobileNetV2's first depthwise conv (`features.1.conv.0.0`: 1,717 folded,
744 unfolded) and the first conv (868). This matches the paper's ">100x" failure mode. Per-channel
PTQ removes most of the per-tensor loss (M3a: 1.51 to 0.27).

The one-layer-at-a-time sensitivity scan does not support M3b. Fake-quantizing the weights of
any single conv changes top-1 by at most 0.35 points on the 2,000-image scan set (MobileNetV2:
34 of 52 layers change by 0, the maximum is that same first depthwise conv). The scan's resolution
is 0.05 points (one image), so the top-10 ranking is mostly ties and the rank correlation is near
zero (-0.06). The per-tensor loss comes from many layers together, and from activations, which
this weight-only scan does not cover. ResNet-18's `conv1` ratio (1.8e7) comes from near-dead
channels just above the 1e-8 dead-channel threshold, not from a real spread.

**Outliers and calibration (M4).** Calibration method changes little (percentile 0.26, entropy
0.27, min-max 0.27 on MobileNetV2). ONNX Runtime calibrates only activations, so weight outliers
were tested separately by clipping weights at the 99.9th percentile. Clipping made it worse:
0.51 vs 0.27 (MobileNetV2) and 0.75 vs 0.17 (ResNet-18). The outlier ratio (max |w| / 99.9th
percentile) is small in the most sensitive layers (1.01 and 1.10 for MobileNetV2's two first
layers), so in these fine-tuned models the large weights are signal, not outliers.

**QAT learning rate.** lr 1e-4 gives the same result as 1e-3 (MobileNetV2 95.08 vs 94.97 INT8;
ResNet-18 95.19 vs 95.31). The paper's much smaller rates (Appendix D, not verified) would make
little difference here.

**Latency (E2/E3a).** On a CPU without VNNI, ONNX Runtime INT8 is still 1.5x (MobileNetV2) and
2x (ResNet-18) faster than FP32 at batch 1 on one thread. The PTQ variants differ by under 4% in
speed. The QAT models in ORT behave differently: ResNet-18 QAT INT8 is 1.83x faster than FP32,
close to PTQ (1.94x), but MobileNetV2 QAT INT8 is slower than FP32 (0.78x) while its PTQ model is
1.42x faster. Accuracy is the same; the difference is the graph: 35 float ReLU6 `Clip` nodes and
36 quantize/dequantize pairs around them in the QAT export, against none in the PTQ graph. This
is a gap between the PyTorch-to-ONNX path and the paper's design, where ReLU6 is free because it
is fused into the uint8 saturating cast (Sec. 2.4). PyTorch's own INT8 speeds up ResNet-18 (2.3x)
but hardly MobileNetV2 (1.08x). So the INT8 speedup depends on the runtime, the export path and
the model, not only on the number format.

## 5. AI-tool audit

Two AI tools were used: a chat assistant for planning, and Claude Code for writing, testing and
running the code. `docs/ai-audit-log.md` lists 16 real mistakes. The main patterns:

- **Wrong assumptions about the tools (entries 2, 3).** The plan assumed the `x86`/`fbgemm`
  quantized engines exist (the Windows torch 2.15 build only has `onednn`), and that the
  fake-quant QAT model exports cleanly to QDQ (the exporter rejects the paper's [-127, 127]
  range). Both were caught by running small probes before the real run.
- **A planned test that would not test the claim (entry 1).** Comparing calibration methods
  only touches activations, while the paper's M4 is about weight outliers. Checking the paper
  text and the ORT source led to the weight-clipping variant.
- **Claims stated with more certainty than the evidence (entries 9, 11).** The AI called an
  accuracy loss "int16 saturation" before the 8-bit PTQ control was run, and said a thread
  time limit would stop the export hang. It could not, and the full run hung again. Both were
  corrected after the next measurement.
- **Engineering mistakes that cost compute time (entries 5, 10, 13, 14).** These were: 88 MB
  tracebacks; no time limit; a GPU test that crashed the whole kernel instead of a separate
  process; a default `SMOKE = True` that turned a re-imported Kaggle run into a smoke run; run
  instructions that let the QAT export notebook read the smoke run's models (entry 16). Each was
  found from logs or output files (e.g. accuracy in steps of 0.2 = 500 test images, or FP32
  baselines of 70.2 / 55.2 instead of 95.2).
- **Wrong citations (entries 6, 7)** in the differences document, fixed by checking the section
  headings of the PDF.

Lesson: every AI claim about an API, a failure cause or a fix had to be checked against a run on
the actual target platform (Kaggle). Several things that worked locally behaved differently there.

## 6. Conclusion

On CIFAR-10, INT8 quantization keeps MobileNetV2 and ResNet-18 within 0.3 points of FP32 (QAT or
per-channel PTQ), makes the model files 3.4-4x smaller, and runs 1.5-2x faster in ONNX Runtime on an
x86 CPU without VNNI. The paper's diagnosis of per-layer quantization holds: BN folding spreads
channel ranges past 100x in MobileNetV2, and per-channel weights fix the per-tensor loss. Its
claim that QAT beats PTQ holds only for per-tensor 7-bit PTQ and disappears against per-channel
PTQ on this easy task. Practical gaps decide what runs and how fast: the ONNX exporter cannot
express the paper's [-127, 127] weight range; the QAT export hung inside the long Kaggle notebook
process but works in a fresh process; the exported QAT MobileNetV2 keeps ReLU6 in float and is
slower than FP32 in ORT despite full accuracy; and PyTorch INT8 does not run on a GPU at all.
