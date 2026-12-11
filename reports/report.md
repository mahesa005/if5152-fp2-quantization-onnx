# Reproducing Integer-Only Quantization (Jacob et al., CVPR 2018) on CIFAR-10 with ONNX Runtime

IF5152 Final Project 2, track E1 (Quantization and ONNX). Mahesa, 13523140.
Repository: `if5152-fp2-quantization-onnx` (results in `results/`, executed notebook in
`notebooks/if5152-fp2-track-e1.ipynb`).

## 1. Paper claims tested

Jacob et al. propose integer-only inference: 8-bit weights and activations, an affine mapping
r = S(q - Z), int32 accumulation, batch norm (BN) folded into the weights, and quantization-aware
training (QAT) that simulates quantization in the forward pass. We do not try to match their
ImageNet and phone numbers. We test their qualitative claims on a smaller setup and explain each
gap with a measurement. The thresholds below were fixed before the run, and
`results/claim_check.csv` applies them automatically ("tie" = difference under 0.5 points).

| ID | Claim (paper) | Test (frozen threshold) |
| --- | --- | --- |
| M1 | INT8 storage is about 4x smaller (Sec. 5) | INT8 file size <= 0.30x FP32, both models |
| M2 | Post-training quantization (PTQ) works for large models but hurts small ones; QAT fixes it (Sec. 3) | MobileNetV2: drop(PTQ per-tensor) - drop(QAT) >= 1 point, and the PTQ drop on ResNet-18 is smaller |
| M3 | Failure mode 1: channel weight ranges differing by >100x with one scale per layer (Sec. 3) | M3a: per-channel PTQ drops less than per-tensor. M3b: >= 3 of the 5 layers with the largest channel range ratio are among the 10 most sensitive layers |
| M4 | Failure mode 2: outlier weights (Sec. 3) | best of {weight clipping, percentile, entropy calibration} drops less than per-channel min-max |
| M5 | QAT restores accuracy to near the float model (Sec. 5), which PTQ cannot do on small models (Sec. 3) | QAT closer to FP32 than every PTQ variant |
| E1a | QAT on large models stays within 2% of float (Sec. 4.1.1) | ResNet-18: drop(QAT) <= 2 points |
| E2/E3a | Integer inference is faster than float on CPU (Sec. 4.2: up to 50% less time on COCO, about 2x on face detection) | INT8 latency >= 10% below FP32, both models |

## 2. Setup and implementation gap

### 2.1 Paper vs our setup

| Aspect | Paper (Jacob et al.) | Ours | Effect on comparison |
| --- | --- | --- | --- |
| Task and data | ImageNet classification, plus COCO detection and face tasks | CIFAR-10 resized to 128x128, ImageNet normalization, random crop and flip | Easier task, so accuracy drops are smaller overall |
| Models | ResNet-50/100/150 and Inception v3 for QAT (Sec. 4.1); MobileNet V1 [10] for latency, COCO and face tasks (Sec. 4.2) | MobileNetV2 (main) and ResNet-18 (control), torchvision ImageNet weights, new 10-class head | V2 has ReLU6 and inverted residuals, so it is not the paper's MobileNet; ResNet-18 is smaller than the paper's ResNets |
| Runtime and hardware | gemmlowp on ARM phone CPUs (NEON) | ONNX Runtime and PyTorch on x86 CPUs without VNNI | Different integer kernels, so speed and kernel effects differ |
| Weight scheme | Per-tensor, one (S, Z) per weights array (Sec. 2.1); range from min and max of w, restricted to int8 [-127, 127] (Sec. 3.1). Sec. 2.4 describes the weights as uint8 | Per-tensor symmetric int8 in [-127, 127] (QAT); per-channel and per-tensor symmetric (PTQ) | No zero point on weights |
| Activations | uint8 affine, ReLU/ReLU6 fused into the saturating cast (Sec. 2.4) | uint8 per-tensor, moving-average min-max observers; in ORT the ReLU6 may stay as a float Clip | See the latency gap in Section 4 |
| Bit width | 8-bit main setting. 7-bit also tested, for QAT only, by setting n = 2^7 for weights and activations (Sec. 4.1.2, Table 4.3: Inception v3, 75.0% vs 75.4% at 8 bits) | QAT 8-bit. PTQ with 7-bit weights and 8-bit activations (`reduce_range=True`, forced by the CPU without VNNI), plus 8-bit controls (`rr0`) | Both use 7 bits somewhere, but ours is PTQ with weights only, so it is not the paper's 7-bit setting |
| Batch norm | Folding simulated in the training graph, using the batch variance (Eq. 14, Sec. 3.2) | Folded once, statically, before QAT and before every export | Simpler; folded weights do not follow batch statistics during QAT |
| QAT schedule | Activation ranges by EMA; activation quantization off for the first 50 thousand to 2 million steps (Sec. 3.1), 500 thousand for COCO (Sec. 4.2.2). Appendix D learning rates not verified (the appendices are not in the CVPR PDF) | Activation quantization off in epoch 0, observers frozen in the last epoch; 4 epochs, lr 1e-3 (and 1e-4) | Much shorter, and the effect is small here |
| Requantization | Fixed-point multiplier M0 with shift (Sec. 2.2) | Whatever ORT and PyTorch implement; not checked | Possible small numeric differences |
| PTQ baselines | No PTQ numbers: PTQ is only discussed in words (Sec. 3) | ORT `quantize_static` (QDQ): per-tensor and per-channel min-max, percentile (99.999), entropy, weight clip at 99.9th percentile; 200 calibration images | We built the PTQ side ourselves to test M3 and M4 |
| Latency | Snapdragon 835 and 821 cores; single thread for COCO (Sec. 4.2.2); float baseline uses Eigen | Laptop CPU, ONNX Runtime FP32 baseline, 1 thread, batch 1, 5 x 100 timed runs | Comparable within a table only |

Training: FP32 fine-tune 5 epochs, SGD lr 0.01, cosine, AMP; QAT with PyTorch FX, 4 epochs. Full
list of differences in `docs/differences-from-paper.md`.

### 2.2 Where things ran

| Item | Kaggle | Laptop |
| --- | --- | --- |
| Hardware | Xeon @ 2.00 GHz, 2 cores, Tesla T4 | Ryzen 5 7535HS, Windows 11 |
| Software | torch 2.11.0+cu130, ORT 1.32.0 | torch 2.15.0+cpu, ORT 1.32.0 |
| VNNI | absent | not checked (likely absent) |
| Used for | FP32 and QAT training, PTQ, PyTorch INT8 evaluation | QAT ONNX export and evaluation, all latency numbers |

The notebook crashed in the GPU-INT8 stage on Kaggle (Section 3.4), so the later stages ran on the laptop.

**Two accuracies per INT8 model.** "Exact" runs the quantized graph as a float simulation (ORT
with graph optimizations off, or the PyTorch fake-quant model). "On-kernel" runs the real integer
kernels (ORT `QLinearConv`, or the converted PyTorch INT8 model). Their difference separates
effects of the CPU kernels from effects of the quantization scheme.

## 3. Results

### 3.1 Accuracy and size (10,000 test images)

FP32 top-1: MobileNetV2 (MBv2) 95.21%, ResNet-18 (R18) 95.20%. Drop = FP32 minus variant, in
points. One standard error of a single accuracy is about 0.22 points, so differences below about
0.3 are noise. All rows were measured on the Kaggle CPU.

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
0.253x for ResNet-18. ORT fuses every conv into an integer `QLinearConv` (52/52 and 20/20).

### 3.2 Latency (laptop CPU, ONNX Runtime, 1 thread, median)

In the main benchmark, all seven PTQ variants of MobileNetV2 ran in 2.05-2.11 ms against 3.10 ms
for FP32 (1.47-1.51x), and ResNet-18 in 7.23-7.41 ms against 14.17 ms (1.91-1.96x). PyTorch's own
INT8 (onednn) took 8.46 ms vs 9.17 ms for MobileNetV2 and 10.92 vs 24.88 ms for ResNet-18. The QAT
models in ORT were timed in a second session with the same protocol:

| ONNX Runtime, 1 thread | MBv2 | vs FP32 | R18 | vs FP32 |
| --- | --- | --- | --- | --- |
| FP32 | 2.89 ms | 1.00x | 13.77 ms | 1.00x |
| PTQ per-channel min-max | 2.04 ms | 1.42x | 7.11 ms | 1.94x |
| QAT INT8 (converted model) | 3.70 ms | 0.78x | 7.54 ms | 1.83x |
| QAT QDQ (fake-quant model, quant_min -128) | 3.77 ms | 0.77x | 7.83 ms | 1.76x |

### 3.3 Claim check

| Claim | Verdict | Numbers |
| --- | --- | --- |
| M1 | match for the converted INT8 models | 0.25-0.29x. The QDQ export of the fake-quant model keeps float weights (about 1.01x), so it would fail M1 |
| M2 (PTQ 7-bit) | match | MBv2 PTQ drop 1.51 vs QAT 0.24 (difference 1.27); R18 PTQ drop 0.10 < 1.51 |
| M2 (PTQ 8-bit, rr0) | gap on-kernel, tie exact | MBv2 PTQ drop 0.94 vs QAT 0.24 (difference 0.70; exact 0.48) |
| M3a | match | per-channel 0.27 vs per-tensor 1.51 |
| M3b | gap | overlap 2 of 5; Spearman(range ratio, drop) = -0.06 (MBv2), -0.12 (R18) |
| M4 | tie | percentile 0.26, entropy 0.27, clipping 0.51 vs min-max 0.27 |
| M5 | tie (both models, both bases) | QAT 0.24 vs best PTQ 0.26 (MBv2); R18 all within 0.5 points |
| E1a | match | ResNet-18 QAT -0.11 (exact -0.24) |
| E2/E3a (PTQ) | match | latency -33% (MBv2), -49% (R18) |
| E2/E3a (QAT in ORT)* | gap (MBv2), match (R18) | QAT INT8 latency +28% (MBv2), -45% (R18) |
| M5 (QAT in ORT)* | tie | MBv2 QAT INT8 drop 0.12 vs best PTQ 0.26 |

*Frozen thresholds applied by hand to `results/qat_export/`, because the QAT ONNX models were made
after the automatic claim check.

### 3.4 Failures and their causes

**QAT to ONNX export.** (1) The PyTorch exporter rejects the paper's weight range: "ONNX allows
only (0, 127), (0, 255) and (-128, 127). Got (-127, 127)". Setting quant_min to -128 with the same
scale exports fine; in our local check no weight integer fell below -127, so the values did not
change. (2) On Kaggle the same export hung twice (about 8 hours in a smoke run, again in the full
run) with no Python exception, and a thread-based time limit could not stop it. In a fresh process
killed after 5 minutes (`notebooks/qat_export.ipynb`) every export finished in 5-10 s. So the hang
needs something in the state of the long notebook process (after GPU training and many ORT
sessions). We did not isolate which part.

The QAT models were then exported and evaluated on the laptop (`results/qat_export/`):

| QAT model in ORT | MBv2 on-kernel | MBv2 exact | R18 on-kernel | R18 exact |
| --- | --- | --- | --- | --- |
| INT8 (converted), lr 1e-3 | 95.09 | 95.03 | 95.34 | 95.38 |
| QDQ (quant_min -128), lr 1e-3 | 94.97 | 95.06 | 95.33 | 95.40 |
| INT8, lr 1e-4 | 94.95 | 95.10 | 95.21 | 95.30 |
| INT8, weights clamped to +-63 (no retraining) | 74.33 | 74.39 | 94.45 | 94.44 |

The exported models keep the PyTorch QAT accuracy, and on-kernel differs from exact by at most
0.15 points. In the optimized graphs all convs are `QLinearConv`, but MobileNetV2's QAT graph keeps
35 float `Clip` nodes (ReLU6) and 36 QuantizeLinear/DequantizeLinear pairs; the PTQ graph has no
Clip and one pair. ResNet-18 (ReLU) has no Clip left. The last row clamps the already-trained QAT
weights to 7 bits without rescaling or retraining, so it measures truncation damage, not a 7-bit
model: MobileNetV2 loses about 20.8 points and ResNet-18 0.8.

**INT8 on GPU.** Running the converted PyTorch INT8 model on CUDA killed the Python kernel on
Kaggle (`results/gpu_int8_kaggle_crash.txt`). PyTorch's quantized kernels are CPU-only, so INT8
gives no GPU speedup here; it does not run at all.

**Backend-dependent INT8 accuracy.** In an earlier laptop smoke test (onednn engine, 500 test images), a QAT
MobileNetV2 lost about 21 points when converted to INT8 (79.0 to 57.8). On Kaggle with the x86
engine the same conversion lost 0.03 points. The loss belongs to that backend in that setup, not
to QAT, and its cause is not identified.

## 4. Ablation and diagnosis

**PTQ vs QAT (M2, M5).** QAT stays within 0.24 points of FP32 on both models. PTQ per-tensor loses
1.51 points on MobileNetV2 and only 0.10 on ResNet-18, the small-vs-large pattern the paper
describes. But the size of the PTQ loss depends on the weight bit width forced by the CPU: with
8-bit weights (rr0) the MobileNetV2 drop falls to 0.94 (exact 0.69), and M2 is no longer a match
(difference 0.70 < 1). Per-channel PTQ is already within 0.3 points of FP32, so QAT has little
left to win (M5 tie). On this easy 10-class task, per-channel PTQ is enough. The paper's QAT drops on ImageNet ResNets are 1.4 to 2.1 points (Table 4.1); ours are near 0, which fits an easier task. With a single seed
and a standard error near 0.22, the QAT-vs-PTQ ordering is not resolved.

**Weight bit width and integer kernels.** For the 7-bit variants, exact and on-kernel agree within
0.09 points. For the 8-bit variants the integer kernels lose more: 0.72 points (per-channel) and
0.25 (per-tensor) on MobileNetV2, 0.36 and 0.12 on ResNet-18. A possible reason is int16
saturation: with uint8 activations and int8 weights, the sum of two products can reach
2 x 255 x 127 = 64,770, above the int16 maximum of 32,767, while with 7-bit weights it is at most
2 x 255 x 63 = 32,130. This fits ONNX Runtime's advice to use 7-bit weights on CPUs without VNNI.
For comparison, the paper reports that 7-bit QAT on Inception v3 stays close to 8-bit (75.0% vs 75.4%, Table 4.3); our 7-bit versus 8-bit PTQ gap on MobileNetV2 is larger, but those are different settings (PTQ vs QAT, weights-only 7-bit vs both). The paper's own ablation (Table 4.6) also finds weights more sensitive to reduced bit depth than activations, which fits our result. We did not profile the kernels, and neither CPU has VNNI to compare against, so this is consistent
with the data but not shown.

**Which layers are sensitive (M3).** BN folding multiplies each output channel by gamma/sigma and
widens the spread of channel ranges. In MobileNetV2, 16 of 52 convs have a channel range ratio
above 100 after folding, against 2 before (median 14.8 vs 4.7); for ResNet-18 it is 3 vs 1. The
largest ratio is in MobileNetV2's first depthwise conv (1,717 folded, 744 unfolded). This matches
the paper's ">100x" failure mode, and per-channel PTQ removes most of the per-tensor loss
(1.51 to 0.27).

The one-layer-at-a-time scan does not support M3b. Fake-quantizing the weights of any single conv
changes top-1 by at most 0.35 points on the 2,000-image scan set (34 of 52 layers change by 0). The
scan resolution is 0.05 points (one image), so the top-10 ranking is mostly ties and the rank
correlation is near zero. The likely explanation is that the per-tensor loss builds up over many
layers (and possibly in activations, which this weight-only scan does not cover), but we did not
test that. This is a limit of the measurement, not evidence against the paper. ResNet-18's `conv1`
ratio (1.8e7) comes from near-dead channels, not a real spread.

**Outliers and calibration (M4).** Calibration method changes little (percentile 0.26, entropy
0.27, min-max 0.27 on MobileNetV2). ONNX Runtime calibrates only activations, so weight outliers
were tested by clipping weights at the 99.9th percentile. Clipping made it worse: 0.51 vs 0.27
(MobileNetV2) and 0.75 vs 0.17 (ResNet-18). The outlier ratio (max |w| / 99.9th percentile) is
1.01 and 1.10 in the two first MobileNetV2 layers, which suggests the large weights carry signal
in these fine-tuned models. We only looked at those layers.

**QAT learning rate.** lr 1e-4 and 1e-3 agree within noise (MobileNetV2 95.08 vs 94.97 INT8).

**Latency (E2/E3a).** On a CPU without VNNI, ONNX Runtime INT8 is still 1.5x (MobileNetV2) and 2x
(ResNet-18) faster than FP32 at batch 1 on one thread, and the PTQ variants differ by under 4%.
The QAT models behave differently: ResNet-18 QAT INT8 is 1.83x faster (PTQ 1.94x), but MobileNetV2
QAT INT8 is slower than FP32 (0.78x) while its PTQ model is 1.42x faster. Accuracy is the same; the graph
differs by 35 float ReLU6 `Clip` nodes and 36 quantize/dequantize pairs
around them, against none in the PTQ graph. This is a correlation: we did not remove the Clip
nodes and re-time. In the paper ReLU6 is free because it is fused into the uint8 saturating cast
(Sec. 2.4). PyTorch's INT8 speeds up ResNet-18 (2.3x) but hardly MobileNetV2 (1.08x). So the speedup
depends on the runtime, the export path and the model, not only on the number format. The paper makes the same point about hardware (Sec. 4.2.1) and reports 12% to 50% lower COCO latency on Snapdragon 835 cores (Table 4.4), the same range as our PTQ results.

## 5. AI-tool audit

Two AI tools were used: a chat assistant for planning, and Claude Code for writing, testing and
running the code. `docs/ai-audit-log.md` lists 16 real mistakes. The main patterns:

- **Wrong assumptions about the tools (entries 2, 3).** The plan assumed the `x86`/`fbgemm`
  quantized engines exist (the Windows torch 2.15 build only has `onednn`), and that the
  fake-quant QAT model exports cleanly to QDQ (the exporter rejects [-127, 127]). Small probes
  before the real run caught both.
- **A planned test that would not test the claim (entry 1).** Comparing calibration methods only
  touches activations, while M4 is about weight outliers. Checking the paper text and the ORT
  source led to the weight-clipping variant.
- **Claims stated with more certainty than the evidence (entries 9, 11).** The AI called an
  accuracy loss "int16 saturation" before the 8-bit control was run, and said a thread time limit
  would stop the export hang. It could not, and the full run hung again. Both were corrected after
  the next measurement.
- **Engineering mistakes that cost compute time (entries 5, 10, 13, 14, 16).** 88 MB tracebacks; no
  time limit; a GPU test that crashed the whole kernel; a default `SMOKE = True` that turned a
  re-imported Kaggle run into a smoke run; instructions that let the export notebook read the smoke
  run's models. Each was found from logs (e.g. accuracy moving in steps of 0.2 = 500 test images,
  or FP32 baselines of 70.2 / 55.2 instead of 95.2).
- **Wrong citations (entries 6, 7)** in the differences document, fixed against the PDF.

Every AI claim about an API, a failure cause or a fix had to be checked by running it on the target
platform; several things that worked locally behaved differently on Kaggle.

## 6. Conclusion

On CIFAR-10, INT8 quantization keeps MobileNetV2 and ResNet-18 within about 0.3 points of FP32 (QAT
or per-channel PTQ), makes the model files 3.4-4x smaller, and runs 1.5-2x faster in ONNX Runtime
on an x86 CPU without VNNI. The paper's diagnosis holds: BN folding spreads channel ranges past
100x in MobileNetV2, and per-channel weights fix the per-tensor loss. Its claim that QAT beats PTQ
holds only against per-tensor 7-bit PTQ and disappears against per-channel PTQ on this easy task.
Practical gaps decide what runs and how fast: the ONNX exporter cannot express the [-127, 127]
weight range; the QAT export hung inside the long Kaggle process but works in a fresh one; the
exported QAT MobileNetV2 keeps ReLU6 in float and is slower than FP32 in ORT despite full accuracy;
and PyTorch INT8 does not run on a GPU. Limits: one seed, one dataset, two CPUs, no profiling of the
integer kernels, and M3b stays a gap.