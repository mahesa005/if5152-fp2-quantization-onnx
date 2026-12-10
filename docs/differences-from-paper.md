# Where our setup differs from the paper

Paper: Jacob et al., CVPR 2018. Section numbers refer to the CVPR version (the PDF in this
project). Items marked **to verify against the arXiv PDF** come from appendices that are only in
the arXiv version (1712.05877) and have not been checked yet.

1. **uint8 vs int8 is only a shift.** The paper stores weights and activations as uint8 and
   notes that int8 "with suitably modified zero-points" is equivalent (Sec. 2.4); int8 weights
   in [-127, 127] are the same integers as uint8 in [1, 255] shifted by 128. The reason for
   avoiding -128 is a kernel optimization described in Appendix B (**to verify against the arXiv
   PDF**). Reason it matters here: our int8 / uint8 mix is not a different scheme, only a
   different storage convention.
2. **Weight ranges: min/max with zero point vs symmetric.** The paper sets the weight range to
   [min w, max w], nudged so 0.0 is exactly representable, which gives a zero point (Sec. 3.1);
   ours are symmetric (zero point 0, scale = max|w| / 127). Reason: symmetric int8 weights are
   what ORT and the PyTorch x86/onednn backends expect for fast u8 x s8 kernels.
3. **BatchNorm folding.** The paper keeps BN in the training graph and simulates folding
   during QAT, using batch statistics and switching to moving averages (Sec. 3.2, Fig. C.7,
   C.8); we fold BN statically with the trained running statistics before QAT, so BN is frozen
   during QAT. Reason: it is simpler, and it makes the QAT, PTQ and FP32 ONNX models start
   from the same folded weights.
4. **Activation clamp.** In the paper, ReLU6 is fused into the saturating cast to uint8 at the
   end of the integer kernel (Sec. 2.4); our exported QAT INT8 graph keeps float `Clip` nodes
   between DequantizeLinear and QuantizeLinear (35 in MobileNetV2 after ORT optimization in the
   smoke run, see `onnx_ops.json`). Reason: this is what the PyTorch exporter produces, and it
   is one cause of extra Q/DQ pairs and lost speed.
5. **What "7-bit" means.** The paper's 7-bit runs set n = 2^7 levels in Eq. 12, which applies
   to weights and activations (Sec. 4.1.2); ORT's `reduce_range=True` only makes the weights
   7-bit, activations stay 8-bit. Reason: our 7-bit numbers are therefore not the paper's 7-bit
   setting.
6. **Training length, delay, learning rate.** The paper disables activation quantization for
   "50 thousand to 2 million steps" (Sec. 3.1) and 500 thousand steps for its COCO detector
   (Sec. 4.2.2; the "500,000 steps" figure is for detection, not for the ImageNet classifiers); we delay for one epoch (391 steps at batch 128 on CIFAR-10). The paper's
   learning rates are in Appendix D (**to verify against the arXiv PDF**; the value 1e-5 for
   ResNet is our reading, not checked); we use 1e-3 (primary) and 1e-4 (sensitivity run).
   Reason: compute budget; the delay keeps the same purpose (let ranges settle first).
7. **EMA decay.** The paper only says the smoothing parameter is "close to 1" (Sec. 3.1); our
   observers use PyTorch's `MovingAverageMinMaxObserver` default `averaging_constant=0.01`,
   i.e. decay 0.99. Reason: no value to copy from the paper.
8. **Requantization.** The paper rescales the int32 accumulator with a fixed-point multiplier
   M0 in [0.5, 1) and a bit shift (Sec. 2.2, Eq. 6); we have not verified how ORT (MLAS) or
   PyTorch (onednn / fbgemm) requantize. Reason: noted as an open gap; results may differ by
   rounding.
9. **Per-channel weights.** The paper uses one range per layer (Sec. 2); we add per-channel
   PTQ variants. Reason: to test the paper's own failure-mode explanation (claim M3).
10. **Hardware and kernels.** The paper benchmarks on ARM phones with gemmlowp; we use x86
    ONNX Runtime CPU. Reason: available hardware. Whether int16 saturation happens depends on
    the CPU (VNNI or not), see `kernel_check.csv`.
