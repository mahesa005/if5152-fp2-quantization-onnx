# qat_export on Kaggle, with the wrong input

`notebooks/qat_export.ipynb` ran on Kaggle (notebook `mahesa005/qat-export`, torch 2.11.0+cu130,
engine x86, 4 CPUs). Its input was the main notebook's latest *successful* version, which was a
`SMOKE = True` CPU run (models trained on 2,000 images for 1 epoch), not the full run (that
version ended in ERROR at the GPU-INT8 stage). The FP32 baselines in these CSVs (70.2 and 55.2)
are the smoke run's.

Use these files only for the export status: on Kaggle every export ran in its own process and
finished in 5-10 s (`qdq_orig` fails with the (-127, 127) error as expected; `qdq_m128` and
`int8` succeed for both models and both QAT runs). The accuracy and latency numbers are not
results of the study. The valid QAT-to-ONNX results, on the full-run models, are in
`results/qat_export/` (run on the local laptop).
