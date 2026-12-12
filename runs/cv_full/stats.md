# Session-level CV statistics (cv_full)

Folds [0, 1, 3]; 16,524 test clips from 99 sessions; class counts {'None': 2941, 'Weak': 4912, 'Medium': 4080, 'Strong': 4591}. Cluster bootstrap: 2000 resamples of sessions, seed 0.

| model | accuracy mean ± SD over folds | pooled accuracy [95% CI] | pooled macro-F1 |
|---|---|---|---|
| full/robust_audio_off | 69.6 ± 2.5 | 69.6 [66.8, 72.2] | 70.4 |
| full/robust_turbidity | 37.2 ± 8.2 | 37.0 [33.8, 40.3] | 30.4 |
| full/tinyfeeder_final | 71.8 ± 2.3 | 71.8 [69.2, 74.3] | 72.8 |
| full/robust_visual_off | 60.5 ± 3.5 | 60.6 [58.1, 62.7] | 60.1 |
| full/robust_dark | 39.0 ± 4.5 | 38.9 [36.4, 41.4] | 33.9 |
| full/tinyfeeder_stage2_qat | 72.7 ± 3.0 | 72.8 [69.9, 75.4] | 73.6 |
| full/tinyfeeder_stage1_fp32 | 72.8 ± 2.7 | 72.8 [70.0, 75.6] | 73.7 |
| no_kd/robust_audio_off | 69.7 ± 3.2 | 69.7 [66.7, 72.6] | 70.2 |
| no_kd/robust_turbidity | 42.9 ± 4.1 | 42.9 [40.2, 45.5] | 36.0 |
| no_kd/tinyfeeder_final | 73.0 ± 2.9 | 73.1 [70.2, 75.8] | 73.9 |
| no_kd/robust_visual_off | 61.1 ± 3.8 | 61.2 [58.8, 63.4] | 61.0 |
| no_kd/robust_dark | 48.0 ± 4.3 | 47.9 [45.7, 50.1] | 46.5 |
| no_kd/tinyfeeder_stage2_qat | 73.2 ± 3.6 | 73.2 [70.4, 75.9] | 73.9 |
| no_kd/tinyfeeder_stage1_fp32 | 74.2 ± 3.4 | 74.3 [71.1, 77.2] | 75.0 |
| no_md/robust_audio_off | 69.2 ± 1.6 | 69.1 [66.1, 71.9] | 69.5 |
| no_md/robust_turbidity | 35.9 ± 5.1 | 35.8 [33.3, 38.3] | 25.3 |
| no_md/tinyfeeder_final | 71.6 ± 2.1 | 71.6 [68.7, 74.2] | 72.3 |
| no_md/robust_visual_off | 26.3 ± 7.0 | 26.4 [24.3, 28.5] | 23.2 |
| no_md/robust_dark | 38.5 ± 3.4 | 38.6 [36.3, 40.8] | 38.2 |
| no_md/tinyfeeder_stage2_qat | 72.5 ± 2.6 | 72.5 [69.8, 75.1] | 73.2 |
| no_md/tinyfeeder_stage1_fp32 | 72.1 ± 2.9 | 72.1 [69.2, 74.8] | 72.8 |
| baseline_mobilenet_v3_large | 76.4 ± 2.3 | 76.5 [73.7, 79.1] | 77.2 |
| teacher_resnest50d | 77.4 ± 2.2 | 77.5 [74.8, 79.9] | 78.2 |
| teacher_swin_tiny_patch4_window7_224 | 77.2 ± 2.1 | 77.2 [74.6, 79.5] | 78.1 |
| teacher_convnext_base | 77.4 ± 2.2 | 77.4 [74.6, 80.0] | 78.3 |

| comparison | a | b | Δ points [95% CI] | McNemar χ² | p |
|---|---|---|---|---|---|
| Deployed vs MobileNetV3-L | no_kd/tinyfeeder_final | baseline_mobilenet_v3_large | -3.4 [-5.6, -1.2] | 108.6 | 2e-25 |
| Deployed vs ResNeSt-50d | no_kd/tinyfeeder_final | teacher_resnest50d | -4.4 [-6.6, -2.2] | 185.3 | 3.3e-42 |
| Deployed vs Swin-T | no_kd/tinyfeeder_final | teacher_swin_tiny_patch4_window7_224 | -4.1 [-6.4, -1.8] | 150.2 | 1.6e-34 |
| Deployed vs ConvNeXt-B | no_kd/tinyfeeder_final | teacher_convnext_base | -4.3 [-6.9, -1.8] | 169.2 | 1.1e-38 |
| QAT vs FP32, full pipeline | full/tinyfeeder_stage2_qat | full/tinyfeeder_stage1_fp32 | -0.0 [-1.1, +1.0] | 0.0 | 0.85 |
| Deployed vs its FP32 stage-1 model | no_kd/tinyfeeder_final | no_kd/tinyfeeder_stage1_fp32 | -1.2 [-2.1, -0.3] | 31.3 | 2.2e-08 |
| Stage-3 fine-tuning vs stage-2 QAT, no KD | no_kd/tinyfeeder_final | no_kd/tinyfeeder_stage2_qat | -0.2 [-0.9, +0.6] | 0.6 | 0.46 |
| Distillation: full vs no KD | full/tinyfeeder_final | no_kd/tinyfeeder_final | -1.2 [-2.5, +0.1] | 21.1 | 4.4e-06 |
| Stage-3 distillation vs stage-2 QAT, full | full/tinyfeeder_final | full/tinyfeeder_stage2_qat | -0.9 [-1.8, +0.0] | 16.4 | 5.1e-05 |
| Modality dropout: full vs no MD | full/tinyfeeder_final | no_md/tinyfeeder_final | +0.3 [-1.0, +1.5] | 0.8 | 0.38 |
| Same settings, two runs (stage-1, full vs no KD) | full/tinyfeeder_stage1_fp32 | no_kd/tinyfeeder_stage1_fp32 | -1.5 [-2.6, -0.3] | 38.1 | 6.8e-10 |
| MD effect, audio removed | full/robust_audio_off | no_md/robust_audio_off | +0.4 [-1.0, +2.1] | 2.2 | 0.14 |
| MD effect, video removed | full/robust_visual_off | no_md/robust_visual_off | +34.2 [+31.3, +37.1] | 3544.7 | 0 |
| MD effect, dark video | full/robust_dark | no_md/robust_dark | +0.4 [-2.8, +3.8] | 0.5 | 0.49 |
| MD effect, turbid video | full/robust_turbidity | no_md/robust_turbidity | +1.2 [-0.9, +3.7] | 19.0 | 1.3e-05 |
| No KD vs KD, dark video | no_kd/robust_dark | full/robust_dark | +9.0 [+6.1, +11.8] | 434.0 | 2.2e-96 |
| No KD vs KD, turbid video | no_kd/robust_turbidity | full/robust_turbidity | +5.9 [+2.6, +8.7] | 373.4 | 3.3e-83 |

Deployed model (no_kd/tinyfeeder_final): per-class F1 None 0.916, Weak 0.760, Medium 0.513, Strong 0.766

Confusion matrix (rows: true None/Weak/Medium/Strong):

      2664    160     66     51
        69   3907    828    108
        45   1135   1997    903
        95    172    818   3506
