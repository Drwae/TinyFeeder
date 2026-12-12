# Session-level CV statistics (cv)

Folds [0, 1, 2, 3, 4]; 7,104 test clips from 40 sessions; class counts {'None': 1181, 'Weak': 2143, 'Medium': 1775, 'Strong': 2005}. Cluster bootstrap: 2000 resamples of sessions, seed 0.

| model | accuracy mean ± SD over folds | pooled accuracy [95% CI] | pooled macro-F1 |
|---|---|---|---|
| full/robust_audio_off | 64.9 ± 5.3 | 64.7 [60.7, 68.6] | 65.9 |
| full/robust_turbidity | 44.6 ± 4.2 | 44.3 [41.0, 48.0] | 36.7 |
| full/tinyfeeder_final | 67.8 ± 4.5 | 67.6 [63.6, 71.3] | 68.9 |
| full/robust_visual_off | 55.1 ± 1.5 | 55.0 [51.3, 58.5] | 52.7 |
| full/robust_dark | 44.3 ± 11.2 | 45.0 [40.3, 49.7] | 44.8 |
| full/tinyfeeder_stage2_qat | 68.2 ± 2.8 | 68.2 [64.4, 71.9] | 69.2 |
| full/tinyfeeder_stage1_fp32 | 67.8 ± 3.6 | 67.7 [63.9, 71.4] | 68.9 |
| no_kd/robust_audio_off | 65.0 ± 5.8 | 64.8 [60.5, 68.8] | 65.4 |
| no_kd/robust_turbidity | 46.8 ± 11.2 | 46.3 [41.7, 51.1] | 42.5 |
| no_kd/tinyfeeder_final | 69.1 ± 5.7 | 68.9 [64.9, 72.6] | 70.2 |
| no_kd/robust_visual_off | 55.4 ± 1.2 | 55.4 [51.4, 59.3] | 54.6 |
| no_kd/robust_dark | 43.7 ± 6.4 | 43.5 [40.4, 46.5] | 44.6 |
| no_kd/tinyfeeder_stage2_qat | 67.4 ± 4.8 | 67.3 [63.5, 70.8] | 68.2 |
| no_kd/tinyfeeder_stage1_fp32 | 69.2 ± 3.9 | 69.1 [65.0, 73.0] | 70.0 |
| no_md/robust_audio_off | 63.0 ± 5.9 | 62.8 [58.5, 67.1] | 64.1 |
| no_md/robust_turbidity | 40.0 ± 8.6 | 40.4 [36.3, 43.9] | 34.3 |
| no_md/tinyfeeder_final | 66.2 ± 5.9 | 66.1 [62.1, 69.9] | 67.4 |
| no_md/robust_visual_off | 34.8 ± 5.3 | 34.8 [32.0, 37.3] | 23.8 |
| no_md/robust_dark | 33.7 ± 4.5 | 33.9 [31.0, 36.6] | 22.8 |
| no_md/tinyfeeder_stage2_qat | 65.2 ± 5.7 | 65.1 [60.9, 69.2] | 66.7 |
| no_md/tinyfeeder_stage1_fp32 | 66.2 ± 6.2 | 66.3 [61.8, 70.6] | 67.6 |
| baseline_mobilenet_v3_large | 73.5 ± 5.2 | 73.1 [68.7, 77.3] | 74.2 |
| teacher_resnest50d | 71.9 ± 5.5 | 71.4 [67.0, 75.9] | 72.4 |
| teacher_swin_tiny_patch4_window7_224 | 73.2 ± 6.3 | 72.7 [68.0, 77.4] | 74.1 |
| teacher_convnext_base | 73.7 ± 6.0 | 73.2 [68.2, 77.8] | 74.5 |

| comparison | a | b | Δ points [95% CI] | McNemar χ² | p |
|---|---|---|---|---|---|
| Deployed vs MobileNetV3-L | no_kd/tinyfeeder_final | baseline_mobilenet_v3_large | -4.2 [-8.0, -0.8] | 66.1 | 4.2e-16 |
| Deployed vs ResNeSt-50d | no_kd/tinyfeeder_final | teacher_resnest50d | -2.5 [-7.1, +1.8] | 20.8 | 5e-06 |
| Deployed vs Swin-T | no_kd/tinyfeeder_final | teacher_swin_tiny_patch4_window7_224 | -3.8 [-8.1, +0.4] | 49.1 | 2.4e-12 |
| Deployed vs ConvNeXt-B | no_kd/tinyfeeder_final | teacher_convnext_base | -4.3 [-9.0, +0.0] | 61.1 | 5.5e-15 |
| QAT vs FP32, full pipeline | full/tinyfeeder_stage2_qat | full/tinyfeeder_stage1_fp32 | +0.5 [-1.2, +2.1] | 1.8 | 0.18 |
| Deployed vs its FP32 stage-1 model | no_kd/tinyfeeder_final | no_kd/tinyfeeder_stage1_fp32 | -0.2 [-2.0, +1.4] | 0.2 | 0.69 |
| Stage-3 fine-tuning vs stage-2 QAT, no KD | no_kd/tinyfeeder_final | no_kd/tinyfeeder_stage2_qat | +1.7 [+0.1, +3.4] | 21.5 | 3.5e-06 |
| Distillation: full vs no KD | full/tinyfeeder_final | no_kd/tinyfeeder_final | -1.3 [-2.8, +0.2] | 10.5 | 0.0012 |
| Stage-3 distillation vs stage-2 QAT, full | full/tinyfeeder_final | full/tinyfeeder_stage2_qat | -0.6 [-2.0, +0.9] | 2.9 | 0.09 |
| Modality dropout: full vs no MD | full/tinyfeeder_final | no_md/tinyfeeder_final | +1.5 [-0.2, +3.3] | 13.6 | 0.00023 |
| Same settings, two runs (stage-1, full vs no KD) | full/tinyfeeder_stage1_fp32 | no_kd/tinyfeeder_stage1_fp32 | -1.4 [-2.8, +0.1] | 15.1 | 0.0001 |
| MD effect, audio removed | full/robust_audio_off | no_md/robust_audio_off | +1.9 [+0.2, +3.7] | 19.1 | 1.2e-05 |
| MD effect, video removed | full/robust_visual_off | no_md/robust_visual_off | +20.2 [+16.5, +24.1] | 806.3 | 2.3e-177 |
| MD effect, dark video | full/robust_dark | no_md/robust_dark | +11.2 [+6.5, +16.1] | 151.3 | 9.2e-35 |
| MD effect, turbid video | full/robust_turbidity | no_md/robust_turbidity | +3.9 [-0.7, +9.0] | 62.1 | 3.3e-15 |
| No KD vs KD, dark video | no_kd/robust_dark | full/robust_dark | -1.5 [-7.0, +4.0] | 4.9 | 0.027 |
| No KD vs KD, turbid video | no_kd/robust_turbidity | full/robust_turbidity | +2.0 [-1.0, +5.3] | 15.4 | 8.8e-05 |

Deployed model (no_kd/tinyfeeder_final): per-class F1 None 0.925, Weak 0.721, Medium 0.423, Strong 0.739

Confusion matrix (rows: true None/Weak/Medium/Strong):

      1101     40     16     24
        37   1618    466     22
        25    594    717    439
        37     94    414   1460
