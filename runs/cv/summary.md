| model | folds | accuracy mean ± sd | macro-F1 mean ± sd | pooled accuracy |
|---|---|---|---|---|
| full/tinyfeeder_final | 5 | 67.8 ± 4.5 | 68.9 ± 4.7 | 67.6 |
| full/tinyfeeder_stage2_qat | 5 | 68.2 ± 2.8 | 69.1 ± 2.8 | 68.2 |
| full/tinyfeeder_stage1_fp32 | 5 | 67.8 ± 3.6 | 68.7 ± 3.8 | 67.7 |
| full/robust_audio_off | 5 | 64.9 ± 5.3 | 65.8 ± 5.7 | 64.7 |
| full/robust_visual_off | 5 | 55.1 ± 1.5 | 52.7 ± 1.5 | 55.0 |
| full/robust_dark | 5 | 44.3 ± 11.2 | 40.7 ± 12.7 | 45.0 |
| full/robust_turbidity | 5 | 44.6 ± 4.2 | 37.9 ± 4.0 | 44.3 |
| no_kd/tinyfeeder_final | 5 | 69.1 ± 5.7 | 70.2 ± 5.6 | 68.9 |
| no_kd/tinyfeeder_stage2_qat | 5 | 67.4 ± 4.8 | 68.2 ± 4.8 | 67.3 |
| no_kd/tinyfeeder_stage1_fp32 | 5 | 69.2 ± 3.9 | 70.1 ± 3.6 | 69.1 |
| no_kd/robust_audio_off | 5 | 65.0 ± 5.8 | 65.4 ± 5.8 | 64.8 |
| no_kd/robust_visual_off | 5 | 55.4 ± 1.2 | 54.5 ± 1.8 | 55.4 |
| no_kd/robust_dark | 5 | 43.7 ± 6.4 | 42.8 ± 6.5 | 43.5 |
| no_kd/robust_turbidity | 5 | 46.8 ± 11.2 | 43.0 ± 13.9 | 46.3 |
| no_md/tinyfeeder_final | 5 | 66.2 ± 5.9 | 67.4 ± 5.6 | 66.1 |
| no_md/tinyfeeder_stage2_qat | 5 | 65.2 ± 5.7 | 66.5 ± 5.3 | 65.1 |
| no_md/tinyfeeder_stage1_fp32 | 5 | 66.2 ± 6.2 | 67.4 ± 5.8 | 66.3 |
| no_md/robust_audio_off | 5 | 63.0 ± 5.9 | 64.0 ± 5.7 | 62.8 |
| no_md/robust_visual_off | 5 | 34.8 ± 5.3 | 21.9 ± 10.4 | 34.8 |
| no_md/robust_dark | 5 | 33.7 ± 4.5 | 21.1 ± 9.4 | 33.9 |
| no_md/robust_turbidity | 5 | 40.0 ± 8.6 | 32.4 ± 8.9 | 40.4 |
| baseline_mobilenet_v3_large | 5 | 73.5 ± 5.2 | 74.4 ± 5.0 | 73.1 |
| teacher_resnest50d | 5 | 71.9 ± 5.5 | 72.5 ± 5.6 | 71.4 |
| teacher_swin_tiny_patch4_window7_224 | 5 | 73.2 ± 6.3 | 74.4 ± 6.2 | 72.7 |
| teacher_convnext_base | 5 | 73.7 ± 6.0 | 74.7 ± 5.8 | 73.2 |
