| model | folds | accuracy mean ± sd | macro-F1 mean ± sd | pooled accuracy |
|---|---|---|---|---|
| full/tinyfeeder_final | 3 | 71.8 ± 2.3 | 72.7 ± 2.4 | 71.8 |
| full/tinyfeeder_stage2_qat | 3 | 72.7 ± 3.0 | 73.5 ± 2.9 | 72.8 |
| full/tinyfeeder_stage1_fp32 | 3 | 72.8 ± 2.7 | 73.6 ± 2.8 | 72.8 |
| full/robust_audio_off | 3 | 69.6 ± 2.5 | 70.4 ± 2.7 | 69.6 |
| full/robust_visual_off | 3 | 60.5 ± 3.5 | 59.9 ± 2.3 | 60.6 |
| full/robust_dark | 3 | 39.0 ± 4.5 | 33.1 ± 8.3 | 38.9 |
| full/robust_turbidity | 3 | 37.2 ± 8.2 | 30.4 ± 9.2 | 37.0 |
| no_kd/tinyfeeder_final | 3 | 73.0 ± 2.9 | 73.7 ± 2.8 | 73.1 |
| no_kd/tinyfeeder_stage2_qat | 3 | 73.2 ± 3.6 | 73.8 ± 3.5 | 73.2 |
| no_kd/tinyfeeder_stage1_fp32 | 3 | 74.2 ± 3.4 | 74.9 ± 3.3 | 74.3 |
| no_kd/robust_audio_off | 3 | 69.7 ± 3.2 | 70.0 ± 3.3 | 69.7 |
| no_kd/robust_visual_off | 3 | 61.1 ± 3.8 | 60.8 ± 3.2 | 61.2 |
| no_kd/robust_dark | 3 | 48.0 ± 4.3 | 44.6 ± 6.1 | 47.9 |
| no_kd/robust_turbidity | 3 | 42.9 ± 4.1 | 35.5 ± 7.3 | 42.9 |
| no_md/tinyfeeder_final | 3 | 71.6 ± 2.1 | 72.2 ± 2.4 | 71.6 |
| no_md/tinyfeeder_stage2_qat | 3 | 72.5 ± 2.6 | 73.1 ± 2.8 | 72.5 |
| no_md/tinyfeeder_stage1_fp32 | 3 | 72.1 ± 2.9 | 72.7 ± 3.3 | 72.1 |
| no_md/robust_audio_off | 3 | 69.2 ± 1.6 | 69.3 ± 1.9 | 69.1 |
| no_md/robust_visual_off | 3 | 26.3 ± 7.0 | 13.3 ± 6.7 | 26.4 |
| no_md/robust_dark | 3 | 38.5 ± 3.4 | 33.9 ± 7.0 | 38.6 |
| no_md/robust_turbidity | 3 | 35.9 ± 5.1 | 25.5 ± 2.8 | 35.8 |
| baseline_mobilenet_v3_large | 3 | 76.4 ± 2.3 | 77.1 ± 2.2 | 76.5 |
| teacher_resnest50d | 3 | 77.4 ± 2.2 | 78.1 ± 2.1 | 77.5 |
| teacher_swin_tiny_patch4_window7_224 | 3 | 77.2 ± 2.1 | 78.0 ± 2.0 | 77.2 |
| teacher_convnext_base | 3 | 77.4 ± 2.2 | 78.2 ± 1.9 | 77.4 |
