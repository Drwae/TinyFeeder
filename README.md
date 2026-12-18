# TinyFeeder

**Compact audio-visual fish feeding intensity recognition for edge devices, evaluated by session-level cross-validation on the public AV-FFIA dataset.**

[![tests](https://github.com/Drwae/TinyFeeder/actions/workflows/ci.yml/badge.svg)](https://github.com/Drwae/TinyFeeder/actions/workflows/ci.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23640937.svg)](https://doi.org/10.5281/zenodo.23640937)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Reference implementation of

> W. M. Elmessery, A. M. Alnemari, H. A. Hassanien, A. O. Abbas, A. T. Mansour, M. Ashour, F. M. Gebru, M. M. Mahmoud.
> *Compact audio visual fish feeding intensity recognition for edge devices under session level cross validation.* Scientific Reports (under revision, 2026).

TinyFeeder classifies fish feeding intensity (none / weak / medium / strong) from a synchronized RGB frame and an underwater-acoustic log-Mel spectrogram (428,068 parameters, 0.45 MB with mixed INT8/FP16 weights). Release 2.0.0 contains everything needed to regenerate the article's tables: per-fold predictions of every model (`runs/cv`, `runs/cv_full`), the single-split runs (`runs/avffia*`), the final TinyFeeder weights, and the raw Jetson Orin NX 16 GB benchmark logs (`runs/jetson_orin_nx`).

![pipeline](docs/figures/samples.png)

## Pipeline

| Stage | What it does | Code |
|---|---|---|
| 0 Data | video-level, leakage-free train/val/test split (64/16/20) | `tinyfeeder/data/` |
| 1 HW-NAS | NSGA-II over IR / MBConv / DWSep blocks; objectives: accuracy, predicted latency, parameters; gradient-boosted latency predictor trained on device profiles | `tinyfeeder/nas/search.py` |
| 2 Mixed-precision QAT | per-layer INT8 sensitivity analysis, most sensitive 15% of layers in FP16, symmetric per-channel weights, asymmetric EMA-observed activations, STE | `tinyfeeder/quant/fakequant.py` |
| 3 Multi-teacher KD | ensemble soft targets (τ = 4), feature hints with learned projections, attention transfer; two-phase β schedule | `tinyfeeder/distill/losses.py` |
| Deploy | ONNX → TensorRT (INT8/FP16), ONNX → TFLite / Edge TPU, real-time feeding controller with confidence fallback | `deploy/` |

`scripts/run_pipeline.py` chains every stage; each stage writes its artefacts to `runs/<name>/` and is skipped if they already exist.

## Quick start (synthetic data, CPU, ~1-2 h)

```bash
git clone https://github.com/Drwae/TinyFeeder.git && cd TinyFeeder
pip install -e ".[dev]"
pytest -q                                                       # unit tests
python scripts/run_pipeline.py --config configs/demo_synthetic.yaml
python scripts/make_figures.py --run runs/demo_synthetic --data data/synthetic/avffia_synth.npz
```

The demo generates a synthetic AV-FFIA-like dataset (240 sessions, 7,680 paired samples, three synthetic farms; see [docs/DATA.md](docs/DATA.md)) and runs the full pipeline at reduced resolution (96 px frames, 64×64 spectrograms) with small torchvision teachers.

## Demonstration run on synthetic data

> ⚠️ **These numbers come from synthetic data and a CPU-sized configuration. They demonstrate that the pipeline runs end-to-end; they are not, and must not be quoted as, results of the article. The article's experiments use the public AV-FFIA dataset with `configs/avffia.yaml` (see [docs/REPRODUCE.md](docs/REPRODUCE.md)).**

| Model | Params | Size (MB) | Test acc. (%) | Macro-F1 | Weighted-F1 |
|---|---:|---:|---:|---:|---:|
| Teacher: resnet18 | 11.57M | 46.3 | 84.8 | 0.852 | 0.847 |
| Teacher: mobilenet_v3_large | 3.37M | 13.5 | 74.6 | 0.735 | 0.744 |
| Teacher: shufflenet_v2_x1_0 | 1.65M | 6.6 | 83.4 | 0.835 | 0.833 |
| TinyFeeder, Stage 1 (FP32, NAS arch.) | 199K | 0.80 | 83.8 | 0.842 | 0.838 |
| TinyFeeder, Stage 2 (+ mixed-precision QAT) | 199K | 0.21 | 82.1 | 0.826 | 0.822 |
| **TinyFeeder, Stage 3 (+ multi-teacher KD)** | 199K | 0.21 | 81.8 | 0.824 | 0.818 |

- Data: 153/38/49 videos (train/val/test), 1568 test samples; video overlap between train and test: 0.
- HW-NAS: 73 architectures evaluated, 10 on the Pareto front; latency predictor (XGBoost, 300 profiled architectures) hold-out MAPE 9.7%.
- Selected architecture: 199K parameters (62K visual, 116K acoustic, 21K fusion), 70.8 MFLOPs at 96 px.
- Mixed precision: 5 of 32 layers in FP16; deployment size 0.21 MB vs 0.80 MB FP32. Same-budget ablations (val. acc.): int8 per channel 84.1%, int8 per tensor 83.9%.
- Final model: test accuracy 81.8% (bootstrap 95% CI 79.9–83.7%); ONNX Runtime CPU latency 0.84 ms (median, host CPU, batch 1).
- Modality reliance: mean visual weight α_v 0.60 on clean inputs, 0.61 under added turbidity; accuracy with camera failure 42.4%, with hydrophone failure 81.6%.

<p align="center">
<img src="docs/figures/nas_pareto.png" width="49%"> <img src="docs/figures/confusion_matrix.png" width="40%"><br>
<img src="docs/figures/training_curves.png" width="49%"> <img src="docs/figures/robustness.png" width="49%">
</p>

The complete outputs of this run (`splits.json`, NAS search log and Pareto front, sensitivity analysis, training histories, test predictions, ONNX model and the final checkpoint) are in [`runs/demo_synthetic/`](runs/demo_synthetic).

## Reproducing the article

The complete protocol — downloading and converting the public AV-FFIA dataset
(Cui *et al.*, IEEE T-ASE 2024), session-level splitting, Jetson profiling for
the hardware-aware search, training, on-device benchmarking and generation of
every table from one set of saved predictions — is in
[docs/REPRODUCE.md](docs/REPRODUCE.md). In short:

```bash
python scripts/prepare_avffia.py --video-root <...> --audio-root <...> --out data/avffia/avffia_224.npz
python scripts/run_pipeline.py --config configs/avffia.yaml --device cuda --workers 8
python scripts/paper_tables.py --run runs/avffia --jetson runs/avffia/jetson_benchmark.json
```

### Replication on the complete AV-FFIA release (`runs/cv_full`)

Section 4.6 of the article repeats the five-fold session-level cross-validation with unchanged code (commit
`03f022f`, `configs/avffia_md.yaml`) on the complete release: all four Zenodo records, 27,067 paired clips from 164
recording sessions. Folds 0, 1 and 3 were completed (99 sessions, 16,524 test clips); folds 2 and 4 did not complete
within the 12-h limit of the cloud GPU jobs and are not reported. Folds 2 and 4 were completed after the revision
was submitted (December 2026, unchanged code and configuration); they are not part of the article's Section 4.6. For
the deployed model (`no_kd`), `runs/cv_full/no_kd_session_counts_all_folds.csv` gives, for all 164 sessions and all
five folds, the held-out fold and the expert and predicted clip counts per class; it is the input of the meal-ahead
forecasting study of Alnemari et al. (FeedForecast). `runs/cv_full` holds, per completed fold and variant
(`shared`, `full`, `no_kd`, `no_md`), the configuration, the session splits, the stage summaries, the pipeline log
and the test-set predictions of every model (`predictions/*.npz`: true label `y`, prediction `p`, class
probabilities `prob`, session `unit`); `folds.json` and `sessions.csv` give the fold assignment and the session index
(trained weights are not included). Tables 9 and 10 of the article are regenerated by

```bash
python scripts/cv_sessions.py --config configs/avffia_md.yaml --out runs/cv_full --summary-only   # summary.{json,md}
python scripts/cv_stats.py --out runs/cv_full                                                     # stats.{json,md}
```

## Repository layout

```
tinyfeeder/
  models/      TinyFeeder (visual encoder, acoustic encoder, gated fusion), teachers
  data/        synthetic generator, dataset + augmentation, video-level split
  nas/         search space, latency predictor, NSGA-II, constrained selection
  quant/       fake-quantization (INT8 / FP16), sensitivity analysis helpers
  distill/     multi-teacher KD losses and β schedule
  engine.py    training / evaluation loops, metrics, latency and FLOP counting
scripts/       prepare_avffia.py, run_pipeline.py, cv_sessions.py, cv_stats.py, paper_tables.py, make_figures.py
deploy/        device profiler, Jetson benchmark + parser, TensorRT build, calibration, TFLite notes, feeding controller
configs/       demo_synthetic.yaml, avffia.yaml
runs/          outputs of the synthetic demonstration run; cv_full: replication on the complete AV-FFIA release
tests/         unit tests (split leakage, QAT, KD, NSGA-II, model)
```

## Citation

Please cite the article (see [CITATION.cff](CITATION.cff)) and this software:

```bibtex
@software{tinyfeeder_code_2026,
  author  = {Elmessery, Wael M. and Alnemari, Ashwaq M. and Hassanien, Hesham A. and Abbas, Ahmed O. and
             Mansour, Abdallah Tageldein and Ashour, Mohamed and Gebru, Fsaha Mebrahtu and Mahmoud, Mohamed Metwally},
  title   = {TinyFeeder: reference implementation},
  year    = {2026},
  version = {1.0.0},
  doi     = {10.5281/zenodo.23640937},
  url     = {https://github.com/Drwae/TinyFeeder}
}
```

## License

Code: MIT. Synthetic data generated by this repository: CC BY 4.0.
