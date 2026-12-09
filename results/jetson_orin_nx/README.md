# Jetson Orin NX 16 GB measurements (Section 3.10, Section 4.5, Table 8)

Raw output of `deploy/run_all_jetson.sh` (commit 7d7bcf6), run on 8–9 Dec 2026 on a Palit Pandora Orin NX Super
(Jetson Orin NX 16 GB), JetPack 6.2.3 (L4T R36.5), CUDA 12.6, cuDNN 9.3, TensorRT 10.3, MAXN_SUPER with jetson_clocks.

- `environment.txt` — software versions, device model, memory, power mode and clocks at the start of the run
- `idle.tegrastats.log` — 30 s without workload (idle power 7.9 W, subtracted in `jetson_benchmark.json`)
- `<model>_<precision>_b<batch>.build.log` / `.trtexec.log` — TensorRT engine build and the 1,000 timed inferences
  (2-s warm-up, spin-wait, median and p95/p99 latency)
- `<model>_<precision>_b<batch>.power.*` / `.tegrastats.log` — the separate 30-s continuous-inference run used for power
- `jetson_benchmark.json` — parsed results of all 100 configurations (`deploy/parse_jetson.py`); in the `.power`
  entries the `batch` and `clips_per_s` fields are not meaningful, use the entry without `.power`
- `table8.csv` — the numbers of Table 8

INT8 engines are built without calibration data (timing and power only, not accuracy). Engine files are not included.
