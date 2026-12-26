# TreeMort Adaptation Report (Finnish → Swiss)

## 1. Objectives
- Adapt TreeMort from Finnish RGBNIR 25 cm imagery to Swiss RGB 10 cm imagery.
- Establish baselines (B0/B1), transfer (T1/A1), and ablation variants (A2–A4).
- Measure inference throughput and stabilize the ROCm pipeline on LUMI (ROCm/MI250X).
- Provide a reproducible training/inference recipe (configs, scripts, env setup).

## 2. Data & Preprocessing
- **Datasets**
  - Finland: 25 cm RGBNIR → stored as 4‑channel HDF5.
  - Switzerland: 10 cm RGB → stored as 3‑channel HDF5.
- **Channel handling**: Training configs control channel selection via `channel-indices`; synthetic NIR (A2) is optional.
- **Normalization**: 0–1 scaling on the fly; mean/std normalization removed.
- **Tiling/overlap**: Sliding window 256/128 (50% overlap) for training and inference.
- **Splits**: Stratified by region with fixed val/test ratios; Swiss val/test restored after earlier imbalance fixes.
- **Annotations**: Swiss canopies smaller and denser; Finnish canopies larger/sparser—drives postproc tuning.
- **HDF5 creation**: `nir-rgb-order` fixed; stats embedded; same 4‑ch Finland HDF5 serves RGB and RGBI via `channel-indices`.

## 3. Models / Experiments
- **B0**: Finland RGB (3‑ch), trained/tested on Finland.
- **B1**: Swiss RGB scratch (10 cm).
- **T1/A1**: Transfer Finland → Swiss, RGB, progressive freeze (3 epochs).
- **A2**: Transfer with synthetic RGBI (4‑ch).
- **A3**: Transfer with Swiss downsampled to 25 cm (scale ~0.4 after crop).
- **A4**: Transfer with immediate unfreeze (freeze‑epochs = 0).
- Run IDs and output dirs use `run-id` in the model configs; output root comes from `TREEMORT_OUTPUT_DIR`.
- **Loss/activation**: Hybrid loss + sigmoid; thresholds in configs (segment/centroid/hybrid).
- **Augmentations**: Train-only; brightness/contrast/gamma/hue/saturation/noise/scale/blur set via data configs.
- **Checkpoint handling**: First-conv channel mismatch auto-adapted (3↔4); resume/load respects `run-id` and `output-dir`.

## 4. Key Results (Swiss test)
**Baselines / Transfer**
| Metric (Swiss test) | B0 (Fin) | B1 (CH) | T1/A1 (Fin→CH) |
| --- | --- | --- | --- |
| Pixel IoU | 0.195 | 0.206 | 0.215 |
| Tree IoU | 0.193 | 0.229 | 0.234 |
| Pixel F1 | 0.240 | 0.248 | 0.259 |
| Centroid F1 | 0.627 | 0.674 | 0.702 |
| Centroid Recall | 0.514 | 0.548 | 0.603 |

**Ablations (Swiss test)**
| Metric | A1 (T1) | A2 (RGBI) | A3 (25 cm DS) | A4 (Immediate) |
| --- | --- | --- | --- | --- |
| Pixel IoU | 0.215 | 0.210 | 0.215 | **0.216** |
| Tree IoU | 0.234 | 0.229 | 0.235 | **0.235** |
| Pixel F1 | 0.259 | 0.253 | 0.260 | **0.260** |
| Centroid F1 | 0.702 | 0.702 | **0.710** | 0.709 |
| Centroid Recall | 0.603 | 0.591 | 0.614 | **0.622** |

**Findings**
- Transfer (T1/A1) beats Swiss scratch (B1) modestly; Finnish scratch (B0) does not generalize to Swiss.
- Immediate unfreeze (A4) and downsampled Swiss (A3) give the best recall/F1; gains are small but consistent.
- Synthetic RGBI (A2) does not help; it lowers recall despite higher precision.
- Recall is the main differentiator; precision varies modestly across runs.

## 5. Inference Throughput
- Measured on Swiss 10 cm image (~37 MP): ~49 s end‑to‑end.
- Throughput: ~0.75 MP/s ≈ ~27 km²/h at 10 cm (includes 50% overlap).
- Resolution scaling: at 25 cm (same overlap/patch), pixels per km² drop ~6× → ~170 km²/h per km² equivalent, with similar MP/s.
- Dominant cost: sliding‑window inference; postproc/I/O are minor (~2 s total).
- Patch/stride are major levers for speed vs. edge artifacts; batch size limited by VRAM (MI250X).

## 6. Postprocessing (Swiss 10 cm, current)
- `fit-ellipses = False` (keep watershed contours).
- `min-area = 0.5 m²`, `min-distance = 12`, `dilation = 2`, `erosion = 0`, `blur-sigma = 1.5`.
- `segment-threshold = 0.45`, `centroid-threshold = 0.55`, `max-aspect-ratio = 3.0`, `min-solidity = 0.85`.
- Goal: reduce over‑splitting at 10 cm; can tighten/relax thresholds and min-distance as needed based on overlays.
- Knobs to reduce splitting further: raise `min-distance`, `centroid-threshold`, `blur-sigma`; or increase `min-area`. To recover missed trees, lower these gradually.

## 7. Environment / HPC Notes
- ROCm stack on LUMI: torch/vision/audio 2.2.2+rocm5.7 in venv; avoid CUDA wheels.
- MIOpen cache: set `MIOPEN_USER_DB_PATH` (and `MIOPEN_CACHE_DIR/HIP_CACHE_DIR`) to a writable scratch path in job scripts to silence unwritable cache errors.
- Inference flags: `--post-process`, `--no-fit-ellipses`, `--list-file <txt>`. Use `submit_inference.sh` with these forwarded.
- Output dirs driven by config `output-dir` (env `TREEMORT_OUTPUT_DIR`); run separation via `run-id`.
- Submission scripts: `submit_treemort.sh` for training; `submit_inference.sh` for inference. Venv activation and module load happen inside SBATCH; `--export=ALL` used to propagate env.
- HuggingFace models are not pre-downloaded in inference scripts (to avoid torch.load CVE check on older torch); download separately if needed with a safe torch build.

## 8. Next Steps
- Postprocessing: continue tuning Swiss 10 cm to reduce over‑splitting (min-distance/threshold sweeps); consider light simplification of contours if needed.
- Speed/coverage: experiment with larger stride or mixed window sizes to trade speed vs. edge artifacts; benchmark multi-image batches.
- Model: consider small LR warmup for transfer runs; validate A3/A4 on more tiles to confirm stability.
- Monitoring: add quick overlay QA for a few tiles per run (contours vs. GT) to catch over/under-segmentation early.
