# Changelog

All notable changes to medsam-p150 are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.3.2] - 2026-12-31

### Fixed

- `SERVING.md` now says how to create the sample reference file that the smoke test, some scripts and some tests read
  and this release does not ship.
- `docs/ACCURACY.md`: the reproduce section now says to fetch the MSD spleen data first.
- `docs/VALIDATION.md` said host tests that need unshipped files are skipped. One, `test_predict_equals_python_api`,
  fails with `IndexError` when `MEDSAM_WEIGHTS_DIR` is set and the reference files do not exist.
- `SERVING.md`, `patches/README.md` and `docs/PERFORMANCE.md` pointed to development logs that are not in this
  repository; they now say so or name release v0.1.0.
- README: the serve command opens the card unless `MEDSAM_BACKEND=cpu_fp32` is set.
- `NOTICE` and the model card said or implied that the `.reference.json` files are in the release. They are not.
- The model card's quickstart downloaded its sample slice from a Hugging Face repository that is not public. It now uses
  the file of this tag on GitHub.

### Changed

- `__version__` is 0.3.2, equal to the release tag. It is the only file under `code/` that changes.

## [0.3.1] - 2026-12-31

### Changed

- NOTICE names the sources the vendored Segment Anything code cites (detectron2, ConvNeXt, MaskFormer) and
  carries ConvNeXt's MIT notice. No model or runtime code, number, gate or verdict changed.

### Added

- docs: NOTICE now carries tt-metal's NOTICE lines and the adapted files' copyright lines (Apache-2.0 section 4(d)).
- 2026-12-27: `docs/ENGINEERING.md`, what changed up to 0.3.0 and why. No code change.
  - Accuracy: the first verdict of check v2 is **FAIL** 19/22 (2026-12-15). Fixes: a higher-precision `fast` encoder; fp32 decoder
    activations and an fp32 IoU head on the host in both profiles. An encoder-only fix failed its fresh check first
    (2026-12-24). Fresh check of the released settings (2026-12-25, 8 slices): 40/40 rows per profile. Re-measured on the fixed
    code with the original frozen check (2026-12-26): PASS 22/22, not a held-out test.
  - Speed: 0.3.0 is slower than 0.2.1. Served `POST /predict`, one box, p50: 173.5 to 181.5 ms (`fast`), 180.7 to 183.2 ms
    (`accurate`).

## [0.3.0] - 2026-12-26

Outputs of both profiles change: logits, masks and `iou_pred` are no longer the 0.2.1 ones.

### Changed

- `fast`: the image encoder stores bf16 weights and runs HiFi3 with fp32 dest accumulation and exact exp/GELU (before: bfloat8_b weights, HiFi2, bf16 accumulation, approximate exp/GELU). With the old setting three `fast` mask-Dice rows failed accuracy check v2 (2026-12-15: 19 of 22 rows pass, port verdict FAIL; that result stays on record).
- Mask decoder, both profiles: activations in fp32 (before: bf16). Weights stay bf16.
- IoU head, both profiles: runs on the host in fp32 with the upstream module (before: on the device).
- `GET /info` reports each stage's activation dtype.
- Speed (2026-12-26, medians of 3 alternated pairs, `speed_ab.jsonl` under `packaging/evidence/p150/wavefive-r7-9700x/speed-v0.3.0-quiet-2026-12-26/`): 0.3.0 is slower than 0.2.1 because it computes at higher precision: the `fast` encoder takes 117.4 ms instead of 112.4 (the `accurate` encoder is unchanged at 119.6 ms), the fp32 mask decoder takes 6.7 ms per box instead of 4.8 in both profiles, and a served request takes 181.5 ms instead of 173.5 on `fast` (8.0 ms more) and 183.2 ms instead of 180.7 on `accurate`.
- Docs wording: the machine the numbers were measured on is called "the test PC".
- Model card: no links to packages that are not on Hugging Face.

### Added

- The 2026-12-15 result, **FAIL** 19/22, stays first on record. The frozen check above, re-run once on the fixed code (2026-12-26, p150a): **PASS** 22/22 (`fast` 11/11, `accurate` 11/11, largest d / bound 0.570, no row PASS -> FAIL). This is a re-measurement, not a held-out test: the rows that failed were the target of the root-cause work, so the held-out evidence is the fresh check (40/40 per profile). It ran on development commit `bd9aaf4`: the Python modules under `code/tt_medsam/` (tests aside) differ from this release's only in the version string, and the scripts that differ read the sample box from the shipped mask instead (same box and inputs, bit for bit). One deviation from the record's environment: the device process ran without the canonical CPU variables; scoring the saved device outputs again with them gave identical rows. Evidence: `packaging/evidence/p150/wavefive-r7-9700x/g1-frozen-v2-rerun-2026-12-26/`.
- A second accuracy check on 8 fresh slices, pre-registered before any output existed for them (`packaging/evidence/p150/wavefive-r7-9700x/prereg-fresh2-2026-12-25/PREREG_FRESH2_2026-12-25.md`, `code/scripts/v2_fresh2.py`): 2026-12-25, `fast` 40/40 and `accurate` 40/40, no row PASS -> FAIL. It does not re-score the v2 sample. An earlier fix that changed only the `fast` encoder was checked on 8 other slices on 2026-12-24 and failed (two `iou_pred` rows of one slice); it was not released.

### Fixed

- `code/scripts/cleanroom_v2.py refs` no longer crashes on a clone of this repository: the sample's box now comes from the shipped mask `spleen_10_z026.gt.png`, not from a `reference.json` that is not in the release. Inputs and boxes are the ones of the recorded check.
- `code/scripts/speed_table.py` and `code/scripts/bench.py` had the same crash and take the box the same way (`code/scripts/sample_box.py`). The box is the same bit for bit.
- The `eval` extra lists `safetensors`, which `cleanroom_v2.py` imports.
- `tt-model.yaml` pins `torch==2.11.0`; without it the container image installed the newest CPU torch.

## [0.2.1] - 2026-12-17

### Removed

- Not listed in the 0.2.0 entry: 0.2.0 stopped shipping the development evidence of 0.1.0 under `packaging/evidence/`
  (device test logs, per-stage and end-to-end PCC records, gate checks, served smoke tests, earlier runs). The release
  ships the speed files its docs read and the accuracy check v2 evidence.

### Fixed

- NOTICE names the vendored tt-med-common (`code/tt_medsam/_vendor/tt_med_common`).
- README and model card: they said `docs/PERFORMANCE.md` gives every speed row with its N, p90 and evidence file,
  which not every page does; they now say it gives every speed row and how it was measured.

## [0.2.0] - 2026-12-17

### Added

- `packaging/ci/suite.yaml`: the device suite, the device-test failures the card lists, and the card speed rows, for
  `tt-med ci-device` and `tt-med bench`. `packaging/ci/bench_baseline.json`: those speed rows from the test PC
  evidence, the baseline for the 15% regression check.
- Accuracy check v2 results from the test PC's p150a: every row with its numbers in
  [docs/ACCURACY.md](docs/ACCURACY.md), the evidence in `packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/` and
  the reference manifest `eval/v2/reference_manifest.v2.json`.

### Changed

- The README's Validation section is now an Accuracy section, and `docs/VALIDATION.md` points to `docs/ACCURACY.md`.
- `code/scripts/container_smoke.sh` rewritten, with a host test.

## [0.1.0] - 2026-12-15

### Added

- First public release of MedSAM on Tenstorrent p150a.
- The TTNN port for one Tenstorrent p150a (`tt` backend) and the fp32 CPU reference (`cpu_fp32` backend), in
  the `fast` and `accurate` precision profiles.
- The Python API ([PYTHON.md](PYTHON.md)) and the FastAPI server ([SERVING.md](SERVING.md)).
- Speed on the p150a, read from the committed evidence ([docs/PERFORMANCE.md](docs/PERFORMANCE.md)), and the
  validation status ([docs/VALIDATION.md](docs/VALIDATION.md)): accuracy validation in progress, results in v0.2.
- `LICENSE` (Apache-2.0), `NOTICE`, `CONTRIBUTING.md`, `SECURITY.md` and a CI workflow that runs ruff and the
  host tests.
