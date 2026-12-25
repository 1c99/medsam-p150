# medsam-p150: frozen clean-room v2 on the fixed code, 2026-12-26 (KST)

**On record (first): the v2 result of 2026-12-15, FAIL 19/22 at `253d9fc`.** It stays as it is.

This re-measurement of the same frozen check on the fixed code: **PASS 22/22** (p150a, one device run, both profiles). It is not a held-out result.

- Code under test: `bd9aaf4e5dd6f879dc43db9088bad833ed88cb11`. The run's HEAD was `a5856b63ca9cea790a2c41205e30f8263ea3a3b6` (adds only PRERUN.md).
- Gate: GATES_V2_PREREG.md sha256 `0c31c02723c235c715cc08d68c0540bd0c048b1862d6a9bab32d6a7d5c390d96`; K = 1.5; manifest sha256 `28794a852ed90028e5320056ec9a75e674e24ba915ac3d521e4dd9e0e6461708`, problems: none.
- Command: see PRERUN.md and run.sh. Exit 0, 2026-12-25T18:15:02Z to 2026-12-25T18:15:15Z. Host label `wavefive-r7-9700x`, tt-metal 18b718f8.
- Samples: every split of the adapter; 22 rows. Inputs and reference files matched the manifest (preflight.log).
- Largest d/bound: 0.570 (fast:heldout.mask_dice_vs_fp32_min). PASS to FAIL against the record: none.
- These samples are not held out from the fix work (see PRERUN.md). The held-out evidence for the fix is the fresh pre-registered run.

## Deviation from the record's environment

The device process ran without the canonical CPU variables (AVX512, default thread count). The 2026-12-15 run had them
set. The gate requires them for the reference files, which were made under them and were not recomputed.
- Scoring: the saved device outputs were re-scored on the CPU with the canonical variables (no card use):
  `ATEN_CPU_CAPABILITY=avx2 MKL_CBWR=AVX2,STRICT ONEDNN_MAX_CPU_ISA=AVX2 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8` +
  `cleanroom_v2.score`. Every row is identical (results.rescore-canonical-env.json, rescore.log).
- Host side of the device path: model inputs and prompt-encoder outputs of every sample hash the same in both
  environments. The host fp32 IoU head was not compared this way; its rows are the iou_pred rows below.
- The device run itself was not repeated.

## Rows

| row | d_device | bound | d/bound | verdict | 2026-12-15 |
|---|---:|---:|---:|---|---|
| fast:sample.mask_dice_vs_fp32 | 0.0009775 | 0.00188 | 0.520 | PASS | FAIL |
| fast:sample.logits_pcc_vs_fp32 | 2.462e-05 | 0.0004563 | 0.054 | PASS | PASS |
| fast:sample.iou_pred_abs_err_vs_fp32 | 0.001665 | 0.003493 | 0.477 | PASS | PASS |
| fast:gate.mask_dice_vs_fp32_min | 0.0009775 | 0.00188 | 0.520 | PASS | FAIL |
| fast:gate.logits_pcc_vs_fp32_min | 2.462e-05 | 0.0004563 | 0.054 | PASS | PASS |
| fast:gate.mean_abs_delta_dsc | 0.0003664 | 0.002347 | 0.156 | PASS | PASS |
| fast:gate.iou_pred_abs_err_vs_fp32_max | 0.002933 | 0.005766 | 0.509 | PASS | PASS |
| fast:heldout.mask_dice_vs_fp32_min | 0.001587 | 0.002786 | 0.570 | PASS | FAIL |
| fast:heldout.logits_pcc_vs_fp32_min | 5.543e-05 | 0.0009391 | 0.059 | PASS | PASS |
| fast:heldout.mean_abs_delta_dsc | 0.0009669 | 0.003084 | 0.314 | PASS | PASS |
| fast:heldout.iou_pred_abs_err_vs_fp32_max | 0.001076 | 0.004235 | 0.254 | PASS | PASS |
| accurate:sample.mask_dice_vs_fp32 | 0.0007822 | 0.00188 | 0.416 | PASS | PASS |
| accurate:sample.logits_pcc_vs_fp32 | 2.624e-05 | 0.0004563 | 0.058 | PASS | PASS |
| accurate:sample.iou_pred_abs_err_vs_fp32 | 0.0008174 | 0.003493 | 0.234 | PASS | PASS |
| accurate:gate.mask_dice_vs_fp32_min | 0.0007822 | 0.00188 | 0.416 | PASS | PASS |
| accurate:gate.logits_pcc_vs_fp32_min | 2.624e-05 | 0.0004563 | 0.058 | PASS | PASS |
| accurate:gate.mean_abs_delta_dsc | 0.0002027 | 0.002347 | 0.086 | PASS | PASS |
| accurate:gate.iou_pred_abs_err_vs_fp32_max | 0.002428 | 0.005766 | 0.421 | PASS | PASS |
| accurate:heldout.mask_dice_vs_fp32_min | 0.001587 | 0.002786 | 0.570 | PASS | PASS |
| accurate:heldout.logits_pcc_vs_fp32_min | 4.719e-05 | 0.0009391 | 0.050 | PASS | PASS |
| accurate:heldout.mean_abs_delta_dsc | 0.0009669 | 0.003084 | 0.314 | PASS | PASS |
| accurate:heldout.iou_pred_abs_err_vs_fp32_max | 0.0006872 | 0.004235 | 0.162 | PASS | PASS |
