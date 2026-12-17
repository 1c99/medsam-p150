# MedSAM on Tenstorrent p150a: accuracy

Port verdict: **FAIL**. `accurate`: 11 PASS; `fast`: 8 PASS, 3 FAIL.

Measured on one p150a in the WAVEFIVE test PC (AMD Ryzen 7 9700X, 64 GB DDR5, PCIe Gen5 x16, Ubuntu 24.04.5, tt-metal v0.81.0-rc1 `18b718f8`). Scored 2026-12-15, port code at `253d9fc`.

## How the check works

This check asks one question: does the p150a give the same answer as the same model on a CPU? It does not measure how often the model is right on real cases (clinical or task accuracy).

The p150a computes in lower precision than an fp32 CPU, so its answer differs a little from the fp32 answer. To judge how much difference is normal, the same model also ran in bf16 on the CPU. How far that bf16 CPU answer lands from the fp32 answer (`e_ref`) is the **bf16 envelope**: how much the answer naturally moves at bf16 precision. A row passes when the p150a's distance from the fp32 answer (`d_device`) is at most 1.5 x `e_ref` plus a small floor; together that is the `bound`. The rule, the factor and the floors were fixed before anything was measured ([pre-registration](https://github.com/1c99/tt-med/blob/main/docs/GATES_V2_PREREG.md)). An [addendum](https://github.com/1c99/tt-med/blob/main/docs/GATES_V2_1_ADDENDUM.md) of 2026-12-16 added two rules. It changed no constant and re-scored no result, and it discloses two ports measured before it.

Every reference was recomputed from scratch on the WAVEFIVE test PC, which is why the evidence folder is named `cleanroom-v2`. No earlier reference, gate or result is used.

- `device vs fp32`: the metric of the p150a output against the fp32 output (for a similarity or an agreement, 1 is identical; for an error, 0 is identical).
- `d_device`: that value as a distance from a perfect match. `e_ref`: the same distance for the bf16 CPU output.
- `bound`: 1.5 x `e_ref` plus the floor of the metric's type (similarity 1e-05, agreement 0.001, relative_error 0.002, abs_unitless 0.002, abs_mm 0.1, abs_deg 0.1, psnr_db 1e-05).
- `verdict`: PASS when `d_device` is at most the bound. NO-DATA, NOT-GATED and INCONCLUSIVE rows keep their reason (notes below).
- **PASS** / **FAIL**: inside or outside the bound. A FAIL stays a FAIL.
- **NO-DATA**: the bf16 CPU reference cannot be computed, so there is no envelope. The p150a output is still compared with fp32, and that value is shown.
- **NOT-GATED**: the metric does not compare with fp32 (for example a batch run against a single run). It is reported, not judged.
- **INCONCLUSIVE**: a reference is missing or does not match its manifest.
- The port verdict is FAIL if any row fails, else INCONCLUSIVE if any row is inconclusive, else PASS if any row passes, else NO-DATA.
- Splits: `sample` is the input that ships with the port. `gate` and `heldout` are two fixed sets of cases chosen before the run. The names come from the earlier v1 check, where `gate` cases set the thresholds and `heldout` cases tested them; here both are judged by the same rule. `heldout` means kept out of that choice, not necessarily out of the model's training data.
- Metrics by type: agreement: `mask_dice_vs_fp32`, `mask_dice_vs_fp32_min`; similarity: `logits_pcc_vs_fp32`, `logits_pcc_vs_fp32_min`; abs_unitless: `iou_pred_abs_err_vs_fp32`, `mean_abs_delta_dsc`, `iou_pred_abs_err_vs_fp32_max`. Each name says what is compared with fp32 (`cosine`, `pcc`: similarity, 1 is identical; `dice`, `agreement`: overlap, 1 is identical; `err`, `delta`, `nrmse`, `mm`, `deg`: an error, 0 is identical).
- Commit hashes on this page (for example `253d9fc`) are from the development history, which is not public, so they cannot be looked up in this repository. `results.json` records the commit of the run, and `build_info.json` records the sha256 of the `code/` folder this release ships.

`fast` uses bfloat8_b (bfp8) encoder weights and HiFi2 math, which are less precise than bf16 by design. A `fast` row outside the bf16 envelope keeps its FAIL; the note says whether `accurate` passes the same row.

The Python class defaults to `fast`, which misses 3 rows of the bf16 envelope. For answers inside the envelope, pass `profile="accurate"`. The speed table measures `fast` only; `accurate` speed was not measured.

## `accurate` profile

11 PASS.

| split | metric | device vs fp32 | d_device | e_ref | bound | verdict | note |
| --- | --- | --- | --- | --- | --- | --- | --- |
| sample | mask_dice_vs_fp32 | 0.999804 | 0.0001955 | 0.0005867 | 0.00188 | PASS |  |
| sample | logits_pcc_vs_fp32 | 0.999852 | 0.0001483 | 0.0002975 | 0.0004563 | PASS |  |
| sample | iou_pred_abs_err_vs_fp32 | 0.000957519 | 0.0009575 | 0.0009956 | 0.003493 | PASS |  |
| gate | mask_dice_vs_fp32_min | 0.999742 | 0.0002583 | 0.0005867 | 0.00188 | PASS |  |
| gate | logits_pcc_vs_fp32_min | 0.999852 | 0.0001483 | 0.0002975 | 0.0004563 | PASS |  |
| gate | mean_abs_delta_dsc | 0.000103252 | 0.0001033 | 0.0002314 | 0.002347 | PASS |  |
| gate | iou_pred_abs_err_vs_fp32_max | 0.00251037 | 0.00251 | 0.00251 | 0.005766 | PASS |  |
| heldout | mask_dice_vs_fp32_min | 0.998413 | 0.001587 | 0.001191 | 0.002786 | PASS |  |
| heldout | logits_pcc_vs_fp32_min | 0.999672 | 0.0003284 | 0.0006194 | 0.0009391 | PASS |  |
| heldout | mean_abs_delta_dsc | 0.000559692 | 0.0005597 | 0.0007225 | 0.003084 | PASS |  |
| heldout | iou_pred_abs_err_vs_fp32_max | 0.00188541 | 0.001885 | 0.00149 | 0.004235 | PASS |  |

## `fast` profile

8 PASS, 3 FAIL.

| split | metric | device vs fp32 | d_device | e_ref | bound | verdict | note |
| --- | --- | --- | --- | --- | --- | --- | --- |
| sample | mask_dice_vs_fp32 | 0.996493 | 0.003507 | 0.0005867 | 0.00188 | FAIL | outside the bf16 envelope (by design: bfloat8_b (bfp8) encoder weights and HiFi2 math); `accurate` passes this row |
| sample | logits_pcc_vs_fp32 | 0.999699 | 0.000301 | 0.0002975 | 0.0004563 | PASS |  |
| sample | iou_pred_abs_err_vs_fp32 | 0.000995606 | 0.0009956 | 0.0009956 | 0.003493 | PASS |  |
| gate | mask_dice_vs_fp32_min | 0.996139 | 0.003861 | 0.0005867 | 0.00188 | FAIL | outside the bf16 envelope (by design: bfloat8_b (bfp8) encoder weights and HiFi2 math); `accurate` passes this row |
| gate | logits_pcc_vs_fp32_min | 0.999699 | 0.000301 | 0.0002975 | 0.0004563 | PASS |  |
| gate | mean_abs_delta_dsc | 0.00122143 | 0.001221 | 0.0002314 | 0.002347 | PASS |  |
| gate | iou_pred_abs_err_vs_fp32_max | 0.00139588 | 0.001396 | 0.00251 | 0.005766 | PASS |  |
| heldout | mask_dice_vs_fp32_min | 0.991658 | 0.008342 | 0.001191 | 0.002786 | FAIL | outside the bf16 envelope (by design: bfloat8_b (bfp8) encoder weights and HiFi2 math); `accurate` passes this row |
| heldout | logits_pcc_vs_fp32_min | 0.999555 | 0.0004448 | 0.0006194 | 0.0009391 | PASS |  |
| heldout | mean_abs_delta_dsc | 0.00228227 | 0.002282 | 0.0007225 | 0.003084 | PASS |  |
| heldout | iou_pred_abs_err_vs_fp32_max | 0.00344282 | 0.003443 | 0.00149 | 0.004235 | PASS |  |

## Evidence

- [`cleanroom-v2/results.json`](../packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/results.json)
- [`eval/v2/reference_manifest.v2.json`](../eval/v2/reference_manifest.v2.json) (reference manifest)
- [`cleanroom-v2/device.log`](../packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/device.log)
- [`cleanroom-v2/refs.log`](../packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/refs.log)

The reference tensors themselves are not shipped; the manifest records the sha256 of each one.

## Reproduce

The run needs this port installed in the tt-metal Python environment and a p150a. The CPU settings below are the pre-registered ones; `results.json` records them under `host.env`. The references ran with torch `2.11.0+cpu`.

```bash
export ATEN_CPU_CAPABILITY=avx2 MKL_CBWR=AVX2,STRICT ONEDNN_MAX_CPU_ISA=AVX2 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
python code/scripts/cleanroom_v2.py refs     # fp32 and bf16 CPU references and their manifest
python code/scripts/cleanroom_v2.py device   # every profile on the p150a, then the scores
python code/scripts/cleanroom_v2.py score    # the verdicts again, from the saved outputs
```

The inputs of each split are listed, with their sha256, under `inputs` in the reference manifest. The reference tensors are not shipped: compare the ones you recompute with the sha256 values in the manifest.
