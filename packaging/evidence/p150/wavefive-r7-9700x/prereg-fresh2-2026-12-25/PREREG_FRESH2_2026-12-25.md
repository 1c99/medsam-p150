# Pre-registration: the changed profiles (fast encoder, fp32 decoder activations, host IoU head) on a second fresh held-out sample

Status: written 2026-12-25 (KST) and committed before any reference or device output exists for the slices below.
It holds no measured value on them. Revised once, still before any reference or device output for these slices
existed, after a read-only review: the script's guards (section 4, item 4) only, in two commits; sample, rows, rule,
verdict and risk are unchanged from `be10dad`. Nothing here edits the accuracy check v2 (tt-med `docs/GATES_V2_PREREG.md`), its
constants, a frozen v1 gate, an earlier pre-registration or a recorded result.

## 1. Background and hypothesis

The v2 result on record is **FAIL, 19 PASS / 3 FAIL** (scored 2026-12-15,
`packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/results.json`, commit `35102a7`): the three `fast` mask-Dice
rows. A first fix (branch `fix/medsam-p150-precision`, fast encoder C2) was scored once on a fresh held-out sample on
2026-12-24 (commit `910b85a`): **H FAIL**. It fixed all 12 fast mask-Dice rows but turned two iou_pred rows of
`spleen_6_z102` from PASS to FAIL (1.44 of the bound); `accurate` failed one iou_pred row on the same sample. Both
records stay as they are, whatever this run shows.

A diagnosis on used slices only (2026-12-25, `ports/.audit/autonomous-2026-12-25/arena2/medsam/`, not in this
repository; card and CPU, 35 slices that earlier runs used) traced the iou_pred error to the mask decoder's bfloat16
activations. Fed the fp32 image embedding, the device decoder alone gave iou_pred an error of RMS 0.0030 against
fp32, the same size as the bf16 CPU reference's own error on those slices (e_ref RMS 0.0030); the encoder settings
added RMS 0.0004 to 0.0006. Neither the device IoU head nor the bf16 rounding of its output explained it (an fp32 host
head on the device token: no change). The v2 iou_pred bound is 1.5 e_ref + 0.002, so two independent draws of one
noise were compared, and the device draw exceeded the bound on 4 to 8 of the 35 slices with every encoder setting
tried, `accurate` included. With fp32 decoder activations the device error fell to RMS 0.0016, with a bias of
-0.0012, half of it in the IoU head, where the matrix engine reads fp32 operands as TF32 (truncated); an fp32 host
head on the same device token removed that half (RMS 0.0012). Those slices chose this change, so they cannot test it.

**H.** With the profiles of this branch, `fast` and `accurate` both pass the frozen v2 rule on every row of a fresh
held-out sample, and no row that the v0.1.0 profile of the same name passes on that sample is a FAIL.

## 2. The change under test

Code commit `6767dea` (branch `fix2/medsam-p150-fp32dec`); this commit adds only the scoring script, its test and the
sample file.

| part | v0.1.0 (`12678ed`) | this branch |
|---|---|---|
| `fast` image encoder | bfloat8_b weights, HiFi2, bf16 dest accumulation, approximate exp/GELU | bf16 weights, HiFi3, fp32 dest accumulation, exact exp/GELU |
| `accurate` image encoder | bf16 weights, HiFi4, fp32 dest accumulation, exact exp/GELU | unchanged |
| mask decoder, both profiles | bf16 activations, bf16 weights, HiFi4, fp32 dest accumulation, exact | fp32 activations; the rest unchanged |
| IoU head, both profiles | on the device, inside the decoder | on the host in fp32, the upstream module, on the device IoU token |
| box prompt encoder | host, fp32 | unchanged |

## 3. The fresh sample

- **Pool:** the held-out pool of `code/scripts/make_splits.py`, recomputed from the label files (sha256 checked against
  `eval/splits.json`): 596 slices of 21 patients, committed in the sample file.
- **Used before:** both 100-slice samples of `eval/splits.json` (every slice an earlier run of this port used: the
  shipped sample, the v2 sample, gate and heldout slices, the development slices of the 2026-12-24 diagnosis and arena,
  the ttsim and targeted device runs, the v1 full-split evaluations, the six slices of `PREREG_fast_fp32dest.md`), and
  the 8 slices of the first fresh sample (`fix/medsam-p150-precision` `970c950`), which the 2026-12-25 diagnosis used
  again. A text search of the port's branches, the 2026-12-24/25 audit notes and the WAVEFIVE job folders found no
  other slice.
- **Eligible:** a pool slice whose z is more than 2 away from every used slice of the same patient.
- **Rule:** sort the eligible slices by the sha256 of their id string, lowest first, and take the first 8, skipping a
  slice whose patient is already taken.
- **Splits and boxes:** as in the first fresh sample: `fresh<k>` (k = 0 to 3) is ranks 2k and 2k+1; every slice is
  also a one-slice split; one box per slice, the label's box, as `cleanroom_v2_port.load_split` makes it
  (`v2_fresh2.item`, checked against `load_split` by the host test).

Selected once on 2026-12-25 at 14:36 KST (`v2_fresh2.py select --write`), before any output of this branch's code
existed for any slice: 207 eligible slices of 20 patients; 208 used slices excluded. Every slice of the 2026-12-25
arena diagnosis (35 slices and the harness slice `spleen_10_z026`) is in the used set (checked).

| rank | slice | patient | z | label pixels | two-slice split |
|---|---|---|---|---|---|
| 0 | `spleen_26_z001` | spleen_26 | 1 | 6191 | `fresh0` |
| 1 | `spleen_22_z076` | spleen_22 | 76 | 3071 | `fresh0` |
| 2 | `spleen_19_z033` | spleen_19 | 33 | 3807 | `fresh1` |
| 3 | `spleen_60_z076` | spleen_60 | 76 | 5671 | `fresh1` |
| 4 | `spleen_63_z039` | spleen_63 | 39 | 6706 | `fresh2` |
| 5 | `spleen_12_z093` | spleen_12 | 93 | 9973 | `fresh2` |
| 6 | `spleen_16_z047` | spleen_16 | 47 | 3452 | `fresh3` |
| 7 | `spleen_25_z053` | spleen_25 | 53 | 5188 | `fresh3` |

## 4. Measurement

1. **References** (WAVEFIVE CPU, the canonical environment of GATES_V2_PREREG section 5): `v2_fresh2.py refs` on a
   clean clone of this branch; fp32 and bf16 by `cleanroom_v2_port.reference`, unchanged. The run is under 12 GB; it
   runs in a `systemd-run` scope capped at 12 GB; if it is killed for memory it reruns under `~/.ram.lock` (an
   infrastructure fault). The manifest `eval/v2/fresh2-2026-12-25/reference_manifest.v2.json` is committed before the
   first device run.
2. **Device** (WAVEFIVE p150a, tt-metal `18b718f8`, worker dispatch, one process per tag, every one under
   `flock -n ~/.p150.lock timeout ... nice`, started outside any tt-metal checkout): `v2_fresh2.py device` through
   `cleanroom_v2_port.device` (`MedSAM.__call__`: prepare, encoder, decoder per box, masks at input size), unchanged.
   Tags `fast_0.1.0` and `accurate_0.1.0` come from a clean clone at `12678ed`; tags `fast` and `accurate` from a
   clean clone of this branch at a commit whose `code/` tree equals this commit's.
3. **Score:** `v2_fresh2.py score` writes
   `packaging/evidence/p150/wavefive-r7-9700x/prereg-fresh2-2026-12-25/results.json`.
4. **Guards in the script:** the head tree must be clean and its `code/` must equal `6767dea`'s but for
   `v2_fresh2.py` and its test (`CODE_COMMIT`), with no untracked file under `code/`; the base tree must be `12678ed`,
   clean; the manifest must be committed before a device run, and each device run records its sha256, which scoring
   checks; scoring needs the head runs' `code/` tree; no `eval/gates_v2.metrics.json` override may exist; the
   references, each device tag and `results.json` are never overwritten (the first complete run is kept).

## 5. Rows and rule

- **Rule:** `gates_v2.evaluate` as frozen: `K = 1.5`, the floors and the type table. The port has no
  `eval/gates_v2.metrics.json`, so no override. Metrics: `cleanroom_v2_port.metrics`, unchanged, each against
  `ref_fp32` on the same slices, with `e_ref` from `ref_bf16` on the same slices.
- **Rows per tag** (`fast_0.1.0`, `accurate_0.1.0`, `fast`, `accurate`), 40 each, as in the first fresh sample:
  - each of the 4 two-slice splits with the frozen held-out metric list: `mask_dice_vs_fp32_min` (agreement, floor
    1e-3), `logits_pcc_vs_fp32_min` (similarity, 1e-5), `mean_abs_delta_dsc` (abs_unitless, 2e-3),
    `iou_pred_abs_err_vs_fp32_max` (abs_unitless, 2e-3): 16 rows;
  - each of the 8 slices as a one-slice split with the frozen sample metric list: `mask_dice_vs_fp32`,
    `logits_pcc_vs_fp32`, `iou_pred_abs_err_vs_fp32`: 24 rows.

## 6. Verdict of H (fixed here)
- **P1:** every one of the 40 rows of `fast` is PASS.
- **P2:** every one of the 40 rows of `accurate` is PASS.
- **P3, no regression:** no row key that is PASS for `fast_0.1.0` is FAIL for `fast`, and none that is PASS for
  `accurate_0.1.0` is FAIL for `accurate`.
- **Power:** `fast_0.1.0` fails at least one mask-Dice row. If it fails none, this sample cannot show the defect on
  record.

**H is INCONCLUSIVE** if any row of a scored tag is INCONCLUSIVE or NO-DATA; otherwise **FAIL** if P1, P2 or P3 does
not hold; otherwise **INCONCLUSIVE** if the power check fails; otherwise **PASS**.

Recorded with it, not part of H: each tag's v2 verdict over its 40 rows (FAIL if any row fails), every row with
`d_device`, `e_ref`, bound and ratio, and whether the `accurate` outputs changed (they are expected to: the decoder is
shared).

## 7. Risk stated in advance

On the 35 diagnosis slices (per-slice rule against the recorded bf16 references, card, `6767dea`): no row of `fast`
or `accurate` fails. Largest d / bound: mask Dice 0.71 (`fast`) and 0.91 (`accurate`, the same slice as v0.1.0's
0.91), logits PCC 0.12 / 0.10, iou_pred 0.85 / 0.68. The v0.1.0 profiles fail 20 (`fast`) and 4 (`accurate`) of
those per-slice rows. These slices also chose the change, so they overstate its margin. The likely ways to FAIL:
- an iou_pred row of a slice where the bf16 CPU run lands near fp32 (e_ref near 0, bound near 0.002) while the device
  error is above 0.002 (2 of 35 diagnosis slices with `fast`, 3 with `accurate`; the device still has a bias of
  about -0.0006 from the TF32 reads in the transformer);
- a mask-Dice row of a small label, where a few flipped pixels move Dice past 1.5 e_ref + 0.001;
- `mean_abs_delta_dsc`, not modelled on the diagnosis slices.
Power: on the diagnosis slices, 8 slices of 8 patients contain at least one one-slice mask-Dice FAIL of `fast_0.1.0`
in 95 % of 20000 draws.

## 8. Rules of the run

- The v2 FAIL of 2026-12-15 and the H FAIL of 2026-12-24 stay on record. This run is a separate check of new
  settings, not a re-score.
- The first complete run is the result. A rerun is allowed only after an infrastructure fault (card hang, process
  killed for memory), and every run is kept (GATES_V2_PREREG section 6, step 4).
- The result is committed as it comes, PASS or FAIL. No setting is chosen from it, and no further setting is scored on
  these 8 slices.
- No change under `code/` after the run. A code change invalidates it; a new setting then needs a new
  pre-registration with slices not used here.
- Speed is not measured by this run; it is measured separately, old and new alternating on the card.
- Merging and publishing are the owner's decisions.
