# Engineering notes: MedSAM on p150a

The first accuracy check failed: 19 of 22 rows passed.\
Causes found, all precision: mostly bf16 accumulation in the `fast` encoder; for `iou_pred` rows of a later check, bf16 activations in the mask decoder and TF32 reads in the card's IoU head.\
The fixed settings passed a fresh check on 8 new slices (40 of 40 rows per profile) and cost 2.5 to 8.0 ms per served one-box request.

What we changed and why, as of v0.3.0. Times are p50 on one p150a in the test PC. Research use only.

## What runs where

- **Card:** image encoder (once per image), mask decoder (once per box).
- **Host:** resize to 1024 and min-max, box prompt encoder (fp32), IoU head (fp32), masks back to input size.
- Host resize works channel by channel (a grayscale image once). It differs from the upstream 3-channel resize only by float64 rounding.

## Design choices

- Encoder relative-position attention is rewritten as one fused SDPA.
- The mask decoder's attention is matmul + softmax + matmul, because the token side is small (7 rows).

No release so far has a measured speed gain over the one before.

## Accuracy

The check asks whether the card gives the same answer as fp32 on a CPU, within a bound set by a bf16 CPU run. It is not clinical accuracy.

**First verdict, on record: FAIL, 19 of 22 rows (2026-12-15).** [Results](../packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/results.json).

1. **`fast` masks.**
   Symptom: three `fast` mask-Dice rows out of bound.
   Cause: the `fast` encoder used bfloat8_b weights, HiFi2, bf16 accumulation and approximate exp/GELU. The bf16 accumulation was most of the error.
   Fix: bf16 weights, HiFi3, fp32 accumulation, exact exp/GELU.
   Check: the fresh check in step 2 (2026-12-25), which ran this change and step 2 together.
2. **`iou_pred`.**
   Symptom: the `iou_pred` rows that failed in the 2026-12-24 check (see Tried).
   Cause: bf16 activations in the mask decoder; their rounding gave `iou_pred` an error as large as the bf16 CPU run's own: an independent error of the same size, which the bound (1.5 times the bf16 CPU run's error, plus 0.002) cannot hold on every slice. With fp32 activations, the IoU head on the card still read its inputs as TF32 (truncated), which biased `iou_pred` low.
   Fix: fp32 decoder activations in both profiles (weights stay bf16), IoU head on the host in fp32.
   Check (2026-12-25, 8 more fresh slices): `fast` 40 of 40, `accurate` 40 of 40. The v0.1.0 settings on the same slices: `fast` 35, `accurate` 40 of 40. [Pre-registration](../packaging/evidence/p150/wavefive-r7-9700x/prereg-fresh2-2026-12-25/PREREG_FRESH2_2026-12-25.md), [every row](../packaging/evidence/p150/wavefive-r7-9700x/prereg-fresh2-2026-12-25/results.json).

**Re-measured on the fixed code (2026-12-26):** the original frozen check gave PASS 22 of 22. The first verdict stays FAIL 19 of 22. This is not a held-out test, because the failed rows guided the fix. One deviation: the device run did not set the fixed CPU settings the check uses; scoring the saved outputs again with them gave identical rows. [Record](../packaging/evidence/p150/wavefive-r7-9700x/g1-frozen-v2-rerun-2026-12-26/RESULT.md). The re-run used development commit `bd9aaf4`. A code comparison ties it to this release, not an output check: its Python modules under `code/tt_medsam/` (tests aside) differ only in the version string, and the scripts that differ read the sample box from the shipped mask instead, with the same box and inputs ([README](../README.md), Accuracy).

**Cost of the fixes (p50, 0.2.1 → 0.3.0).** 0.3.0 is slower.

| what is timed | `fast` 0.2.1 → 0.3.0 | `accurate` 0.2.1 → 0.3.0 |
|---|---|---|
| image encoder, device trace replay | 112.4 → 117.4 ms | 119.6 → 119.6 ms |
| mask decoder per box, device trace replay | 4.8 → 6.7 ms | 4.8 → 6.7 ms |
| Python `model(image, [box])` call, one box | 171.8 → 179.6 ms | 179.3 → 181.6 ms |
| served `POST /predict`, one box, client wall | 173.5 → 181.5 ms | 180.7 → 183.2 ms |

The decoder trace rows do not time the same work: in 0.2.1 the IoU head ran on the card inside the trace, and in 0.3.0 it runs on the host outside it. The Python-call and served rows time the same work in both versions. Outputs of both profiles are not bit-equal to 0.2.1. Covered by the fresh check above. Source: [speed run, 2026-12-26 (one background job running; load up to 3.66)](../packaging/evidence/p150/wavefive-r7-9700x/speed-v0.3.0-quiet-2026-12-26/speed_ab.jsonl).

## Tried and didn't help

- **An earlier change to the `fast` encoder alone** (fresh check 2026-12-24, 8 slices): FAIL. Every `fast` mask-Dice row passed, but two `iou_pred` rows of one slice went from PASS to FAIL, and `accurate`, unchanged, failed one `iou_pred` row. Not released ([pre-registration](../packaging/evidence/p150/wavefive-r7-9700x/prereg-fresh2-2026-12-25/PREREG_FRESH2_2026-12-25.md), section 1).
- **Moving only the IoU head to the host, decoder still bf16** (diagnosis on 35 already-used slices): no change in the `iou_pred` error ([diagnosis summary](../packaging/evidence/p150/wavefive-r7-9700x/prereg-fresh2-2026-12-25/PREREG_FRESH2_2026-12-25.md), section 1).

## Limits

- The server does not use trace replay. The two trace rows in the table are device time with the input already on the card. The served row is the real path.
- Host resize is a large part of a call: about 41 of 169 ms with the v0.1.0 settings ([breakdown](../packaging/evidence/p150/wavefive-r7-9700x/p150_fast_breakdown.jsonl), second run).
- Each request runs the encoder again, even for the same image. Box prompts only, 2D, batch 1, one chip.
- The 0.3.0 settings have held-out evidence on 8 CT slices only. Other modalities are untested.

## Next

None announced.
