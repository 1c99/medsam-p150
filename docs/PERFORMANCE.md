# MedSAM on Tenstorrent p150a: performance

Measured on one p150a in the test PC (AMD Ryzen 7 9700X, 64 GB DDR5, PCIe Gen5 x16, Ubuntu 24.04.5, tt-metal v0.81.0-rc1 `18b718f8`).
Each cell is read from the evidence file named under its table.

## 0.3.0, against 0.2.1

| measurement | fast 0.2.1 | fast 0.3.0 | accurate 0.2.1 | accurate 0.3.0 | unit |
| --- | --- | --- | --- | --- | --- |
| Image encoder, device trace replay | 112.4 | 117.4 | 119.6 | 119.6 | ms |
| Mask decoder per box, device trace replay | 4.8 | 6.7 | 4.8 | 6.7 | ms |
| Python `model(image, [box])` call, one box | 171.8 | 179.6 | 179.3 | 181.6 | ms |
| Served `POST /predict`, one box, client wall | 173.5 | 181.5 | 180.7 | 183.2 | ms |

0.3.0 is slower than 0.2.1 because it computes at higher precision: the `fast` encoder takes 117.4 ms instead of 112.4 (the `accurate` encoder is unchanged at 119.6 ms), the fp32 mask decoder takes 6.7 ms per box instead of 4.8 in both profiles, and a served request takes 181.5 ms instead of 173.5 on `fast` (8.0 ms more) and 183.2 ms instead of 180.7 on `accurate`.

Measured 2026-12-26 on the test PC's p150a with `code/scripts/speed_table.py` (20 iterations a run). 0.2.1 and 0.3.0 ran alternately, 3 pairs; each cell is the median of the 3 run p50 values. One background job using about one core was running and nothing else heavy. The 12 blocks (one version and profile each) started at a 1-minute load average under 2.5 on 16 threads, and 11 of the 12 blocks used stayed at or under 2.80. Three blocks were repeated once (two rose above 3, one saw another job start); one repeat (0.3.0 `accurate`, pair 1) rose to 3.66 itself and is used as measured. Device rows upload their input once outside the timed region, then replay a metal trace; every traced output matched the untraced run bit for bit. Source: [`speed_ab.jsonl`](../packaging/evidence/p150/wavefive-r7-9700x/speed-v0.3.0-quiet-2026-12-26/speed_ab.jsonl), load per block in [`blocks.tsv`](../packaging/evidence/p150/wavefive-r7-9700x/speed-v0.3.0-quiet-2026-12-26/blocks.tsv), the replaced attempts in [`speed_ab_marked_attempts.jsonl`](../packaging/evidence/p150/wavefive-r7-9700x/speed-v0.3.0-quiet-2026-12-26/speed_ab_marked_attempts.jsonl). The new records name the measured commit, which is not in this repository; its `code/` tree (`code_tree`) is the one 0.3.0 shipped; 0.3.1 differs from it only in the version string. The 0.2.1 runs read the sample's reference file, which this release does not ship, for the box and the image path; the 0.3.0 runs take the same box from the shipped mask. An earlier A/B run of the same day, with more load on the host, is kept as a raw record in [`speed-v0.3.0-2026-12-26/`](../packaging/evidence/p150/wavefive-r7-9700x/speed-v0.3.0-2026-12-26/speed_ab.jsonl) and is not used here.

## Earlier run, v0.1.0 settings

Batch 1, warm, `fast` profile. Device rows upload their input once outside the timed region, then replay a
metal trace. Every traced output matched the untraced run bit for bit.

### `fast` profile

| measurement | fast | accurate | unit |
| --- | --- | --- | --- |
| Image encoder, one 1024 x 1024 image, device trace replay (p50, N=50) | 112.4 | not measured | ms |
| Image encoder, device trace replay (max, N=50) | 112.5 | not measured | ms |
| Mask decoder per box, device trace replay (p50, N=50) | 4.9 | not measured | ms |
| Mask decoder per box, device trace replay (max, N=50) | 4.9 | not measured | ms |
| Python `model(image, [box])`, one box, untraced (p50, N=20) | 169.6 | not measured | ms |
| Python `model(image, [box])`, one box, untraced (max, N=20) | 177.6 | not measured | ms |
| Served `POST /predict`, one box, client wall (p50, N=40) | 170.9 | not measured | ms |
| Served `POST /predict`, one box, client wall (max, N=40) | 175.6 | not measured | ms |

Source: [`p150_fast.jsonl`](../packaging/evidence/p150/wavefive-r7-9700x/p150_fast.jsonl) in [`packaging/evidence/p150/wavefive-r7-9700x/`](https://github.com/1c99/medsam-p150/tree/main/packaging/evidence/p150/wavefive-r7-9700x/).

### Notes

- `code/scripts/speed_table.py` measured every row. The file holds two runs; the rows above are the second. The first ran under unrelated host load (`speed_fast_contended.log`, in release v0.1.0).
- Where the Python call goes, step by step: `code/scripts/host_breakdown.py`, recorded in `p150_fast_breakdown.jsonl`.
- In this run `fast` stored the encoder weights in bfloat8_b and ran its matmuls at HiFi2 with bf16 accumulation and approximate exp and GELU, `accurate` stored bf16 weights and ran HiFi4 with fp32 accumulation and exact exp and GELU, both ran the mask decoder in bf16 at HiFi4 with fp32 accumulation, and the box prompt encoder ran on the host in fp32.
- The current settings are in `code/tt_medsam/tt/profiles.py`.
- Speed for `accurate` was not measured in this run.
