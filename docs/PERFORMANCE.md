# MedSAM on Tenstorrent p150a: performance

Measured on one p150a in the WAVEFIVE test PC (AMD Ryzen 7 9700X, 64 GB DDR5, PCIe Gen5 x16, Ubuntu 24.04.5, tt-metal v0.81.0-rc1 `18b718f8`).
Each cell is read from the evidence file named under its table.

Batch 1, warm, `fast` profile. Device rows upload their input once outside the timed region, then replay a
metal trace. Every traced output matched the untraced run bit for bit.

## `fast` profile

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

## Notes

- `code/scripts/speed_table.py` measured every row. The file holds two runs; the rows above are the second. The first ran under unrelated host load (`speed_fast_contended.log`).
- Where the Python call goes, step by step: `code/scripts/host_breakdown.py`, recorded in `p150_fast_breakdown.jsonl`.
- `fast` stores the encoder weights in bfloat8_b and runs its matmuls at HiFi2 with bf16 accumulation and approximate exp and GELU. `accurate` stores bf16 weights and runs HiFi4 with fp32 accumulation and exact exp and GELU. Both run the mask decoder in bf16 at HiFi4 with fp32 accumulation and the box prompt encoder on the host in fp32. The table lives in `code/tt_medsam/tt/profiles.py`.
- Speed for `accurate` was not measured.
