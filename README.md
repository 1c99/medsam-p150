**Research use only. Not a medical device. Not for diagnosis or treatment.**

**Weights: the MedSAM authors permit research use only. Use their official checkpoint (see Model licence and weights); the Apache-2.0 tag on the Aniketg6/Fine-Tuned-MedSAM fallback copy is that copy's own claim.**

# MedSAM on Tenstorrent p150a

MedSAM box-prompted medical image segmentation running on one Tenstorrent Blackhole p150a, with an fp32 CPU reference backend and an HTTP server.

[![Licence: Apache-2.0](https://img.shields.io/badge/licence-Apache--2.0-blue)](LICENSE)
[![CI](https://github.com/1c99/medsam-p150/actions/workflows/ci.yml/badge.svg)](https://github.com/1c99/medsam-p150/actions/workflows/ci.yml)
[![tt-metal 18b718f8](https://img.shields.io/badge/tt--metal-18b718f8-6f42c1)](https://github.com/tenstorrent/tt-metal/tree/18b718f8cc9c9f15ecec754e28489d1dc915dd81)
[![Status: Runs on p150a](https://img.shields.io/badge/status-Runs%20on%20p150a-green)](#results-on-tenstorrent-p150a)

## What it does

- Segments one 2D medical image (8-bit grayscale or RGB, CT already windowed) from one or more bounding boxes. Returns one binary mask per box at the input size, and a predicted IoU.
- Runs the SAM ViT-B image encoder once per image and the two-way transformer mask decoder once per box. The box prompt encoder and the IoU head (3 linears on one token) run on the host in fp32.
- Runs the TTNN port on the p150a (`tt`) or the fp32 PyTorch reference on any CPU (`cpu_fp32`), in two precision profiles: `fast` (encoder at HiFi3) and `accurate` (encoder at HiFi4). Both store bf16 weights, accumulate in fp32 and run the mask decoder with fp32 activations.
- Serves `POST /predict`, `GET /health` and `GET /info` with FastAPI.

## Results on Tenstorrent p150a

| measurement | fast | accurate | unit |
| --- | --- | --- | --- |
| Image encoder, device trace replay | 117.4 | 119.6 | ms |
| Mask decoder per box, device trace replay | 6.7 | 6.7 | ms |
| Python `model(image, [box])` call, one box | 179.6 | 181.6 | ms |
| Served `POST /predict`, one box, client wall | 181.5 | 183.2 | ms |

0.3.0 is slower than 0.2.1 because it computes at higher precision: the `fast` encoder takes 117.4 ms instead of 112.4 (the `accurate` encoder is unchanged at 119.6 ms), the fp32 mask decoder takes 6.7 ms per box instead of 4.8 in both profiles, and a served request takes 181.5 ms instead of 173.5 on `fast` (8.0 ms more) and 183.2 ms instead of 180.7 on `accurate`.

Measured 2026-12-26 on the test PC's p150a with `code/scripts/speed_table.py` (20 iterations a run). 0.2.1 and 0.3.0 ran alternately, 3 pairs; each cell is the median of the 3 run p50 values. One background job using about one core was running and nothing else heavy. The 12 blocks (one version and profile each) started at a 1-minute load average under 2.5 on 16 threads, and 11 of the 12 blocks used stayed at or under 2.80. Three blocks were repeated once (two rose above 3, one saw another job start); one repeat (0.3.0 `accurate`, pair 1) rose to 3.66 itself and is used as measured. Source: [`speed_ab.jsonl`](packaging/evidence/p150/wavefive-r7-9700x/speed-v0.3.0-quiet-2026-12-26/speed_ab.jsonl), load per block in [`blocks.tsv`](packaging/evidence/p150/wavefive-r7-9700x/speed-v0.3.0-quiet-2026-12-26/blocks.tsv).

Measured on one p150a in the test PC (AMD Ryzen 7 9700X, 64 GB DDR5, PCIe Gen5 x16, Ubuntu 24.04.5, tt-metal v0.81.0-rc1 `18b718f8`), batch 1 unless stated. Status: **Runs on p150a** (it runs; accuracy is in [Accuracy](#accuracy)).

Every speed row and how it was measured: [docs/PERFORMANCE.md](docs/PERFORMANCE.md).

## Quickstart

**Install.**

```bash
git clone https://github.com/1c99/medsam-p150
cd medsam-p150
pip install -e ".[server]"
pip install gdown && mkdir -p weights   # the authors' checkpoint (Model licence and weights)
gdown 1UAmWL88roYR7wKlnApw5Bcuzf2iQgk6_ -O weights/medsam_vit_b.pth
export MEDSAM_WEIGHTS_DIR=$PWD/weights
```

**Run.**

```python
from tt_medsam import MedSAM

with MedSAM.from_pretrained(backend="cpu_fp32") as model:   # backend="tt" on a p150a
    out = model("code/tt_medsam/samples/spleen_10_z026.png", [[77, 186, 140.5, 292.5]])
print(out.to_dict()["masks"][0]["area_px"])
```

**Serve.** On a p150a; on a CPU host, put `MEDSAM_BACKEND=cpu_fp32` in front.

```bash
MEDSAM_PROFILE=fast python -m uvicorn --host 127.0.0.1 --port 20000 --lifespan on tt_medsam.server.app:app
```

More: [PYTHON.md](PYTHON.md) (Python API), [SERVING.md](SERVING.md) (HTTP server).

## Accuracy

This check asks one question: does the p150a give the same answer as the same model on a CPU? It does not measure how often the model is right on real cases (clinical or task accuracy).

Accuracy check v2 compares each p150a output with the fp32 output of the same model on a CPU.
The p150a computes in lower precision than an fp32 CPU, so its answer differs a little from the fp32 answer. To judge how much difference is normal, the same model also ran in bf16 on the CPU. How far that bf16 CPU answer lands from the fp32 answer (`e_ref`) is the **bf16 envelope**: how much the answer naturally moves at bf16 precision. A row passes when the p150a's distance from the fp32 answer (`d_device`) is at most 1.5 x `e_ref` plus a small floor; together that is the `bound`. The rule, the factor and the floors were fixed before anything was measured ([pre-registration](https://github.com/1c99/tt-med/blob/main/docs/GATES_V2_PREREG.md)). An [addendum](https://github.com/1c99/tt-med/blob/main/docs/GATES_V2_1_ADDENDUM.md) of 2026-12-16 added two rules. It changed no constant and re-scored no result, and it discloses two ports measured before it.

| profile | rows | PASS | FAIL | NO-DATA | NOT-GATED | INCONCLUSIVE |
| --- | --- | --- | --- | --- | --- | --- |
| `accurate` | 11 | 11 | 0 | 0 | 0 | 0 |
| `fast` | 11 | 8 | 3 | 0 | 0 | 0 |

Port verdict: **FAIL** (one failed row makes the port FAIL). Scored on 2026-12-15 on the test PC's p150a, code at `253d9fc`.

Rows that did not pass:

- `fast`, sample, mask_dice_vs_fp32: device vs fp32 0.996493, d_device 0.003507 > bound 0.00188 (e_ref 0.0005867): **FAIL**, outside the bf16 envelope (by design: bfloat8_b (bfp8) encoder weights and HiFi2 math); `accurate` passes this row.
- `fast`, gate, mask_dice_vs_fp32_min: device vs fp32 0.996139, d_device 0.003861 > bound 0.00188 (e_ref 0.0005867): **FAIL**, outside the bf16 envelope (by design: bfloat8_b (bfp8) encoder weights and HiFi2 math); `accurate` passes this row.
- `fast`, heldout, mask_dice_vs_fp32_min: device vs fp32 0.991658, d_device 0.008342 > bound 0.002786 (e_ref 0.001191): **FAIL**, outside the bf16 envelope (by design: bfloat8_b (bfp8) encoder weights and HiFi2 math); `accurate` passes this row.

In the scored code, `fast` used bfloat8_b (bfp8) encoder weights and HiFi2 math, which are less precise than bf16 by design, so its rows could fall outside the bf16 envelope. Its agreement with fp32 is the `device vs fp32` value.

In that code the default `fast` profile missed those 3 rows. Version 0.3.0 changes the settings:

### 0.3.0 settings: fresh check

Fresh pre-registered check, 2026-12-25, on the p150a: **PASS**. 8 slices of 8 patients that no earlier run had used, 40 v2 rows per profile: `fast` 40 PASS, `accurate` 40 PASS, no row PASS -> FAIL. The v0.1.0 settings on the same slices: `fast` 35 PASS, 5 FAIL; `accurate` 40 PASS. It is a small sample, and it does not re-score the check above: the v2 result on record stays **FAIL**. The pre-registration is published verbatim: the file's sha256 is `427909d7c2707045d44c47b2121dda88456718ddbd04393f4eb277a22319efb3`, the `prereg_sha256` in `results.json`.

The 2026-12-15 result, **FAIL** 19/22, stays first on record. The frozen check above, re-run once on the fixed code (2026-12-26, p150a): **PASS** 22/22 (`fast` 11/11, `accurate` 11/11, largest d / bound 0.570, no row PASS -> FAIL). This is a re-measurement, not a held-out test: the rows that failed were the target of the root-cause work, so the held-out evidence is the fresh check (40/40 per profile). It ran on development commit `bd9aaf4`: the Python modules under `code/tt_medsam/` (tests aside) differ from this release's only in the version string, and the scripts that differ read the sample box from the shipped mask instead (same box and inputs, bit for bit). One deviation from the record's environment: the device process ran without the canonical CPU variables; scoring the saved device outputs again with them gave identical rows. Every row: [`RESULT.md`](packaging/evidence/p150/wavefive-r7-9700x/g1-frozen-v2-rerun-2026-12-26/RESULT.md).

Rule and sample: [pre-registration](packaging/evidence/p150/wavefive-r7-9700x/prereg-fresh2-2026-12-25/PREREG_FRESH2_2026-12-25.md). Every row: [`results.json`](packaging/evidence/p150/wavefive-r7-9700x/prereg-fresh2-2026-12-25/results.json).

The speed numbers above come from separate runs, not from this check. Commit hashes on this page (for example `253d9fc`) are from the development history, which is not public, so they cannot be looked up in this repository. `results.json` records the commit of the run, and `build_info.json` records the sha256 of the `code/` folder this release ships.

Every row with its numbers: [docs/ACCURACY.md](docs/ACCURACY.md). Evidence: [`cleanroom-v2/results.json`](packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/results.json), [`eval/v2/reference_manifest.v2.json`](eval/v2/reference_manifest.v2.json) (reference manifest).

## Limitations

- Research use only. The weights are the MedSAM authors' checkpoint, which they permit for research use only.
- Box prompts only: no point or mask prompts, one mask per box. 2D images only; send a 3D volume slice by slice, already windowed to 8 bits.
- Batch 1, one image per request, one chip. Each request runs the image encoder again, even for the same image.
- Only CT slices were compared with fp32 on the p150a. Other modalities run the same code path, untested.
- The 2026-12-15 record scored the v0.2.1 and earlier settings. The 0.3.0 settings have held-out evidence on 8 CT slices only; the other 0.3.0 result is a re-measurement on the record's own samples (Accuracy).

## Citation

Cite the MedSAM paper: J. Ma, Y. He, F. Li, L. Han, C. You and B. Wang,
[Segment anything in medical images](https://arxiv.org/abs/2304.12306), Nature Communications 15, 654 (2024).

## Model licence and weights

- **Weights are not in this repository and are never redistributed.** Use the authors' official MedSAM ViT-B
  checkpoint, `medsam_vit_b.pth`, from the
  [model checkpoint folder](https://drive.google.com/drive/folders/1ETWmi4AiniJeWOt6HAsYgTjYv_fkgzoN) that the
  [bowang-lab/MedSAM README](https://github.com/bowang-lab/MedSAM) links (Google Drive file id
  `1UAmWL88roYR7wKlnApw5Bcuzf2iQgk6_`, 375049145 bytes, sha256
  `34b34b78c1d18cb8c6bf84cf9c00e135d6d6c965699f3c0e31ef1bc9dcb5be74`; downloaded and checked on 2026-12-14). The code
  checks every checkpoint it loads against that sha256 and refuses any other file.
- **Upstream terms.** The readme in the authors' folder says: "Please note that the models can only be used for
  research purpose." Your use of the weights is governed by the authors' terms.
- **Download.** The folder is public, so no account is required:

  ```bash
  pip install gdown && mkdir -p weights
  gdown 1UAmWL88roYR7wKlnApw5Bcuzf2iQgk6_ -O weights/medsam_vit_b.pth
  shasum -a 256 weights/medsam_vit_b.pth   # 34b34b78c1d18cb8c6bf84cf9c00e135d6d6c965699f3c0e31ef1bc9dcb5be74
  export MEDSAM_WEIGHTS_DIR=$PWD/weights
  ```

  With `MEDSAM_WEIGHTS_DIR` unset, the code falls back to a third-party Hugging Face copy,
  [Aniketg6/Fine-Tuned-MedSAM](https://huggingface.co/Aniketg6/Fine-Tuned-MedSAM) at commit
  `674b6d7927359beb26a5aa51f76d580a9c35720a`, whose `medsam_vit_b.pth` has the same sha256. That copy states
  Apache-2.0; the authors' research-use terms above still apply to the weights.
- **Code licence.** The code in this repository is Apache-2.0 ([LICENSE](LICENSE)); third-party attributions are
  in [NOTICE](NOTICE).
- **Data.** The two CT slices, their masks and the renders in `media/` are from the Medical Segmentation Decathlon
  Task09_Spleen and are CC-BY-SA 4.0 (ShareAlike). See [NOTICE](NOTICE), `code/tt_medsam/samples/README.md` and
  `media/ATTRIBUTION.md`.
