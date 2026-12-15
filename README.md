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
- Runs the SAM ViT-B image encoder once per image and the two-way transformer mask decoder once per box. The box prompt encoder runs on the host in fp32.
- Runs the TTNN port on the p150a (`tt`) or the fp32 PyTorch reference on any CPU (`cpu_fp32`), in two precision profiles: `fast` (bfloat8_b encoder weights, HiFi2) and `accurate` (bf16, HiFi4).
- Serves `POST /predict`, `GET /health` and `GET /info` with FastAPI.

## Results on Tenstorrent p150a

| measurement | fast | accurate | unit |
| --- | --- | --- | --- |
| Image encoder, device trace replay (p50, N=50) | 112.4 | not measured | ms |
| Mask decoder per box, device trace replay (p50, N=50) | 4.9 | not measured | ms |
| Python `model(image, [box])` call, one box (p50, N=20) | 169.6 | not measured | ms |
| Served `POST /predict`, one box, client wall (p50, N=40) | 170.9 | not measured | ms |

Source: [`p150_fast.jsonl`](packaging/evidence/p150/wavefive-r7-9700x/p150_fast.jsonl) in [`packaging/evidence/p150/wavefive-r7-9700x/`](https://github.com/1c99/medsam-p150/tree/main/packaging/evidence/p150/wavefive-r7-9700x/).

Measured on one p150a in the WAVEFIVE test PC (AMD Ryzen 7 9700X, 64 GB DDR5, PCIe Gen5 x16, Ubuntu 24.04.5, tt-metal v0.81.0-rc1 `18b718f8`), batch 1 unless stated. Status: **Runs on p150a**.

Every speed row with its N, p90 and evidence file: [docs/PERFORMANCE.md](docs/PERFORMANCE.md).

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

**Serve.**

```bash
MEDSAM_PROFILE=fast python -m uvicorn --host 127.0.0.1 --port 20000 --lifespan on tt_medsam.server.app:app
```

More: [PYTHON.md](PYTHON.md) (Python API), [SERVING.md](SERVING.md) (HTTP server).

## Validation

**Accuracy validation in progress: the p150a outputs are being compared against fp32 reference outputs, using pass criteria fixed before measurement. Results will be published in v0.2.**

## Limitations

- Research use only. The weights are the MedSAM authors' checkpoint, which they permit for research use only.
- Box prompts only: no point or mask prompts, one mask per box. 2D images only; send a 3D volume slice by slice, already windowed to 8 bits.
- Batch 1, one image per request, one chip. Each request runs the image encoder again, even for the same image.
- Only CT was evaluated. Other modalities run the same code path untested.
- Speed for `accurate` was not measured.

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
