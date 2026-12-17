# Python API: `tt_medsam.MedSAM`

> **Release v0.2.** The v1 frozen gates, the fp32 reference outputs (`*.reference.json`) and the goldens are not in
> this release; accuracy check v2 results are in `docs/ACCURACY.md`. Commands below that compare
> with those files (the smoke test's reference check, the device accuracy tests) need them.


The server's `POST /predict` calls this API, so it returns exactly what `model(...)` returns (plus the server's
`decode`, `model_call` and `total` timings).

## Install

```bash
pip install -e .                    # from the repo root; the tt backend needs an environment that has ttnn (tt-metal v0.81.0-rc1)
pip install -e '.[server,test]'     # plus the HTTP server and the tests
pip install -e '.[server,test,eval]'  # plus eval.py and test_e2e_device.py::test_split (MSD Spleen: cc3d, SimpleITK)
```

The `cpu_fp32` backend needs only torch, numpy, scikit-image, pillow and huggingface_hub, and runs on any host.

## Quickstart

```python
from tt_medsam import MedSAM

with MedSAM.from_pretrained(device_id=0) as model:          # weights -> HF cache, device open, warm-up
    out = model("spleen_10_z026.png", [[77, 186, 140.5, 292.5]])
print(out.to_dict()["masks"][0]["area_px"])                 # the same JSON as POST /predict, minus decode timing
```

`examples/quickstart.py` runs this on the shipped sample and writes `examples/output/quickstart.json`
(`--backend cpu_fp32` runs it without a device).

## `MedSAM.from_pretrained(...)`

```python
MedSAM.from_pretrained(model_id=None, *, revision=None, profile=None, backend=None, device_id=None,
                       weights_dir=None, warmup=None)
```

| argument | default | meaning |
| --- | --- | --- |
| `model_id` | `MedSAM.DEFAULT_REPO` (`Aniketg6/Fine-Tuned-MedSAM`) | HF repo holding `medsam_vit_b.pth` |
| `revision` | `TT_MODEL_WEIGHTS_REVISION`, then `TT_WEIGHTS_REVISION`, then `MedSAM.DEFAULT_REVISION` | commit of that repo |
| `profile` | `MEDSAM_PROFILE`, then `fast` | `fast` or `accurate` (`tt_medsam/tt/profiles.py`) |
| `backend` | `MEDSAM_BACKEND`, then `tt` | `tt` (TTNN, one Blackhole chip) or `cpu_fp32` (the fp32 CPU reference) |
| `device_id` | `TT_DEVICE_ID`, then 0 | the chip to open |
| `weights_dir` | `MEDSAM_WEIGHTS_DIR`, then the HF snapshot | a directory holding `medsam_vit_b.pth`, or the file itself (for example the official Google Drive download) |
| `warmup` | `MEDSAM_WARMUP` (`0` skips), then on | one call on a blank image before returning |

Weights are resolved before the device opens and checked against the official sha256
(`34b34b78…be74`, `tt_medsam/weights.py`); a mismatch raises `ValueError`. A `tt` backend that cannot open the device
or build the model raises. There is no fallback to the CPU.

The class carries `MODEL_NAME`, `ENV_PREFIX` (`MEDSAM`), `DEFAULT_REPO` and `DEFAULT_REVISION`.

## Warm-up

With `warmup` on, `from_pretrained` runs one call on a 64 x 64 blank image with one box, which compiles the device
kernels of the encoder and decoder. `model.info["warmup_ms"]` records it.

## Call

```python
out = model(image, boxes)
```

- `image`: a path or file bytes of a PNG or JPEG, a PIL image or a numpy array, `(H, W)` or `(H, W, 3)`, 8 bits. CT slices must already be
  windowed (MedSAM's CT preprocessing uses level 40 HU, width 400 HU over the volume, then scales to 0-255).
- `boxes`: `[[x0, y0, x1, y1], ...]` in image pixels, inside the image, `x0 < x1`, `y0 < y1`.

The image encoder runs once per call and the mask decoder once per box. A bad image or box raises
`tt_medsam.api.InputError` (a `ValueError`); a non-finite output raises `FloatingPointError` naming the tensor.

## Output

`Segmentation` with:

| field | type | meaning |
| --- | --- | --- |
| `height`, `width` | int | the input size |
| `boxes` | `(B, 4)` float32 | the boxes, in image pixels |
| `masks` | `(B, H, W)` uint8 | one 0/1 mask per box |
| `iou_pred` | `(B,)` float32 | the decoder's IoU estimate |
| `low_res_logits` | `(B, 1, 256, 256)` float32 | decoder logits before upsampling (not in `to_dict`) |
| `timing_ms` | dict | `preprocess`, `encoder`, `decoder`, `decoder_per_box`, `postprocess`, `e2e` |

`out.to_dict()` gives the `/predict` JSON: masks as row-major run lengths (`mask_rle`) with `mask_sha256`, `area_px`,
`iou_pred` and `box_xyxy`. `tt_medsam.api.rle_decode` turns `mask_rle` back into an array.

## Lifetime and information

`with MedSAM.from_pretrained(...) as model:` closes the device on exit; `model.close()` does the same. `model.info`
returns the model, backend, profile, precision table, weights (repo, revision, sha256), device, `boot_ms` and
`warmup_ms`; `model.device_info` the device alone.

## Tests

```bash
PYTHONPATH=code pytest -q code/tt_medsam/tests -m "not device"                     # host: no device, no ttnn
MEDSAM_WEIGHTS_DIR=<dir> PYTHONPATH=code pytest -q code/tt_medsam/tests/test_api_host.py    # cpu_fp32 vs the sample references
MEDSAM_PROFILE=fast pytest -q -m device code/tt_medsam/tests/test_e2e_device.py   # tt vs cpu_fp32, gates in test_e2e_device.gates.json
```

`test_pcc_device.py` compares every stage with fp32 CPU activations that are not shipped (`MEDSAM_GOLDENS`).

## Limits

Batch 1, one chip, box prompts only, 2D images. Each call runs the encoder again, even for the same image.
