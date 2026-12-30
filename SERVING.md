# Serving medsam-p150

> **Release v0.3.** The v1 frozen gates, the fp32 reference outputs (`*.reference.json`) and the goldens are not in
> this release; accuracy check v2 results are in `docs/ACCURACY.md`. Commands below that compare
> with those files (the smoke test's reference check, the device accuracy tests) need them.


| item | value |
| --- | --- |
| tt-metal | `v0.81.0-rc1`, `18b718f8cc9c9f15ecec754e28489d1dc915dd81`, unmodified (`patches/README.md`) |
| weights | `Aniketg6/Fine-Tuned-MedSAM@674b6d7927359beb26a5aa51f76d580a9c35720a`, `medsam_vit_b.pth`, sha256 `34b34b78c1d18cb8c6bf84cf9c00e135d6d6c965699f3c0e31ef1bc9dcb5be74` (checked on every load) |
| app | `tt_medsam.server.app:app` (FastAPI under uvicorn, `kind: tt-dit-server`) |
| device recipe | `ttnn.open_device(device_id, l1_small_size=32768, dispatch_core_config=DispatchCoreConfig(WORKER))`, one chip, 11 x 10 Tensix grid on a p150a (the default `MEDSAM_DISPATCH=auto`); `MEDSAM_DISPATCH=eth` opens with ETH dispatch instead (12 x 10 on ttsim; stock tt-metal does not open a p150 that way) |
| hardware | one Blackhole p150, mesh 1 x 1 |
| profiles | `fast` (default) and `accurate`, `MEDSAM_PROFILE` (`code/tt_medsam/tt/profiles.py`) |

## 1. Run on the host

### Sample reference files (not in this release)

The smoke test, `code/scripts/host_breakdown.py`, `code/scripts/make_demo.py`, `test_e2e_device.py` and part of
`test_api_host.py` read `code/tt_medsam/samples/spleen_10_z026.reference.json`, which this release does not ship. Create
it once from the Medical Segmentation Decathlon data and the pinned checkpoint (sha256 in the table above):

```bash
pip install -e '.[server,test,eval]'
bash code/scripts/fetch_samples.sh   # MSD Task09_Spleen (CC-BY-SA 4.0), about 1.5 GB download
export MEDSAM_DATA=$HOME/.cache/tt_medsam/samples MEDSAM_CKPT=<dir with medsam_vit_b.pth>/medsam_vit_b.pth
python code/scripts/make_goldens.py --out $HOME/.cache/tt_medsam/goldens --samples-out $HOME/.cache/tt_medsam/references
cp $HOME/.cache/tt_medsam/references/*.reference.json code/tt_medsam/samples/
```

The copies are untracked files under `code/`; remove them before packaging.

### Mac or any CPU host, `cpu_fp32` backend (run)

```bash
pip install -e '.[server,test]'
MEDSAM_BACKEND=cpu_fp32 MEDSAM_PROFILE=fast MEDSAM_WEIGHTS_DIR=<dir with medsam_vit_b.pth> PYTHONPATH=code \
  python -m uvicorn --host 127.0.0.1 --port 20000 --lifespan on tt_medsam.server.app:app &
S=$!; python code/tt_medsam/server/smoke_test.py --url http://127.0.0.1:20000 --wait 600 \
  --expect-backend cpu_fp32 --profile fast --out mac_cpu_fp32.smoke.json; R=$?; kill -TERM $S; wait $S; echo exit=$R
```

Without `MEDSAM_WEIGHTS_DIR` the weights come from the HF snapshot at the pinned revision. The smoke test compares the
server's mask with the sample's fp32 reference (above).

### ttsim, `tt` backend (run)

In a Lima VM with ttsim and tt-metal `18b718f8` (the port directory mounted at the same path), through the Python API.
A full forward of one image takes hours of simulator time, so the run is detached:

```bash
limactl shell <vm> bash -lc 'source ~/ttsim-env.sh; cd <repo>; export PYTHONPATH=<repo>/code:$PYTHONPATH \
  MEDSAM_WEIGHTS_DIR=<dir>; setsid nohup python examples/quickstart.py --backend tt --profile fast --no-warmup \
  --out-dir sim_tt.fast > sim_tt.fast.log 2>&1; echo $? > sim_tt.fast.exit' &
```

`--no-warmup` skips the warm-up call, which on the simulator costs one more full forward. `quickstart.json` records
the mask Dice against the sample's fp32 reference when that file is present. `code/scripts/sim.sh` and `sim_detached.sh` wrap the same pattern.

### p150

```bash
pip install -e '.[server,test,eval]'  # in tt-metal's python env; eval: test_e2e_device.py's MSD Spleen slices and eval.py
MEDSAM_PROFILE=fast python -m uvicorn --host 0.0.0.0 --port 20000 --lifespan on tt_medsam.server.app:app
python code/tt_medsam/server/smoke_test.py --url http://127.0.0.1:20000 --manifest tt-model.yaml --expect-backend tt
```

Served on the p150a of the test PC; speed in [docs/PERFORMANCE.md](docs/PERFORMANCE.md).

## 2. Package, serve, push

1. Validate the manifest offline (run, no Docker):

   ```bash
   python -c "from tt_kernel.container_manifest import load_container_manifest as L; m=L('tt-model.yaml', check_sources=True); print('VALID', m.name)"
   ```

2. Build the image (requires amd64 + Docker; not run):

   ```bash
   tt-model package --container tt-model.yaml --out <build-dir>
   ```

3. Smoke the built image once per profile (requires amd64 + Docker + p150; not run):

   ```bash
   bash code/scripts/container_smoke.sh <build-dir>/medsam-p150 20000 --profile fast
   bash code/scripts/container_smoke.sh <build-dir>/medsam-p150 20000 --profile accurate
   ```

4. Copy the publish overlay onto the staged directory (requires the owner; not run):

   ```bash
   D=<build-dir>/medsam-p150
   mkdir -p $D/examples $D/media $D/patches
   cp PYTHON.md SERVING.md tt-model.yaml pyproject.toml build_info.json $D/
   cp examples/quickstart.py $D/examples/
   cp media/ATTRIBUTION.md media/*.png $D/media/
   cp patches/README.md $D/patches/
   ```

5. Publish (requires the owner; not run):

   ```bash
   tt-model push <build-dir>/medsam-p150 --publish
   ```

## 3. Request / response contract

`POST /predict`, JSON:

| field | meaning |
| --- | --- |
| `image` | base64 of an 8-bit PNG or JPEG file (other formats get a 400), grayscale or RGB, at most `MEDSAM_MAX_PIXELS` pixels; CT already windowed |
| `boxes` | `[[x0, y0, x1, y1], ...]` in image pixels, inside the image, `x0 < x1`, `y0 < y1` |

Response: `{height, width, masks: [{box_xyxy, iou_pred, area_px, mask_sha256, mask_rle}], timing_ms}`.
`mask_rle` is `{size: [H, W], order: "C", counts: [...]}`, alternating 0-runs and 1-runs from a 0-run.
`timing_ms` holds `preprocess`, `encoder`, `decoder`, `decoder_per_box`, `postprocess`, `e2e` (the model call) and the
server's `decode`, `lock_wait` (time queued for the device), `model_call`, `total`.

Other routes: `GET /` (route list), `GET /health` and `GET /v1/health` (always 200: `status` ok / starting / error,
`backend`, `profile`, `device`, `error`), `GET /info` (backend, profile, precision table, weights, device, mesh shape,
boot and warm-up time, and `simulator`: true when the tt backend runs under `TT_METAL_SIMULATOR`; the
development run records under `packaging/evidence/fin1027/`, which are not in this repository, predate this field), `GET /v1/models` (a stub; not a chat API).

Errors: 400 for bad base64, an undecodable image or one that is not PNG or JPEG, an image that is not 8-bit (16-bit or float modes), an image over `MEDSAM_MAX_PIXELS`, a bad box or more than `MEDSAM_MAX_BOXES` boxes; 413 for a body over `MEDSAM_MAX_BODY_MB` (counted as it arrives, chunked or not); 422 for a schema error (unknown or missing field);
503 while starting; 500 for an inference failure (a non-finite output names the tensor).

Environment read by the app:

| variable | default | meaning |
| --- | --- | --- |
| `MEDSAM_BACKEND` | `tt` | `tt` or `cpu_fp32`; the image pins `tt` |
| `MEDSAM_PROFILE` | `fast` | `fast` or `accurate` |
| `MEDSAM_WEIGHTS_DIR` | unset | a directory with `medsam_vit_b.pth` (or the file); unset = HF snapshot |
| `MEDSAM_WARMUP` | `1` | `0` skips the warm-up call |
| `MEDSAM_MAX_BODY_MB` | `64` | request size limit |
| `MEDSAM_MAX_PIXELS` | `9437184` (3072 x 3072) | image pixel cap, checked from the header before decoding; host preprocessing needs about 500 bytes per input pixel and runs one request at a time, outside the device lock |
| `MEDSAM_MAX_BOXES` | `16` | boxes per request; the decoder runs once per box under the device lock |
| `HF_MODEL` | `Aniketg6/Fine-Tuned-MedSAM` | weights repo |
| `TT_MODEL_WEIGHTS_REVISION`, then `TT_WEIGHTS_REVISION` | the pin | weights commit |
| `MEDSAM_DISPATCH` | `auto` | `auto`, `eth` or `worker` dispatch cores. `auto` opens `worker`: stock tt-metal `18b718f8` does not open a p150 with ETH dispatch (`No core coordinate found at location: (0, 12, ETH, LOGICAL)`), and the p150a runs used worker dispatch (11 x 10 grid; `packaging/evidence/p150/wavefive-r7-9700x/server_fast.info.json` of release v0.1.0, variable unset). Every recorded ttsim model run used `eth` cores, except the `worker` fallback check below, and every ttsim run used slow dispatch mode (`TT_METAL_SLOW_DISPATCH_MODE=1`). The dispatch probe opened the device both ways (ETH 12x10, WORKER 11x10; development log `eval/sim/logs/dispatch_probe.log`, not in this repository). On ttsim `worker` gives an 11 x 10 grid, and encoder block 0 and the neck gave the same agreement values as with `eth` (development log `eval/sim/logs/fix1027_j2_worker.log`, not in this repository). `/info` `device.dispatch` and `device.grid` report what was opened |
| `TT_DEVICE_ID` | `0` | chip |
| `TT_MESH_SHAPE` | `1x1` | anything else is refused at startup |

## 4. Caveats

- A startup failure (weights, sha256, device) exits the server non-zero. There is no CPU fallback.
- One lock serializes model calls: batch 1, one chip.
- Each request runs the image encoder; boxes in the same request share the embedding.
- Host preprocessing is the upstream bicubic resize with anti-aliasing to 1024 x 1024 in scikit-image, one channel
  at a time: 40.7 ms for a 512 x 512 slice on the p150a host, about a quarter of a warm call
  (`packaging/evidence/p150/wavefive-r7-9700x/p150_fast_breakdown.jsonl`, `code/scripts/host_breakdown.py`).
- The model card's speed rows come from one p150a run set, `packaging/evidence/p150/wavefive-r7-9700x/`.
