# code/scripts

| script | purpose | device |
|---|---|---|
| `fetch_samples.sh` | downloads the MSD Task09_Spleen archive (CC-BY-SA 4.0, about 1.5 GB, sha256-checked) for the gate / held-out device tests and the eval | no |
| `bench.py` | stage breakdown of warm calls through the Python API (preprocess, encoder, decoder per box, postprocess, e2e; p50 / p99); `--host-only` times the host stages without a model; under ttsim it labels every number as simulator time | yes (`--host-only`, `--backend cpu_fp32`: no) |
| `profile_ops.py` | per-op profile of one stage: op calls and simulator time (sim mode), or the tt-metal device profiler under tracy (hw mode) | yes |
| `profile_summary.py` | op tables from a device-profiler ops CSV or a sim-mode op JSON | no |
| `make_demo.py` | renders `media/*.png` (mask and box over the sample slice) through the Python API, or from a saved `examples/quickstart.py` output; `--compare ID...` renders fp32 vs tt fast from saved eval logits (under `$MEDSAM_DATA`) after checking them against the committed eval row; writes the row in `media/ATTRIBUTION.md` | `--backend tt` only |
| `speed_table.py` | the card's speed rows: `--part device` (encoder and per-box decoder as trace replay, bitwise-checked against untraced; falls back to untraced and records why when capture is refused, as on ttsim), `--part python` (warm `model()`), `--part served` (`POST /predict`); `--render` writes the table, labelling ttsim rows as not a speed. `packaging/p150_first_hour.sh` runs all of them on a p150 | `--part device`, `--part python` |
| `container_smoke.sh` | serves one serve profile of the built package with `tt-model serve`, runs `server/smoke_test.py --expect-backend tt` against it, keeps the evidence, and always stops it with `tt-model stop` | yes (amd64, Docker) |
| `make_goldens.py` | fp32 CPU activations at every stage for 3 fixed gate slices (`eval/goldens/`, not shipped) and the sample files in `code/tt_medsam/samples/` | no |
| `eval.py` | DSC / NSD on the fixed MSD Spleen gate / held-out splits for any backend (`cpu_fp32`, `cpu_bf16`, `tt_fast`, `tt_accurate`) | `tt_*` only |
| `run_e2e.py` | one chained device forward of a golden slice with per-stage agreement and the e2e gates | yes |
| `precision_probe.py`, `precision_ablation.py`, `compare_bf16_runs.py`, `compare_checkpoints.py`, `make_splits.py` | precision studies, checkpoint comparison and split generation used while porting | `precision_ablation.py` only |
| `sim.sh`, `sim_detached.sh` | run a Python command in a ttsim Lima VM (`TTSIM_BIN`, workspace-relative defaults) | ttsim |

Everything here ships in `code/` on the Hub and inside the image (`source.extra_code` lists `scripts`).
