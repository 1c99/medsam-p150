# Media attribution

Every file in `media/` is a render made by `code/scripts/make_demo.py` from a sample shipped in
`code/tt_medsam/samples/` (Medical Segmentation Decathlon Task09_Spleen, Memorial Sloan Kettering Cancer Center,
CC-BY-SA 4.0; Antonelli et al., Nature Communications 13, 4128, 2022). The renders are derivatives of that image and
carry the same licence, CC-BY-SA 4.0.

| file | source | licence | changes | size | mask made by |
| --- | --- | --- | --- | --- | --- |
| `demo_cpu_fp32.png` | `code/tt_medsam/samples/spleen_10_z026.png` | CC-BY-SA 4.0 | predicted mask (red) and box prompt (green) drawn over the slice | 181463 bytes | cpu_fp32 |
| `demo_tt_fast.png` | `code/tt_medsam/samples/spleen_10_z026.png` | CC-BY-SA 4.0 | predicted mask (red) and box prompt (green) drawn over the slice | 181478 bytes | tt, profile fast, ttsim v1.12.1 (simulator, not a p150) |
