# tt-metal patches

None. The package runs on unmodified tt-metal `v0.81.0-rc1` (`18b718f8cc9c9f15ecec754e28489d1dc915dd81`). Every op
it uses (linear, matmul, SDPA, layer_norm, softmax, gelu, conv2d, permute, reshape, pad, concat, slice) is stock
tt-metal. It has run on the ttsim simulator (v1.12.1) and on a p150a.

The device is opened with worker dispatch by default (`MEDSAM_DISPATCH=auto`, an 11 x 10 Tensix grid;
`code/tt_medsam/tt/common.py` `open_device`), because stock tt-metal `18b718f8` does not open a p150 with Ethernet
dispatch and the pinned tree has no Blackhole ETH-dispatch patch. `MEDSAM_DISPATCH=eth` gives the 12 x 10 grid that
the ttsim runs used (development log `eval/sim/logs/dispatch_probe.log`, not in this repository). The port uses interleaved DRAM tensors and default program configs; on
ttsim, encoder block 0 and the neck gave identical agreement values on both grids
(development log `eval/sim/logs/fix1027_j2_worker.log`, not in this repository).
