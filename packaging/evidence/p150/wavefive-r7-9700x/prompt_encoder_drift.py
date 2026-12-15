"""Size of the host prompt-encoder drift from the committed goldens (test_prompt_encoder_host_matches_golden needs exact
equality). CPU only, no device: PYTHONPATH=code python packaging/evidence/p150/wavefive-r7-9700x/prompt_encoder_drift.py"""
import torch
from tt_medsam.reference.model import MedSAMReference
from tt_medsam.tt.stages import load_golden
S = "spleen_10_z026"
pe = MedSAMReference(precision="fp32").sam.prompt_encoder
with torch.no_grad():
    sparse, dense = pe(points=None, boxes=load_golden(S, "input.boxes")[:, None, :], masks=None)
    ipe = pe.get_dense_pe()
for k, t in (("prompt.sparse", sparse), ("prompt.dense", dense), ("prompt.image_pe", ipe)):
    g = load_golden(S, k); d = (t - g).abs()
    print(k, "equal" if torch.equal(t, g) else "differs", "max_abs %.3e" % d.max().item(), "n_diff %d/%d" % ((d > 0).sum().item(), d.numel()), "max_rel %.3e" % (d / g.abs().clamp_min(1e-12)).max().item())
