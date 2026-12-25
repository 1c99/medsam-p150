"""Trace capture and replay for the speed table (code/scripts/speed_table.py). The served model does not use it.

A trace records one device function's commands once and replays them without host dispatch work, so replay time is
device time. Replay writes the same output tensors every time, so a caller reads them before the next replay.

Trace needs fast dispatch. ttsim runs slow dispatch, whose command queue throws "Not supported for slow dispatch"
on capture (tt_metal/distributed/sd_mesh_command_queue.cpp); Traced.capture raises TraceUnavailable then, and also
when end_trace_capture fails.
"""

from contextlib import suppress
from dataclasses import dataclass, field
from typing import Callable

TRACE_REGION_SIZE = 64 << 20


class TraceUnavailable(RuntimeError):
    """begin_trace_capture refused (for example under slow dispatch) or end_trace_capture failed; the trace is
    released before this is raised."""


@dataclass
class Traced:
    """fn(*inputs) captured once. Calling it copies host tensors into ``inputs`` and replays the trace."""

    device: object
    trace_id: object
    inputs: tuple
    outputs: tuple
    released: bool = field(default=False)

    @classmethod
    def capture(cls, device, fn: Callable, inputs: tuple) -> "Traced":
        """One untraced run first: it compiles the kernels and lets ops cache device weights outside the trace."""
        import ttnn

        fn(*inputs)
        ttnn.synchronize_device(device)
        try:
            trace_id = ttnn.begin_trace_capture(device, cq_id=0)
        except Exception as e:
            raise TraceUnavailable(str(e)) from e
        try:
            out = fn(*inputs)
        except BaseException:
            with suppress(Exception):
                try:
                    ttnn.end_trace_capture(device, trace_id, cq_id=0)
                finally:
                    ttnn.release_trace(device, trace_id)
            raise
        try:
            ttnn.end_trace_capture(device, trace_id, cq_id=0)
        except Exception as e:
            with suppress(Exception):
                ttnn.release_trace(device, trace_id)
            raise TraceUnavailable(f"end_trace_capture failed: {e}") from e
        ttnn.synchronize_device(device)
        return cls(device, trace_id, tuple(inputs), out if isinstance(out, tuple) else (out,))

    def __call__(self, *host_inputs) -> tuple:
        """load then replay. Non-blocking; ttnn.synchronize_device (or a read) waits for it."""
        self.load(*host_inputs)
        return self.replay()

    def load(self, *host_inputs) -> None:
        """Copy host tensors into the trace's fixed device inputs."""
        import ttnn

        self._check_live()
        if len(host_inputs) != len(self.inputs):
            raise ValueError(f"trace takes {len(self.inputs)} inputs, got {len(host_inputs)}")
        for i, (h, d) in enumerate(zip(host_inputs, self.inputs)):
            if tuple(h.shape) != tuple(d.shape):
                raise ValueError(f"input {i} has shape {tuple(h.shape)}, the trace was captured with {tuple(d.shape)}")
        for h, d in zip(host_inputs, self.inputs):
            ttnn.copy_host_to_device_tensor(h, d)

    def replay(self) -> tuple:
        """Non-blocking replay on whatever the device inputs hold now."""
        import ttnn

        self._check_live()
        ttnn.execute_trace(self.device, self.trace_id, cq_id=0, blocking=False)
        return self.outputs

    def _check_live(self) -> None:
        if self.released:
            raise RuntimeError("trace was released")

    def release(self) -> None:
        import ttnn

        if not self.released:
            ttnn.release_trace(self.device, self.trace_id)
            self.released = True


def trace_encoder(model) -> Traced:
    """TtMedSAM's encoder from the uploaded image (patch_rows) to the embedding (1, 4096, 256)."""
    import torch

    x = model.encoder.upload_image(torch.zeros(1, 3, 1024, 1024))
    return Traced.capture(model.device, model.encoder.forward, (x,))


def trace_decoder(model, embedding) -> Traced:
    """One decoder pass against ``embedding`` (a device tensor that stays allocated, for example the encoder trace
    output); the input is the (1, 7, 256) token tensor from host_tokens, the outputs the decoder's (logits, IoU
    token). The host IoU head (MaskDecoder.iou) is outside the trace."""
    import torch
    import ttnn

    tokens = model.decoder.upload_tokens(model.sparse_prompt(torch.tensor([0.0, 0.0, 1024.0, 1024.0])))
    return Traced.capture(model.device, lambda t: model.decoder(ttnn.add(embedding, model.dense), model.image_pe, t),
                          (tokens,))


def host_image(image):
    """(1, 3, 1024, 1024) torch -> host tensor in upload_image's layout (patch_rows), for trace_encoder."""
    import ttnn

    from tt_medsam.tt.encoder import patch_rows

    return ttnn.from_torch(patch_rows(image.float()), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)


def host_tokens(model, box):
    """box (4,) xyxy in 1024 space -> host tensor in upload_tokens' layout, for trace_decoder."""
    import torch
    import ttnn

    t = torch.cat([model.decoder.output_tokens[None], model.sparse_prompt(box).float()], dim=1)
    return ttnn.from_torch(t.contiguous(), dtype=model.decoder.prec.activations, layout=ttnn.TILE_LAYOUT)
