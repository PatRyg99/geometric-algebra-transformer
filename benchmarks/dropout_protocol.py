"""Matched training seeds and optional, untimed verification of dropout masks."""
import hashlib
import sys
from functools import wraps

import torch
import torch.nn.functional as functional


def phase_seed(seed, width, phase):
    """Separate initial/final checks from a changing, reproducible update sequence."""
    offset = {"initial": 0, "final": 1_000_000}.get(phase, phase)
    if not isinstance(offset, int) or offset < 0:
        raise ValueError("Expected initial, final or a positive update index")
    return (seed + 1_000_003 + width + offset) % (2**63 - 1)


def digest(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


class DropoutAudit:
    """Reconstruct exact masks from saved RNG states without advancing the stream.

    This adds CPU/GPU work and synchronization. Its runs validate masks and
    numerics only; their timing samples must never be reported as speedups.
    """

    def __init__(self):
        self.phase = "initial"
        self.records = []
        self.originals = {}
        self.captures = {}
        self.replay_originals = {}
        self.suppressed = 0

    def install(self):
        for name in ("dropout", "dropout1d"):
            original = getattr(functional, name)
            self.originals[name] = original
            setattr(functional, name, self.wrap(name, original))
        replay = sys.modules.get("gatr.utils.module_replay")
        if replay is not None:
            record = replay._Record
            self.replay_originals = {
                "class": record,
                "forward": record.forward,
                "eager_vjp": record.eager_vjp,
            }
            forward, eager_vjp = record.forward, record.eager_vjp

            def audited_forward(owner, *args, **kwargs):
                descriptors = self.captures.get(id(owner.forward_flags), (None, []))[1]
                before = torch.cuda.get_rng_state(owner.inputs[0].device) if descriptors else None
                result = forward(owner, *args, **kwargs)
                if descriptors and result[1]:
                    self.captured_masks(
                        descriptors, before, torch.cuda.get_rng_state(owner.inputs[0].device)
                    )
                return result

            def quiet_recompute(owner, *args, **kwargs):
                self.suppressed += 1
                try:
                    return eager_vjp(owner, *args, **kwargs)
                finally:
                    self.suppressed -= 1

            record.forward, record.eager_vjp = audited_forward, quiet_recompute
        return self

    def close(self):
        for name, original in self.originals.items():
            setattr(functional, name, original)
        self.originals.clear()
        if self.replay_originals:
            owner = self.replay_originals["class"]
            owner.forward = self.replay_originals["forward"]
            owner.eager_vjp = self.replay_originals["eager_vjp"]
            self.replay_originals.clear()

    @staticmethod
    def metadata(input, name):
        if name == "dropout1d":
            shape = (*input.shape[:-1], 1)
            stride = None
        else:
            shape, stride = tuple(input.shape), tuple(input.stride())
        return dict(
            shape=shape,
            stride=stride,
            dtype=input.dtype,
            device=input.device,
            offset=(input.data_ptr() // input.element_size()) % 16,
        )

    @staticmethod
    def ones(meta):
        if meta["stride"] is None:
            return torch.ones(meta["shape"], device=meta["device"], dtype=meta["dtype"])
        size = 1 + sum((d - 1) * s for d, s in zip(meta["shape"], meta["stride"]))
        storage = torch.ones(size + meta["offset"], device=meta["device"], dtype=meta["dtype"])
        return storage.as_strided(meta["shape"], meta["stride"], meta["offset"])

    def append(self, name, p, meta, mask_hash, before, after):
        self.records.append(
            dict(
                phase=self.phase,
                op=name,
                p=p,
                shape=list(meta["shape"]),
                mask_sha256=mask_hash,
                rng_before=digest(before),
                rng_after=digest(after),
            )
        )

    def captured_masks(self, descriptors, before, after):
        device = descriptors[0][2]["device"]
        with torch.random.fork_rng(devices=[device]):
            torch.cuda.set_rng_state(before, device)
            for name, p, meta, actual in descriptors:
                start = torch.cuda.get_rng_state(device)
                expected = self.originals[name](self.ones(meta), p=p, training=True, inplace=False)
                end = torch.cuda.get_rng_state(device)
                actual_hash, expected_hash = digest(actual.ne(0).to(torch.uint8)), digest(
                    expected.ne(0).to(torch.uint8)
                )
                if actual_hash != expected_hash:
                    raise RuntimeError(
                        "Captured dropout mask differs from the seeded native operator"
                    )
                self.append(name, p, meta, actual_hash, start, end)
            if not torch.equal(torch.cuda.get_rng_state(device), after):
                raise RuntimeError("Captured dropout RNG advancement differs from native operators")

    def wrap(self, name, original):
        @wraps(original)
        def audited(input, p=0.5, training=True, inplace=False):
            context = sys.modules.get("gatr.utils._attention_graph_context")
            internal = context is not None and context.FLAGS.get() is not None
            if not training or p == 0 or not input.is_cuda or self.suppressed:
                return original(input, p=p, training=training, inplace=inplace)
            if internal:
                output = original(input, p=p, training=training, inplace=inplace)
                if torch.cuda.is_current_stream_capturing():
                    function = output.grad_fn
                    if name == "dropout1d" and function is None and input.shape[-1] == 1:
                        mask = output
                    elif hasattr(function, "_saved_result1"):
                        mask = function._saved_result1
                    elif hasattr(function, "_saved_other"):
                        mask = function._saved_other
                    else:
                        raise RuntimeError("Cannot audit this captured dropout mask")
                    flags = context.FLAGS.get()
                    bucket = self.captures.setdefault(id(flags), (flags, []))[1]
                    bucket.append((name, p, self.metadata(input, name), mask))
                return output
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Dropout mask audit requires eager stochastic operations")
            before = torch.cuda.get_rng_state(input.device)
            output = original(input, p=p, training=training, inplace=inplace)
            after = torch.cuda.get_rng_state(input.device)
            # Feature dropout uses one random number per (row, channel),
            # independent of the spatial extent (16 blades versus one mask).
            meta = self.metadata(input, name)
            with torch.random.fork_rng(devices=[input.device]):
                torch.cuda.set_rng_state(before, input.device)
                ones = self.ones(meta)
                mask = original(
                    ones,
                    p=p,
                    training=True,
                    inplace=False,
                )
                mask_after = torch.cuda.get_rng_state(input.device)
                mask_hash = digest(mask.ne(0).to(torch.uint8))
            if not torch.equal(mask_after, after):
                raise RuntimeError(
                    "Reconstructed mask did not match the operator's RNG consumption"
                )
            self.append(name, p, meta, mask_hash, before, after)
            return output

        return audited

    def snapshot(self):
        return list(self.records)
