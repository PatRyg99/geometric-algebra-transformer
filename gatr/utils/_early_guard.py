"""Publish completed replay guards without waiting for later stream work.

Each captured invocation writes one aligned int32 to mapped pinned host memory.
The host resets that slot only after observing the preceding publication. The
system-release store publishes the decision, not the output tensors: those stay
on the original stream, and their consumers still follow the entire graph.
Unsupported host mappings retain the ordinary synchronized GPU decision.
"""
import ctypes
import platform
import time
from collections import Counter
from functools import lru_cache

import torch
import triton
import triton.language as tl

COUNTS = Counter()


@triton.jit
def _publish(FLAG, HOST):
    pointer = tl.cast(HOST, tl.pointer_type(tl.int32))
    value = tl.load(FLAG).to(tl.int32)
    tl.inline_asm_elementwise(
        "st.release.sys.global.u32 [$1], $2; mov.u32 $0, 0;",
        constraints="=r,l,r",
        args=[pointer, value],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@lru_cache(maxsize=1)
def _driver():
    driver = ctypes.CDLL("libcuda.so.1")
    driver.cuPointerGetAttribute.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint64]
    driver.cuPointerGetAttribute.restype = ctypes.c_int
    return driver


def _mapped_slot(device):
    # CPython's aligned int32 load is sufficient on the qualified x86 host
    # memory model. Other host architectures retain the synchronized path.
    if platform.machine().lower() not in ("x86_64", "amd64"):
        return None
    try:
        with torch.cuda.device(device):
            storage = torch.empty(1, dtype=torch.int32, pin_memory=True)
            pointer = ctypes.c_uint64()
            # CU_POINTER_ATTRIBUTE_DEVICE_POINTER: query the actual mapping;
            # a CPU address must never be assumed to be device-addressable.
            result = _driver().cuPointerGetAttribute(
                ctypes.byref(pointer), 3, ctypes.c_uint64(storage.data_ptr())
            )
        if result or not pointer.value:
            return None
        return storage, pointer.value
    except (OSError, RuntimeError):
        return None


class GuardFlags(list):
    """Publish at the last guard append learned during replay warmup."""

    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.expected = 0
        self.published = self.usable = False
        self.storage = self.status = self.address = None
        self.reason = "no numerical guards"
        self.decision = self.workspace = None
        self.signature = ()

    def prepare(self, device, enabled):
        if not self:
            return
        self.reason = "disabled" if not enabled else "host mapping unavailable"
        if not enabled:
            return
        slot = _mapped_slot(device)
        if slot is None:
            return
        self.storage, self.address = slot
        self.status = ctypes.c_int32.from_address(self.storage.data_ptr())
        self.expected = len(self)
        self.signature = tuple((t.shape, t.dtype) for t in self)
        dtype = self[0].dtype
        for value in self[1:]:
            dtype = torch.promote_types(dtype, value.dtype)
        self.workspace = torch.empty(sum(t.numel() for t in self), device=device, dtype=dtype)
        self.decision = torch.empty((), device=device, dtype=torch.bool)
        self.reason = "capture not finalized"

    def append(self, value):
        super().append(value)
        if (
            self.status is not None
            and len(self) == self.expected
            and tuple((t.shape, t.dtype) for t in self) == self.signature
            and torch.cuda.is_current_stream_capturing()
        ):
            torch.cat(self, out=self.workspace)
            torch.all(self.workspace, out=self.decision)
            _publish[(1,)](self.decision, self.address, num_warps=4)
            self.published = True

    def clear(self):
        super().clear()
        self.published = False

    def finalize(self, separate_guard=False):
        self.usable = self.published and len(self) == self.expected and not separate_guard
        if self.usable:
            self.reason = "mapped host publication"
            COUNTS[self.kind + "_records"] += 1
        elif self.published:
            self.reason = "separate guard" if separate_guard else "guard count changed"

    def arm(self):
        if self.usable:
            self.status.value = -1

    def valid(self, fallback):
        if not self.usable:
            return bool(fallback)
        deadline = time.perf_counter() + 5.0
        while self.status.value < 0:
            if time.perf_counter() >= deadline:
                self.usable = False
                self.reason = "publication timeout"
                COUNTS["timeouts"] += 1
                return bool(fallback)
        COUNTS[self.kind + "_reads"] += 1
        valid = self.status.value == 1
        COUNTS[self.kind + "_false_reads"] += int(not valid)
        return valid
