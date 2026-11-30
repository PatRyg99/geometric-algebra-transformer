"""Matched stochastic inputs and a diagnostic that leaves the RNG stream intact."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks"))
from dropout_protocol import DropoutAudit, digest, phase_seed


def test_seed_schedule_changes_masks_between_updates_but_matches_workers():
    phases = ["initial", 1, 2, 3, "final"]
    native = [phase_seed(6119, 16, phase) for phase in phases]
    candidate = [phase_seed(6119, 16, phase) for phase in phases]
    assert native == candidate
    assert len(set(native)) == len(native)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_audit_preserves_masks_and_rng(dtype):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from gatr.primitives.dropout import _grade_dropout_native, grade_dropout
    from gatr.utils import fused_cuda

    original = fused_cuda._REQUESTED
    fused_cuda._REQUESTED = frozenset(("active_grade",))
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    x = torch.randn(2, 31, 8, 16, device="cuda", dtype=dtype)
    masks = []
    try:
        for operation in (_grade_dropout_native, grade_dropout):
            torch.manual_seed(8139)
            expected = operation(x, 0.1, True)
            expected_rng = torch.cuda.get_rng_state()
            torch.manual_seed(8139)
            audit = DropoutAudit().install()
            try:
                actual = operation(x, 0.1, True)
            finally:
                audit.close()
            assert torch.equal(expected_rng, torch.cuda.get_rng_state())
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            masks.append(audit.snapshot())
        assert masks[0] == masks[1]
        assert len(masks[0]) == 1
    finally:
        fused_cuda._REQUESTED = original


@pytest.mark.parametrize("holes", [False, True])
def test_scalar_audit_reconstructs_actual_mask_for_strided_inputs(holes):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    x = (
        torch.arange(1, 2 * 31 * 16 + 1, device="cuda", dtype=torch.float32)
        .reshape(2, 31, 16)
        .transpose(0, 1)
    )
    if holes:
        x = x[..., 0]
    audit = DropoutAudit().install()
    try:
        out = torch.nn.functional.dropout(x, p=0.1, training=True)
    finally:
        audit.close()
    assert audit.records[0]["mask_sha256"] == digest(out.ne(0).to(torch.uint8))


@pytest.mark.parametrize("active", [False, True])
def test_captured_mask_hashes_match_eager(active, monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    import copy
    from gatr.layers.dropout import GradeDropout
    from gatr.utils import fused_cuda
    from gatr.utils.module_replay import replay_modules

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(16, 16)
            self.drop = GradeDropout(0.1)

        def forward(self, x):
            x = self.linear(x)
            return self.drop(x, x[..., 0])

    monkeypatch.setattr(
        fused_cuda, "_REQUESTED", frozenset(("views", "active_grade") if active else ("views",))
    )
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    native = Model().cuda()
    candidate = copy.deepcopy(native)
    x = torch.randn(2, 13, 8, 16, device="cuda", requires_grad=True)
    histories = []
    for index, model in enumerate((native, candidate)):
        from contextlib import nullcontext

        scope = (
            nullcontext()
            if index == 0
            else replay_modules([model], attention="native", stochastic_replay=True, verbose=False)
        )
        with scope:
            audit = DropoutAudit().install()
            try:
                for phase in range(1, 3):
                    audit.phase = str(phase)
                    torch.manual_seed(8139 + phase)
                    out = model(x)
                    sum(t.square().mean() for t in out).backward()
            finally:
                audit.close()
        histories.append(audit.snapshot())
    assert len(histories[0]) == 4
    assert histories[0] == histories[1]
