"""Apply the attention contract to the optional probability-word backward."""
from gatr.primitives import _compensated_word_attention as implementation
from tests.gatr.primitives.test_compensated_backward_runtime import *


@pytest.fixture(autouse=True)
def probability_words(strict, monkeypatch):
    monkeypatch.setattr(comp, "_WORD_ONLY", True)
    implementation.runtime_statistics(reset=True)


def test_native_forward_and_probability_write_accounting():
    torch.manual_seed(984)
    q = torch.randn(1, 4, 17, 128, device="cuda", requires_grad=True)
    k = torch.randn_like(q, requires_grad=True)
    v = torch.randn(1, 4, 17, 160, device="cuda", requires_grad=True)
    a = memory_efficient_attention(*(x.transpose(1, 2).contiguous() for x in (q, k, v))).transpose(
        1, 2
    )
    b = comp.compensated_attention(q, k, v)
    g = torch.randn_like(a) * 1e-6
    close((a, *torch.autograd.grad(a, (q, k, v), g)), (b, *torch.autograd.grad(b, (q, k, v), g)))
    assert torch.equal(a, b)
    assert implementation.runtime_statistics()["avoided_probability_write_bytes"] == 4 * 17 * 17 * 4
