"""Platform opt-ins must not silently enable kernels on other architectures."""
import pytest
import torch

from gatr.primitives import _compensated_attention as comp
from gatr.utils import fused_cuda


@pytest.fixture(autouse=True)
def clear_platform_caches():
    for function in (comp._ampere_stack, comp._hopper_stack, fused_cuda._supported):
        function.cache_clear()
    yield
    for function in (comp._ampere_stack, comp._hopper_stack, fused_cuda._supported):
        function.cache_clear()


@pytest.mark.parametrize("capability", [(7, 5), (8, 0), (8, 6), (8, 9), (9, 0), (9, 1)])
@pytest.mark.parametrize("ampere", [False, True])
@pytest.mark.parametrize("hopper", [False, True])
def test_architecture_flags_are_independent(capability, ampere, hopper, monkeypatch):
    monkeypatch.setattr(torch, "__version__", "2.5.1+cu124")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: capability)
    monkeypatch.setattr(comp, "version", lambda name: "3.1.0")
    monkeypatch.setattr(fused_cuda, "version", lambda name: "3.1.0")
    monkeypatch.setattr(comp, "_EXPERIMENTAL_AMPERE", ampere)
    monkeypatch.setattr(comp, "_EXPERIMENTAL_HOPPER", hopper)
    device = torch.device("cuda")
    expected = (
        capability == (7, 5)
        or (ampere and capability in ((8, 0), (8, 6)))
        or (hopper and capability == (9, 0))
    )
    assert comp._supported(device) == expected
    # Enabling attention never enables unvalidated fused/PGA/MLP paths.
    assert fused_cuda._supported(device) == (capability == (7, 5))


@pytest.mark.parametrize(
    "torch_version,triton_version", [("2.5.0", "3.1.0"), ("2.6.0", "3.1.0"), ("2.5.1", "3.2.0")]
)
def test_hopper_version_gate_remains_exact(torch_version, triton_version, monkeypatch):
    monkeypatch.setattr(torch, "__version__", torch_version)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (9, 0))
    monkeypatch.setattr(comp, "version", lambda name: triton_version)
    monkeypatch.setattr(comp, "_supported_turing", lambda device: False)
    monkeypatch.setattr(comp, "_EXPERIMENTAL_AMPERE", True)
    monkeypatch.setattr(comp, "_EXPERIMENTAL_HOPPER", True)
    assert not comp._supported(torch.device("cuda"))


def test_hopper_never_queries_cuda_for_cpu_input(monkeypatch):
    def unexpected(device):
        raise AssertionError("CPU gate queried CUDA")

    monkeypatch.setattr(torch.cuda, "get_device_capability", unexpected)
    assert not comp._hopper_stack(torch.device("cpu"))
