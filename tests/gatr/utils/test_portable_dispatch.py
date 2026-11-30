"""Keep hardware qualification scoped to individual features."""
import pytest
import torch
from gatr.utils import fused_cuda


@pytest.fixture(autouse=True)
def reset_gate_cache(monkeypatch):
    monkeypatch.setattr(fused_cuda, "_PORTABLE_EXPERIMENT", False)
    monkeypatch.setattr(fused_cuda, "_AMPERE_EXPERIMENT", False)
    monkeypatch.setattr(fused_cuda, "_HOPPER_EXPERIMENT", False)
    fused_cuda._supported.cache_clear()
    fused_cuda._portable_hopper_supported.cache_clear()
    fused_cuda._portable_cuda_supported.cache_clear()
    yield
    fused_cuda._supported.cache_clear()
    fused_cuda._portable_hopper_supported.cache_clear()
    fused_cuda._portable_cuda_supported.cache_clear()


@pytest.mark.parametrize("capability", [(7, 5), (8, 0), (8, 6), (9, 0), (10, 0)])
@pytest.mark.parametrize("opt_in", [False, True])
def test_feature_scope(monkeypatch, capability, opt_in):
    features = fused_cuda._HOPPER_PORTABLE | {
        "gp_backward",
        "mlp_graph_sparse",
        "pga_native_order",
        "pga_sliced_forward",
        "flash",
    }
    monkeypatch.setattr(fused_cuda, "_HOPPER_EXPERIMENT", opt_in)
    monkeypatch.setattr(fused_cuda, "_REQUESTED", features)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: capability)
    monkeypatch.setattr(torch, "__version__", "2.5.1+cu124")
    monkeypatch.setattr(fused_cuda, "version", lambda package: "3.1.0")
    for name in features:
        expected = capability == (7, 5) or (
            opt_in
            and capability == (9, 0)
            and name in (fused_cuda._HOPPER_PORTABLE | fused_cuda._HOPPER_GRAPH_PGA)
        )
        assert fused_cuda.enabled(name, torch.device("cuda")) == (expected and name != "flash")


@pytest.mark.parametrize("torch_version,triton_version", [("2.6.0", "3.1.0"), ("2.5.1", "3.2.0")])
def test_unqualified_versions_fall_back(monkeypatch, torch_version, triton_version):
    monkeypatch.setattr(fused_cuda, "_HOPPER_EXPERIMENT", True)
    monkeypatch.setattr(fused_cuda, "_REQUESTED", frozenset(("mlp_graph",)))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (9, 0))
    monkeypatch.setattr(torch, "__version__", torch_version)
    monkeypatch.setattr(fused_cuda, "version", lambda package: triton_version)
    assert not fused_cuda.enabled("mlp_graph", torch.device("cuda"))


def test_cpu_and_unrequested_features_fall_back(monkeypatch):
    monkeypatch.setattr(fused_cuda, "_HOPPER_EXPERIMENT", True)
    monkeypatch.setattr(fused_cuda, "_REQUESTED", frozenset())
    assert not fused_cuda.enabled("mlp_graph", torch.device("cuda"))
    assert not fused_cuda.enabled("views", torch.device("cpu"))


def test_hopper_pga_entry_requires_a_capture_owner(monkeypatch):
    from gatr.utils._graph_algebra import _OWNER

    monkeypatch.setattr(fused_cuda, "_HOPPER_EXPERIMENT", True)
    monkeypatch.setattr(fused_cuda, "_REQUESTED", fused_cuda._HOPPER_OWNED_PGA)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (9, 0))
    monkeypatch.setattr(torch, "__version__", "2.5.1+cu124")
    monkeypatch.setattr(fused_cuda, "version", lambda package: "3.1.0")
    for name in fused_cuda._HOPPER_OWNED_PGA:
        assert not fused_cuda.enabled(name, torch.device("cuda"))
    token = _OWNER.set(object())
    try:
        for name in fused_cuda._HOPPER_OWNED_PGA:
            assert fused_cuda.enabled(name, torch.device("cuda"))
    finally:
        _OWNER.reset(token)


@pytest.mark.parametrize("capability", [(8, 0), (8, 6), (8, 9), (9, 0), (10, 0)])
@pytest.mark.parametrize("opt_in", [False, True])
def test_portable_opt_in_scope(monkeypatch, capability, opt_in):
    monkeypatch.setattr(fused_cuda, "_PORTABLE_EXPERIMENT", opt_in)
    monkeypatch.setattr(fused_cuda, "_AMPERE_EXPERIMENT", False)
    monkeypatch.setattr(fused_cuda, "_HOPPER_EXPERIMENT", False)
    monkeypatch.setattr(fused_cuda, "_REQUESTED", fused_cuda._HOPPER_PORTABLE)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: capability)
    monkeypatch.setattr(torch, "__version__", "2.5.1+cu124")
    monkeypatch.setattr(fused_cuda, "version", lambda package: "3.1.0")
    assert fused_cuda.enabled("views", torch.device("cuda")) == (opt_in and capability != (10, 0))
    assert not fused_cuda.enabled("gp_backward", torch.device("cuda"))


@pytest.mark.parametrize("capability", [(8, 0), (8, 6), (8, 9)])
def test_portable_pga_backward_has_an_owner_and_retains_native_forward(monkeypatch, capability):
    from gatr.utils._graph_algebra import _OWNER

    monkeypatch.setattr(fused_cuda, "_PORTABLE_EXPERIMENT", True)
    monkeypatch.setattr(
        fused_cuda,
        "_REQUESTED",
        fused_cuda._PORTABLE_OWNED_BACKWARD
        | {"pga_guarded_forward", "pga_sliced_forward", "pga_native_order_eager"},
    )
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: capability)
    monkeypatch.setattr(torch, "__version__", "2.5.1+cu124")
    monkeypatch.setattr(fused_cuda, "version", lambda package: "3.1.0")
    assert fused_cuda.enabled("mlp_graph_sparse", torch.device("cuda"))
    assert not fused_cuda.enabled("gp_backward", torch.device("cuda"))
    token = _OWNER.set(object())
    try:
        for name in fused_cuda._PORTABLE_OWNED_BACKWARD:
            assert fused_cuda.enabled(name, torch.device("cuda"))
        for name in ("pga_guarded_forward", "pga_sliced_forward", "pga_native_order_eager"):
            assert not fused_cuda.enabled(name, torch.device("cuda"))
    finally:
        _OWNER.reset(token)
