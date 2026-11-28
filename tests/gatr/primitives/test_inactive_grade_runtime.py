"""Native output/derivative/RNG and compiler contracts for the fused projection."""
import pytest
import torch

from gatr.primitives._inactive_grade import inactive_grade
from gatr.primitives.dropout import _grade_dropout_native as native
from gatr.primitives.dropout import grade_dropout
from gatr.utils import fused_cuda


@pytest.fixture(autouse=True)
def precision(monkeypatch):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 5):
        pytest.skip("Inactive-grade CUDA operator validated on SM75")
    monkeypatch.setattr(fused_cuda, "_REQUESTED", fused_cuda._REQUESTED | {"inactive_grade"})
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False


def close(a, b):
    torch.testing.assert_close(a, b, equal_nan=True)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("layout", ["contiguous", "blade_stride", "expanded"])
@pytest.mark.parametrize(
    "case", ["finite", "nan", "inf", "negative_inf", "gradient_nan", "gradient_inf", "zeros"]
)
def test_values_vjps_and_ownership(dtype, layout, case):
    x = torch.randn(7, 4, 32 if layout == "blade_stride" else 16, device="cuda", dtype=dtype)
    if layout == "blade_stride":
        x = x[..., ::2]
    if layout == "expanded":
        x = x[:1].expand(7, -1, -1)
    if case in ("nan", "inf", "negative_inf"):
        x[0, 0, 3] = {"nan": float("nan"), "inf": float("inf"), "negative_inf": -float("inf")}[case]
    if case == "zeros":
        x.zero_()
    x = x.detach().requires_grad_()
    seed = torch.randn_like(x)
    if case.startswith("gradient_"):
        seed[0, 0, 3] = float("nan") if case.endswith("nan") else float("inf")
    a = native(x, 0, True)
    b = grade_dropout(x, 0, True)
    close(a, b)
    assert b.untyped_storage().data_ptr() != x.untyped_storage().data_ptr()
    (ga,) = torch.autograd.grad(a, x, seed)
    (gb,) = torch.autograd.grad(b, x, seed)
    close(ga, gb)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("p,training", [(0.0, True), (0.2, False), (0.2, True), (1.0, True)])
def test_rng_modes_and_higher_derivatives(dtype, p, training):
    x = torch.randn(7, 3, 16, device="cuda", dtype=dtype, requires_grad=True)
    results = []
    for op in (native, grade_dropout):
        torch.manual_seed(813)
        y = op(x, p, training)
        (g,) = torch.autograd.grad(y.float().sin().square().mean(), x, create_graph=True)
        (gg,) = torch.autograd.grad(g.float().sum(), x)
        results.append((y, g, gg, torch.cuda.get_rng_state()))
    for a, b in zip(*results):
        close(a, b)


@pytest.mark.parametrize("p", [-0.1, 1.1, float("nan")])
@pytest.mark.parametrize("training", [False, True])
def test_invalid_probability(p, training):
    x = torch.ones(2, 16, device="cpu" if p != p else "cuda")
    try:
        expected = native(x, p, training)
    except (RuntimeError, ValueError) as error:
        with pytest.raises(type(error)):
            grade_dropout(x, p, training)
    else:
        close(expected, grade_dropout(x, p, training))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_autocast_preserves_dtype(dtype):
    x = torch.randn(8, 16, device="cuda", dtype=dtype, requires_grad=True)
    results = []
    for op in (native, grade_dropout):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = op(x, 0.0, True)
        (g,) = torch.autograd.grad(y.float().square().mean(), x)
        results.append((y, g))
    for a, b in zip(*results):
        close(a, b)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_dispatcher_schema_and_aot(dtype):
    x = torch.randn(7, 3, 16, device="cuda", dtype=dtype, requires_grad=True)
    torch.library.opcheck(torch.ops.gatr_runtime.inactive_grade.default, (x,))


def test_compiled_forward_backward_fullgraph():
    def fn(x):
        return grade_dropout(x, 0.0, True).sin().square().mean()

    compiled = torch.compile(fn, fullgraph=True)
    for n in (7, 11):
        x = torch.randn(n, 3, 16, device="cuda", requires_grad=True)
        a = fn(x)
        (ga,) = torch.autograd.grad(a, x)
        b = compiled(x)
        (gb,) = torch.autograd.grad(b, x)
        close(a, b)
        close(ga, gb)


def test_empty():
    x = torch.empty(0, 3, 16, device="cuda", requires_grad=True)
    try:
        expected = native(x, 0.0)
    except Exception as error:
        with pytest.raises(type(error)):
            grade_dropout(x, 0.0)
    else:
        close(expected, grade_dropout(x, 0.0))


@pytest.mark.parametrize("device,dtype", [("cpu", torch.float32), ("cuda", torch.float64)])
def test_fallback_devices_and_precision(device, dtype):
    x = torch.randn(7, 3, 16, device=device, dtype=dtype, requires_grad=True)
    a = native(x, 0.0)
    b = grade_dropout(x, 0.0)
    close(a, b)
    close(
        torch.autograd.grad(a.square().mean(), x)[0], torch.autograd.grad(b.square().mean(), x)[0]
    )


def test_forward_mode_and_vmap_fallback():
    x = torch.randn(7, 3, 16, device="cuda")
    tangent = torch.randn_like(x)
    for fn in (lambda a: native(a, 0.0), lambda a: grade_dropout(a, 0.0)):
        y, jvp = torch.func.jvp(fn, (x,), (tangent,))
        close(y, native(x, 0.0))
        close(jvp, native(tangent, 0.0))
        close(torch.vmap(fn)(x), native(x, 0.0))
