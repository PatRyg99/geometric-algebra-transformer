"""Protect legacy-width arithmetic after the full-model tolerance rejection."""
import pytest
import torch
from gatr.primitives import _compensated_attention_kernels as p

@pytest.mark.parametrize("width",[8,32])
def test_non_primary_long_attention_retains_identical_arithmetic(width,monkeypatch):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()!=(7,5):
        pytest.skip("Validated SM75 stack required")
    torch.manual_seed(4971+width)
    n=5000
    q,k,v,g=[p.pack(torch.randn(4,n,f,device="cuda")*s) for f,s in [(8*width,.2),(8*width,.2),(10*width,.1),(10*width,1.e-8)]]
    monkeypatch.setattr(p,"_PERSISTENT_ACCUMULATOR",False)
    from gatr.primitives import _compensated_word_attention as word
    pw,_=word.probability(q,k,n,(10*width)**-.5)
    for left,right in [(q,k.T),(pw,v),(pw.T,g)]:
        monkeypatch.setattr(p,"_PERSISTENT_ACCUMULATOR",False)
        expected=p.multiply(left,right,products=3)
        monkeypatch.setattr(p,"_PERSISTENT_ACCUMULATOR",True)
        actual=p.multiply(left,right,products=3)
        assert torch.equal(actual,expected)
