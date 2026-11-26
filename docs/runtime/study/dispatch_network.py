"""Test full AB-GATr with einsum and uniform-attention candidates."""
import os
import sys

import projection_network
from paired import cli


def instrument(stack, mode):
    if mode in ("distance_bmm", "distance_path", "products_bmm", "all_bmm", "inner_bmm"):
        from dispatch_candidates import integrate
        integrate(stack,mode)
    if mode in ("xformers_uniform","sdpa","sdpa_efficient"):
        from dispatch_candidates import integrate_dispatch
        integrate_dispatch(stack,mode)


if __name__=="__main__":
    if sys.argv[1:2]==["worker"]:
        features=os.environ.get("GATR_STUDY_FEATURES_"+os.environ["GATR_STUDY_SIDE"])
        if features is not None:
            os.environ["GATR_FUSED_CUDA"]=features
    projection_network.instrument=instrument
    cli(projection_network.worker)
