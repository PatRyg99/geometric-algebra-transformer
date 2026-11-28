"""Deterministic read-only application fixture; imports no GATr implementation."""
import torch


def fixture(n, device, extra_queries=0, *, seed=6017):
    generator = torch.Generator(device=device).manual_seed(seed)

    def branch(s):
        physical = n + max(1, extra_queries)
        i = torch.arange(physical, device=device)
        target = i.clamp_max(n - 1)
        center = torch.stack((target % 16, target // 16 % 16, target // 256), -1).float()
        return dict(
            pos=1
            + 0.02 * center
            + 0.001 * torch.rand(physical, 3, device=device, generator=generator),
            x_vecs=torch.rand(physical, 1, 3, device=device, generator=generator),
            x=torch.rand(physical, s, device=device, generator=generator),
            batch=torch.zeros_like(i),
            anchors_index=i[:n],
            query_index=i[n : n + extra_queries],
            scale0_sampling_index=i[:n],
            scale0_pool_source=i,
            scale0_pool_target=target,
        )

    return dict(geometry=branch(2), domain=branch(3), flow={})
