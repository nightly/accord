"""Routing replay for mixture-of-experts learners."""

from __future__ import annotations

import hashlib
import re

ROUTERS = ("GptOssTopKRouter", "Gemma4TextRouter")
_LAYER = re.compile(r"\.layers\.(\d+)\.")


def sequence_key(ids) -> str:
    """The table key of a rollout: the sha256 of its token ids, as 64-bit integers."""
    import numpy as np

    return hashlib.sha256(np.asarray(ids, dtype=np.int64).tobytes()).hexdigest()


class RouteTable:
    """Each rollout's expert choices, (positions, decoder layers, top-k) unsigned bytes as SGLang returns them (a
    dense layer's column unused), by `sequence_key` of its ids."""

    def __init__(self):
        self.routes = {}
        self.conflicts = (
            0  # identical rollouts the sampler routed differently (the first one's routes are kept)
        )
        self.layers = None  # the decoder layers with a router, once `install_route_replay` has run

    def clear(self) -> None:
        self.routes.clear()
        self.conflicts = 0

    def add(self, ids, routes) -> None:
        import numpy as np

        if len(routes) >= len(ids):
            raise ValueError("a rollout has a route for every position but its last at most")
        key = sequence_key(ids)
        held = self.routes.get(key)
        if held is None:
            self.routes[key] = routes
        elif held.shape != routes.shape or not np.array_equal(held, routes):
            self.conflicts += 1

    def batch(self, input_ids, attention_mask, *, torch):
        """A (batch, positions, layers, top-k) long tensor of the rows' routes, -1 where none, or None if no row is
        held. Real positions are those `attention_mask` marks, so either padding side works."""
        rows, layers, top_k = [], None, None
        for b in range(input_ids.shape[0]):
            real = (
                attention_mask[b].bool()
                if attention_mask is not None
                else torch.ones_like(input_ids[b], dtype=torch.bool)
            )
            routes = self.routes.get(sequence_key(input_ids[b][real].tolist()))
            rows.append((real, routes))
            if routes is not None:
                layers, top_k = routes.shape[1], routes.shape[2]
        if layers is None:
            return None
        table = torch.full(
            (*input_ids.shape, layers, top_k), -1, dtype=torch.long, device=input_ids.device
        )
        for b, (real, routes) in enumerate(rows):
            if routes is not None:
                positions = real.nonzero().flatten()[: len(routes)]
                table[b, positions] = torch.as_tensor(
                    routes, dtype=torch.long, device=input_ids.device
                )
        return table


def check_routes(batch, layers=None) -> None:
    """Refuse a batch's returned routes (a list of (positions, layers, top-k) arrays) that cannot be a router's choices."""
    import numpy as np

    routes = [r for r in batch if r is not None and len(r)]
    if not routes:
        return
    stacked = np.concatenate(routes)  # (positions, layers, k)
    if layers is not None:
        stacked = stacked[:, list(layers)]
    ordered = np.sort(stacked, axis=-1)
    if (ordered[..., 1:] == ordered[..., :-1]).any():
        raise RuntimeError("routing replay: a returned top-k names an expert twice (no capture?)")
    if len(ordered) > 1 and (ordered == ordered[:1]).all():
        raise RuntimeError("routing replay: the same experts at every returned position")
    if len(ordered) >= 32:
        names = list(layers) if layers is not None else list(range(ordered.shape[1]))
        still = [
            names[i] for i in range(ordered.shape[1]) if (ordered[:, i] == ordered[:1, i]).all()
        ]
        if still:
            raise RuntimeError(
                f"routing replay: layers {still} returned one expert set at every position"
            )


def _forced(module, logits, natural):
    """The replayed experts for this call's tokens where recorded, else `natural`."""
    routes = module.__dict__.get("_accord_routes")
    if routes is None:
        return natural
    if routes.shape[0] != logits.shape[0]:
        raise RuntimeError(f"routing replay: {routes.shape[0]} routes for {logits.shape[0]} tokens")
    recorded = (routes >= 0).all(-1, keepdim=True)
    return natural.where(~recorded, routes.to(natural.dtype))


def _gpt_oss_forward(self, hidden_states):
    """GptOssTopKRouter.forward with replay: softmax over the replayed experts' own logits."""
    import torch

    router_logits = torch.nn.functional.linear(hidden_states, self.weight, self.bias)
    router_top_value, router_indices = torch.topk(router_logits, self.top_k, dim=-1)
    forced = _forced(self, router_logits, router_indices)
    if forced is not router_indices:
        router_indices, router_top_value = forced, router_logits.gather(-1, forced)
    router_scores = torch.nn.functional.softmax(
        router_top_value, dim=1, dtype=router_top_value.dtype
    )
    return router_logits, router_scores, router_indices


def _gemma4_forward(self, hidden_states):
    """Gemma4TextRouter.forward with replay: the replayed experts' probabilities, renormalised and scaled."""
    import torch

    hidden_states = self.norm(hidden_states)
    hidden_states = hidden_states * self.scale * self.scalar_root_size
    expert_scores = self.proj(hidden_states)
    router_probabilities = torch.nn.functional.softmax(expert_scores, dim=-1, dtype=torch.float32)
    top_k_weights, top_k_index = torch.topk(
        router_probabilities, k=self.config.top_k_experts, dim=-1
    )
    forced = _forced(self, router_probabilities, top_k_index)
    if forced is not top_k_index:
        top_k_index, top_k_weights = forced, router_probabilities.gather(-1, forced)
    top_k_weights /= top_k_weights.sum(dim=-1, keepdim=True)
    top_k_weights = top_k_weights * self.per_expert_scale[top_k_index]
    return router_probabilities, top_k_weights, top_k_index


_FORWARDS = {"GptOssTopKRouter": _gpt_oss_forward, "Gemma4TextRouter": _gemma4_forward}


def install_route_replay(model, table: RouteTable, *, torch) -> int:
    """Make `model`'s MoE routers replay `table`'s routes."""
    from types import MethodType

    routers = []
    for name, module in model.named_modules():
        kind = type(module).__name__
        if kind in ROUTERS:
            match = _LAYER.search(f".{name}.")
            if match is None:
                raise ValueError(f"routing replay: no layer index in {name}")
            module.forward = MethodType(_FORWARDS[kind], module)
            routers.append((int(match.group(1)), module))
    if not routers:
        raise ValueError("routing replay needs a mixture-of-experts model with a known router")
    routers.sort(key=lambda pair: pair[0])
    table.layers = [layer for layer, _ in routers]
    decoder = model.get_decoder() if hasattr(model, "get_decoder") else model

    def select(_module, args, kwargs):
        input_ids = kwargs.get("input_ids", args[0] if args else None)
        if (
            input_ids is None
        ):  # embeddings only: an outer module that had the ids has selected this forward's routes
            return
        routes = table.batch(input_ids, kwargs.get("attention_mask"), torch=torch)
        if routes is not None and routes.shape[2] <= routers[-1][0]:
            raise RuntimeError(
                f"routing replay: routes for {routes.shape[2]} layers, a router at layer "
                f"{routers[-1][0]}"
            )
        for layer, router in routers:
            router._accord_routes = (
                None if routes is None else routes[:, :, layer].reshape(-1, routes.shape[-1])
            )

    path = next((name for name, module in model.named_modules() if module is decoder), "")
    parts = path.split(".") if path else []
    for depth in range(len(parts) + 1):
        model.get_submodule(".".join(parts[:depth])).register_forward_pre_hook(
            select, with_kwargs=True
        )
    return len(routers)
