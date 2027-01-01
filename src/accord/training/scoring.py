from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any


def validate_chunkable_head(head: Any, *, torch: Any) -> None:
    if type(head) is not torch.nn.Linear:
        raise ValueError("chunked head scoring requires a plain Linear language head outside LoRA")
    if "forward" in vars(head) and not hasattr(head, "_hf_hook"):
        raise ValueError("chunked head scoring cannot wrap a replaced head forward (FP32 head)")
    if head.weight.device.type == "meta":
        raise ValueError("chunked head scoring requires the language head's weights on a device")


def logit_postprocess(model: Any, *, torch: Any):
    """Return the transform the model's forward applies to its head output, if any.

    Gemma-family models soft-cap logits (``cap * tanh(logits / cap)``) after the
    head, with exactly these operations. Any other transform is caught by the
    probe check in ``chunked_policy_scores``.
    """

    config = getattr(model, "config", None)
    text = config.get_text_config() if hasattr(config, "get_text_config") else config
    cap = getattr(text, "final_logit_softcapping", None)
    if cap is None:
        return None

    def softcap(logits):
        logits = logits / cap
        logits = torch.tanh(logits)
        return logits * cap

    return softcap


@contextmanager
def deferred_head(head: Any, *, torch: Any):
    """Defer ``head``: record its input and autocast state, return a one-position probe.

    The probe is the real head output for the last position only, so whatever
    the model and its wrappers do to logits afterwards (soft-capping, the FP32
    output upcast) can be checked and mirrored. Accelerate's device hooks keep
    working because the hooked ``_old_forward`` is deferred instead of
    ``forward``.
    """

    captured = SimpleNamespace(hidden=None, probe=None, autocast=None, calls=0)
    guard = getattr(head, "_accord_finite_guard", None)
    attribute = (
        "_old_forward" if hasattr(head, "_hf_hook") and "_old_forward" in vars(head) else "forward"
    )
    previous = vars(head).get(attribute)

    def forward(hidden_states):
        device_type = hidden_states.device.type
        captured.calls += 1
        captured.hidden = hidden_states
        captured.autocast = (
            device_type,
            torch.get_autocast_dtype(device_type),
            torch.is_autocast_enabled(device_type),
        )
        with torch.no_grad():
            captured.probe = torch.nn.functional.linear(
                hidden_states[..., -1:, :], head.weight, head.bias
            )
        return captured.probe

    setattr(head, attribute, forward)
    if guard is not None:
        guard.deferred = True
    try:
        yield captured
    finally:
        if previous is None:
            delattr(head, attribute)
        else:
            setattr(head, attribute, previous)
        if guard is not None:
            guard.deferred = False
    if captured.calls != 1:
        raise RuntimeError(f"the policy forward called its language head {captured.calls} times")


def score_hidden(
    hidden: Any,
    head: Any,
    labels: Any,
    *,
    torch: Any,
    temperature: float,
    chunk_tokens: int,
    logits_dtype: Any,
    autocast: tuple[str, Any, bool],
    compute_entropy: bool = False,
    head_call: int | None = None,
    postprocess: Any = None,
) -> tuple[Any, Any]:
    """Score ``labels`` under ``head`` applied to ``hidden`` in token chunks."""

    from torch.utils.checkpoint import checkpoint
    from trl.trainer.utils import entropy_from_logits, selective_log_softmax

    device_type, autocast_dtype, autocast_enabled = autocast
    device = head.weight.device
    check = head_call is not None

    def head_logits(states):
        with torch.autocast(device_type, dtype=autocast_dtype, enabled=autocast_enabled):
            return torch.nn.functional.linear(states.to(device), head.weight, head.bias)

    def block(states, targets):
        logits = head_logits(states)
        finite = torch.isfinite(logits).all() if check else logits.new_ones((), dtype=torch.bool)
        if postprocess is not None:
            with torch.autocast(device_type, dtype=autocast_dtype, enabled=autocast_enabled):
                logits = postprocess(logits)
        if logits.dtype != logits_dtype:
            logits = logits.to(logits_dtype)
        logits = logits / temperature
        logps = selective_log_softmax(logits, targets.to(device))
        if compute_entropy:
            with torch.no_grad():
                entropy = entropy_from_logits(logits)
        else:
            entropy = logps.new_empty(0)
        return logps, entropy, finite

    keep_graph = torch.is_grad_enabled() and hidden.requires_grad
    all_logps, all_entropies = [], []
    for start in range(0, hidden.shape[1], chunk_tokens):
        states = hidden[:, start : start + chunk_tokens]
        targets = labels[:, start : start + chunk_tokens]
        if keep_graph:
            logps, entropy, finite = checkpoint(block, states, targets, use_reentrant=False)
        else:
            logps, entropy, finite = block(states, targets)
        if check and not bool(finite):
            with torch.no_grad():
                logits = head_logits(states)
            raise FloatingPointError(
                "non-finite GRPO logits from the native-precision language head; "
                f"head_call={head_call}, chunk_tokens=[{start}, {start + states.shape[1]}), "
                f"shape={tuple(logits.shape)}"
            )
        all_logps.append(logps)
        all_entropies.append(entropy)
    logps = torch.cat(all_logps, dim=1).to(labels.device)
    entropies = torch.cat(all_entropies, dim=1).to(labels.device) if compute_entropy else None
    return logps, entropies


def chunked_policy_scores(
    model: Any,
    head: Any,
    model_inputs: Mapping[str, Any],
    *,
    torch: Any,
    logits_to_keep: int,
    temperature: float,
    chunk_tokens: int,
    compute_entropy: bool = False,
    compute_aux_loss: bool = False,
    logits_dtype: Any = None,
) -> tuple[Any, Any, Any]:
    """Run one policy forward with the head deferred and score its last tokens."""

    postprocess = logit_postprocess(model, torch=torch)
    with deferred_head(head, torch=torch) as captured:
        outputs = model(**model_inputs)
    returned = outputs.logits
    aux_loss = outputs.aux_loss if compute_aux_loss else None
    del outputs
    expected = captured.probe
    if postprocess is not None:
        device_type, autocast_dtype, autocast_enabled = captured.autocast
        with (
            torch.no_grad(),
            torch.autocast(device_type, dtype=autocast_dtype, enabled=autocast_enabled),
        ):
            expected = postprocess(expected)
    if returned.shape != expected.shape or not torch.equal(
        returned, expected.to(device=returned.device, dtype=returned.dtype)
    ):
        raise ValueError(
            "the model transforms its language-head output in a way chunked head scoring "
            "does not reproduce; disable head_chunk_tokens for this model"
        )
    if logits_dtype is None:
        logits_dtype = returned.dtype
    del returned, expected
    guard = getattr(head, "_accord_finite_guard", None)
    head_call = guard.next_call() if guard is not None else None
    logps, entropies = score_hidden(
        captured.hidden[:, :-1, :][:, -logits_to_keep:, :],
        head,
        model_inputs["input_ids"][:, -logits_to_keep:],
        torch=torch,
        temperature=temperature,
        chunk_tokens=chunk_tokens,
        logits_dtype=logits_dtype,
        autocast=captured.autocast,
        compute_entropy=compute_entropy,
        head_call=head_call,
        postprocess=postprocess,
    )
    return logps, entropies, aux_loss
