"""Assistant-only loss boundaries for tool conversations."""

from collections.abc import Mapping
from typing import Any

IGNORE_INDEX = -100


def tokenise(row: Mapping[str, Any], *, tokenizer: Any) -> dict[str, Any]:
    """Render once and supervise every token affected by each assistant turn.

    A single-turn row supervises everything after its prompt. A trajectory row
    interleaves assistant turns with the tool responses they caused: each
    assistant turn is supervised from its own generation prompt to its end, and
    the tool responses between them stay context.
    """

    template_kwargs = row.get("chat_template_kwargs", {})
    if not isinstance(template_kwargs, Mapping):
        raise TypeError("chat_template_kwargs must be a mapping")
    kwargs = {"tools": row["tools"], **template_kwargs}
    prompt, completion = list(row["prompt"]), list(row["completion"])

    def render(messages, generation: bool) -> str:
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=generation, **kwargs
        )
        if not isinstance(text, str):
            raise TypeError("chat template did not render text")
        return text

    def encode(text: str) -> list[int]:
        return _template_input_ids(
            tokenizer(text, add_special_tokens=False, return_attention_mask=False)
        )

    full_text = render([*prompt, *completion], False)
    full_ids = encode(full_text)
    labels = [IGNORE_INDEX] * len(full_ids)

    for index, message in enumerate(completion):
        # A single completion is the target whatever it is; a trajectory's tool
        # responses are context.
        if len(completion) > 1 and message.get("role") != "assistant":
            continue
        prompt_text = render([*prompt, *completion[:index]], True)
        if not full_text.startswith(prompt_text):
            raise ValueError(
                f"rendered prompt is not a prefix of its completion for {row['example_id']}"
            )
        prompt_ids = encode(prompt_text)
        start = _completion_boundary(prompt_ids, full_ids)
        end = len(full_ids)
        if index + 1 < len(completion):
            end_text = render([*prompt, *completion[: index + 1]], False)
            if not full_text.startswith(end_text):
                raise ValueError(
                    f"rendered turn is not a prefix of its trajectory for {row['example_id']}"
                )
            end = _completion_boundary(encode(end_text), full_ids)
        labels[start:end] = full_ids[start:end]
    supervised_tokens = sum(label != IGNORE_INDEX for label in labels)
    if supervised_tokens < 1:
        raise ValueError(f"completion has no tokens for {row['example_id']}")
    return {
        "input_ids": full_ids,
        "labels": labels,
        "supervised_tokens": supervised_tokens,
    }


def _completion_boundary(prompt_ids: list[int], full_ids: list[int]) -> int:
    """Return the first token whose encoding is affected by appended completion text."""

    return next(
        (
            index
            for index, pair in enumerate(zip(prompt_ids, full_ids, strict=False))
            if pair[0] != pair[1]
        ),
        min(len(prompt_ids), len(full_ids)),
    )


def _template_input_ids(encoded: Any) -> list[int]:
    if isinstance(encoded, Mapping):
        encoded = encoded.get("input_ids")
    if hasattr(encoded, "tolist"):
        encoded = encoded.tolist()
    if not isinstance(encoded, list):
        raise TypeError("chat template did not return input_ids")
    if encoded and isinstance(encoded[0], list):
        if len(encoded) != 1:
            raise ValueError("chat template unexpectedly returned a batch")
        encoded = encoded[0]
    if not all(isinstance(token, int) for token in encoded):
        raise TypeError("chat template input_ids are not integers")
    return encoded
