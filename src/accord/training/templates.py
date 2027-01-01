"""Training templates and exact string arguments for the benchmark tools."""

import copy

LLAMA_CPP_PARAMETER = r"<parameter=(?P<key>[^>\n]+)>\n(?P<value>.*?)\n</parameter>"


def keep_tool_arguments_as_text(tokenizer) -> None:
    """Parse tool-call parameter values as their raw text, as the evaluation server does."""
    template = getattr(tokenizer, "response_template", None)
    if not isinstance(template, dict):
        return
    tool_calls = template.get("fields", {}).get("tool_calls", {})
    if tool_calls.get("content") != "xml-inline":
        return
    template = copy.deepcopy(template)
    arguments = template["fields"]["tool_calls"].setdefault("content_args", {})
    if "<parameter=" in arguments.get("tag_pattern", ""):  # Qwen's; GLM-5's keeps its own
        arguments["tag_pattern"] = LLAMA_CPP_PARAMETER
    arguments["value_parser"] = {
        "name": "text",
        "args": {"strip": False},
    }  # the text parser strips by default
    tokenizer.response_template = template


HARMONY_TOOL_CALL = (
    r"(?:<\|channel\|>commentary\s+)?to=functions\.(?P<name>[^\s<]+)\s*"
    r"(?:<\|channel\|>commentary\s+|<\|constrain\|>)?json<\|message\|>"
)


def accept_harmony_call_layouts(tokenizer) -> None:
    """Parse GPT-OSS tool calls whichever harmony layout the model writes them in."""
    from trl import chat_template_utils

    gptoss = getattr(chat_template_utils, "gptoss_template", None)
    template = getattr(tokenizer, "response_template", None)
    if gptoss is None or not isinstance(template, dict):
        return
    if (
        template.get("fields", {}).get("tool_calls", {}).get("open_pattern")
        != gptoss["fields"]["tool_calls"]["open_pattern"]
    ):
        return
    template = copy.deepcopy(template)
    template["fields"]["tool_calls"]["open_pattern"] = HARMONY_TOOL_CALL
    tokenizer.response_template = template
