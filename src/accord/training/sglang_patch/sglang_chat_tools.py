"""Evaluation servers."""

import os

ORDER = ("name", "description", "parameters", "strict", "defer_loading")


def as_sent(tool):
    """A request tool with only the fields the client set, in the client's order."""
    function = tool.function
    sent = {"type": tool.type} if "type" in tool.model_fields_set else {}
    sent["function"] = {
        name: getattr(function, name) for name in ORDER if name in function.model_fields_set
    }
    if "defer_loading" in tool.model_fields_set:
        sent["defer_loading"] = tool.defer_loading
    return sent


def patch(module) -> None:
    original = module.OpenAIServingChat._apply_jinja_template
    if os.environ.get("ACCORD_SGLANG_TOOLS_AS_SENT") != "1" or getattr(
        original, "tools_as_sent", False
    ):
        return

    def _apply_jinja_template(self, request, tools, is_multimodal):
        if tools and request.tools:
            sent = {tool.function.name: as_sent(tool) for tool in request.tools}
            tools = [sent[tool["function"]["name"]] for tool in tools]
        return original(self, request, tools, is_multimodal)

    _apply_jinja_template.tools_as_sent = True
    module.OpenAIServingChat._apply_jinja_template = _apply_jinja_template
