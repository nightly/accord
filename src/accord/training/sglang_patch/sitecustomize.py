"""Load the LoRA and expert capture hooks in SGLang worker processes."""

import importlib
import importlib.abc
import sys

TARGETS = {
    key: ("sglang_gemma4",)
    for key in (
        "sglang.srt.lora.mem_pool",
        "sglang.srt.models.gemma4_mm",
        "sglang.srt.lora.lora_manager",
        "sglang.srt.state_capturer.routed_experts",
    )
}
TARGETS["sglang.srt.entrypoints.openai.serving_chat"] = ("sglang_chat_tools",)


class _PatchAfterImport(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name not in TARGETS:
            return None
        for finder in sys.meta_path:
            if finder is self or not hasattr(finder, "find_spec"):
                continue
            spec = finder.find_spec(name, path, target)
            if spec is not None:
                execute = spec.loader.exec_module

                def exec_module(module, execute=execute):
                    execute(module)
                    for patch in TARGETS[name]:
                        importlib.import_module(patch).patch(module)

                spec.loader.exec_module = exec_module
                return spec
        return None


sys.meta_path.insert(0, _PatchAfterImport())
