"""Launch one evaluation endpoint or a training sampler."""

import argparse
import json
import os
import subprocess
from pathlib import Path

from accord.settings import MODELS, checkpoint, run_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--weights", type=Path, help="GGUF file or local MiniMax text checkpoint")
    parser.add_argument("--arm", default="base")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--llama", type=Path, help="llama.cpp checkout, required for adapter conversion"
    )
    parser.add_argument(
        "--python", default="python", help="SGLang or llama.cpp converter interpreter"
    )
    parser.add_argument("--sampler", action="store_true", help="GRPO sampling on a separate GPU")
    args = parser.parse_args()
    config = MODELS[args.model]
    common = ["--host", "127.0.0.1", "--port", str(args.port)]
    if args.sampler or "server" in config:
        if args.model == "minimax" and not args.weights:
            parser.error("MiniMax requires --weights pointing to the prepared text checkpoint")
        command = [
            args.python,
            "-m",
            "sglang.launch_server",
            *common,
            "--dtype",
            "bfloat16",
            "--mm-attention-backend",
            "sdpa",
        ]
        if args.weights:
            command += ["--model-path", str(args.weights)]
        else:
            command += ["--model-path", config["repo"], "--revision", config["revision"]]
        if args.sampler:
            if args.model not in {"gemma", "gpt"}:
                parser.error("SGLang training supports gemma and gpt")
            command += [
                "--tp-size",
                "1",
                "--enable-lora",
                "--max-lora-rank",
                str(config["rank"]),
                "--lora-target-modules",
                *config["targets"],
                "--attention-backend",
                "triton",
                "--enable-return-routed-experts",
                "--random-seed",
                str(args.seed or 601),
                "--mem-fraction-static",
                "0.85" if args.model == "gemma" else "0.9",
            ]
            if args.model == "gpt":
                command += ["--disable-prefill-cuda-graph", "--cuda-graph-max-bs-decode", "16"]
        else:
            command += [
                "--tp-size",
                "4",
                "--context-length",
                "65536",
                "--random-seed",
                "601",
                *config["server"],
            ]
        os.environ.update(config.get("environment", {}))
        os.environ["SGLANG_ENABLE_JIT_DEEPGEMM"] = "0"
        patch = Path("src/accord/training/sglang_patch").resolve()
        os.environ["PYTHONPATH"] = os.pathsep.join(
            filter(None, (str(patch), os.getenv("PYTHONPATH")))
        )
        os.environ["ACCORD_SGLANG_TOOLS_AS_SENT"] = "1"
    else:
        binary = args.llama / "build/bin/llama-server" if args.llama else "llama-server"
        command = [
            str(binary),
            *common,
            "--model",
            str(args.weights or Path("models") / config["gguf"]),
            "--ctx-size",
            "65536",
            "--parallel",
            "1",
            "--n-gpu-layers",
            "auto",
            "--split-mode",
            "layer",
            "--flash-attn",
            "on",
            "--jinja",
            "--reasoning",
            "on",
        ]
        if args.model == "gpt":
            command += ["--chat-template-file", "configs/harmony.jinja"]
        else:
            command += ["--chat-template-kwargs", json.dumps(config["template"])]
        if args.arm != "base":
            if not args.llama:
                parser.error("provide --llama for adapter conversion")
            step = checkpoint(args.model, args.arm, args.seed)
            adapter = run_dir(args.model, args.arm, args.seed) / str(step)
            target = adapter / "adapter.gguf"
            if not target.exists():
                from huggingface_hub import snapshot_download

                base = snapshot_download(
                    config["repo"],
                    revision=config["revision"],
                    allow_patterns=["*.json", "tokenizer*", "*.model"],
                )
                subprocess.run(
                    [
                        args.python,
                        "src/accord/training/convert.py",
                        args.model,
                        str(args.llama / "convert_lora_to_gguf.py"),
                        "--base",
                        base,
                        "--outfile",
                        str(target),
                        "--outtype",
                        "f16",
                        str(adapter),
                    ],
                    check=True,
                )
            command += ["--lora", str(target)]
    os.execvp(command[0], command)


if __name__ == "__main__":
    main()
