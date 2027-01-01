"""Train one paper adapter to the selected checkpoint."""

import argparse

from accord.settings import POLICIES, SFT, checkpoint, run_dir
from accord.training import grpo, sft
from accord.training.model import load


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=POLICIES)
    parser.add_argument("arm", choices=POLICIES["qwen"])
    parser.add_argument("seed", type=int)
    parser.add_argument("--url", default="http://localhost:8080", help="Gemma or GPT-OSS sampler")
    args = parser.parse_args()
    name, arm, seed = args.model, args.arm, args.seed
    step = checkpoint(name, arm, seed)
    directory = run_dir(name, arm, seed)
    if (directory / str(step)).exists():
        parser.error(f"Already trained to step {step} in {directory}")
    from transformers import set_seed

    set_seed(seed)
    resume = run_dir(name, "accord_inform", seed) / "240" if arm == "halfway" else None
    model, tokenizer = load(name, sft=arm in SFT, resume=resume)
    if arm in SFT:
        sft.train(model, tokenizer, name, arm, directory)
    else:
        grpo.train(model, tokenizer, name, arm, seed, directory, args.url)


if __name__ == "__main__":
    main()
