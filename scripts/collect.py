"""Create the fixed-reference or on-policy SFT dataset once per model."""

import argparse

from accord.settings import SFT
from accord.training.sft import collect

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["qwen", "gpt"])
    parser.add_argument("arm", choices=SFT)
    parser.add_argument("--url", default="http://localhost:8080")
    args = parser.parse_args()
    collect(args.model, args.arm, args.url)
