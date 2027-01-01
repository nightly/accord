"""Write MiniMax-M3's serving checkpoint."""

import argparse
import json
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()

    import torch

    from accord.training.minimax import derive_serving_checkpoint

    start = time.monotonic()
    done = derive_serving_checkpoint(args.source, args.target, torch=torch)
    report = {
        "source": str(args.source),
        "target": str(args.target),
        "converted": done["converted"],
        "rewritten_shards": len(done["rewritten"]),
        "linked": len(done["linked"]),
        "seconds": round(time.monotonic() - start, 1),
    }
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
