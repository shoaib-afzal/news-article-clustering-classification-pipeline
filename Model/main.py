"""
Model/main.py  (Stages 8-9 entry point)
========================================
Usage:
  python Model/main.py            # train, then final test evaluation
  python Model/main.py train      # fine-tune only (Model/train.py)
  python Model/main.py test       # evaluate best_model.pt on test set only
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode in ("all", "train"):
        import train
        train.main()
    if mode in ("all", "test"):
        import test
        test.main()
    if mode not in ("all", "train", "test"):
        raise SystemExit(f"Unknown mode {mode!r}; use all|train|test")


if __name__ == "__main__":
    main()
