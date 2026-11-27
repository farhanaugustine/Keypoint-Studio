#!/usr/bin/env python3
"""Portable launcher for the standalone annotator.

    python annotate.py init  path/to/images --keypoints "nose,left_ear,right_ear,tail_base" --classes mouse
    python annotate.py models --endpoint http://127.0.0.1:8081
    python annotate.py gui    path/to/images --model qwen2.5-vl-7b-instruct

Run it from any working directory: the annotator package sits next to this file, so
copying this whole folder to another machine is all the installation there is.
Requires Python 3.11+. Install with python -m pip install -e . from this folder;
see INSTALL.md for environment setup and the minimal legacy option.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from annotator.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
