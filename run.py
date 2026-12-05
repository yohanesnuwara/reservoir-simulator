#!/usr/bin/env python3
"""Entry point:  python run.py workflow examples/oil_reservoir/config.yaml"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from resim.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
