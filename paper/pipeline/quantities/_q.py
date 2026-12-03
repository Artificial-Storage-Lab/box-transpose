#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from _common import (
    EXPERIMENTS, PAPER, RAW, ROOT, SECTIONS, SRC,
    banner, constant, emit, emit_defs, generated, median, number, rows, sci,
    tex_int, word,
)
