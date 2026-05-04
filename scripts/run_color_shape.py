from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
# 颜色形状任务目前只是预留入口，结构先和表计识别保持一致。
sys.path.insert(0, str(SRC_DIR))

from color_shape_recognition.main import main


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
