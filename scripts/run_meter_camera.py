from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
# 入口脚本位于 scripts/ 下，源码包位于 src/ 下。
# 这里把 src 加入模块搜索路径，保证从项目根目录直接运行脚本即可。
sys.path.insert(0, str(SRC_DIR))

from meter_recognition.main import main


if __name__ == "__main__":
    # 自动补上 camera 子命令，所以只需要写：
    # python scripts/run_meter_camera.py --camera 0
    raise SystemExit(main(["camera", *sys.argv[1:]]))
