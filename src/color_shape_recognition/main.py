"""颜色和形状识别的命令行入口占位模块。

这个文件先保证 scripts/run_color_shape.py 可以运行。
后续完成第二部分时，只需要扩展参数并调用 detector.py 中的实际检测函数。
"""

from __future__ import annotations

import argparse
import sys

from .detector import detect_image


def build_parser() -> argparse.ArgumentParser:
    """创建颜色形状识别的命令行参数解析器。"""

    parser = argparse.ArgumentParser(description="颜色形状识别程序")
    parser.add_argument("--image", default="", help="输入图片路径")
    return parser


def main(argv: list[str] | None = None) -> int:
    """命令行统一入口。"""

    args = build_parser().parse_args(argv)
    detect_image(args.image)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
