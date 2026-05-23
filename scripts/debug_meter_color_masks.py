from __future__ import annotations

import argparse
import ast
import platform
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
CONFIG_PATH = SRC_DIR / "meter_recognition" / "config.py"
# 调试脚本放在 scripts/ 下，这里只把 src 加入搜索路径，不修改原有程序。
sys.path.insert(0, str(SRC_DIR))

from meter_recognition.config import HSV_RANGES

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None
    np = None


CONTROL_SPECS = (
    ("red_1", "red", 0),
    ("red_2", "red", 1),
    ("yellow", "yellow", 0),
    ("green", "green", 0),
)

TRACKBAR_LIMITS = {
    "H_min": 180,
    "H_max": 180,
    "S_min": 255,
    "S_max": 255,
    "V_min": 255,
    "V_max": 255,
}


def _noop(_value: int) -> None:
    """OpenCV trackbar 要求传入回调函数，这里不需要实时回调逻辑。"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="表计红黄绿 HSV mask 实时调试脚本")
    parser.add_argument(
        "--camera",
        default="0",
        help="摄像头编号或设备路径，默认 0；Ubuntu 可写 /dev/video0",
    )
    parser.add_argument("--width", type=int, default=1280, help="摄像头宽度，0 表示不设置")
    parser.add_argument("--height", type=int, default=720, help="摄像头高度，0 表示不设置")
    parser.add_argument("--mirror", action="store_true", help="左右镜像显示摄像头画面")
    return parser


def create_trackbars() -> None:
    """按当前 config.py 中的 HSV_RANGES 初始化红、黄、绿阈值滑条。"""

    for window_name, color_name, range_index in CONTROL_SPECS:
        lower, upper = HSV_RANGES[color_name][range_index]
        values = {
            "H_min": lower[0],
            "H_max": upper[0],
            "S_min": lower[1],
            "S_max": upper[1],
            "V_min": lower[2],
            "V_max": upper[2],
        }
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        for trackbar_name, max_value in TRACKBAR_LIMITS.items():
            cv2.createTrackbar(
                trackbar_name,
                window_name,
                int(values[trackbar_name]),
                max_value,
                _noop,
            )


def read_range(window_name: str) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """读取一个控制窗口里的 HSV 下限和上限。

    如果用户把 min 滑得比 max 大，脚本会自动交换两者，避免 mask 直接变空。
    """

    h_min = cv2.getTrackbarPos("H_min", window_name)
    h_max = cv2.getTrackbarPos("H_max", window_name)
    s_min = cv2.getTrackbarPos("S_min", window_name)
    s_max = cv2.getTrackbarPos("S_max", window_name)
    v_min = cv2.getTrackbarPos("V_min", window_name)
    v_max = cv2.getTrackbarPos("V_max", window_name)
    lower = (min(h_min, h_max), min(s_min, s_max), min(v_min, v_max))
    upper = (max(h_min, h_max), max(s_min, s_max), max(v_min, v_max))
    return lower, upper


def read_hsv_ranges() -> dict[str, list[tuple[tuple[int, int, int], tuple[int, int, int]]]]:
    """从滑条读取当前红、黄、绿 HSV 阈值。"""

    ranges: dict[str, list[tuple[tuple[int, int, int], tuple[int, int, int]]]] = {
        "red": [],
        "yellow": [],
        "green": [],
    }
    for window_name, color_name, _range_index in CONTROL_SPECS:
        ranges[color_name].append(read_range(window_name))
    return ranges


def build_color_masks(hsv, ranges: dict[str, list[tuple[tuple[int, int, int], tuple[int, int, int]]]]):
    """根据当前滑条阈值生成 red/yellow/green 三张二值 mask。"""

    masks = {}
    kernel = np.ones((3, 3), dtype=np.uint8)
    for color_name, color_ranges in ranges.items():
        color_mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
        for lower, upper in color_ranges:
            lower_arr = np.array(lower, dtype=np.uint8)
            upper_arr = np.array(upper, dtype=np.uint8)
            color_mask = cv2.bitwise_or(color_mask, cv2.inRange(hsv, lower_arr, upper_arr))

        # 轻量开运算用于去除孤立噪点，和正式检测流程保持接近。
        masks[color_name] = cv2.morphologyEx(color_mask, cv2.MORPH_OPEN, kernel, iterations=1)
    return masks


def build_overlay(frame, masks: dict[str, object]):
    """把三种 mask 叠加成彩色图，方便观察误检区域。"""

    overlay = np.zeros_like(frame)
    overlay[masks["red"] > 0] = (0, 0, 255)
    overlay[masks["yellow"] > 0] = (0, 255, 255)
    overlay[masks["green"] > 0] = (0, 255, 0)
    return cv2.addWeighted(frame, 0.65, overlay, 0.35, 0)


def print_hsv_ranges(ranges: dict[str, list[tuple[tuple[int, int, int], tuple[int, int, int]]]]) -> None:
    """按 config.py 可直接复制的格式打印当前 HSV_RANGES。"""

    print("当前 HSV_RANGES 建议值：")
    print(format_hsv_ranges(ranges))


def format_hsv_ranges(
    ranges: dict[str, list[tuple[tuple[int, int, int], tuple[int, int, int]]]],
) -> str:
    """把滑动条里的 HSV 阈值整理成 config.py 中 HSV_RANGES 的代码文本。"""

    lines = ["HSV_RANGES = {"]
    for color_name in ("red", "yellow", "green"):
        lines.append(f'    "{color_name}": [')
        for lower, upper in ranges[color_name]:
            lines.append(f"        ({lower}, {upper}),")
        lines.append("    ],")
    lines.append("}")
    return "\n".join(lines)


def save_hsv_ranges_to_config(
    ranges: dict[str, list[tuple[tuple[int, int, int], tuple[int, int, int]]]],
) -> bool:
    """把当前 HSV_RANGES 直接写回 src/meter_recognition/config.py。

    只替换 config.py 里的 HSV_RANGES 赋值块，不修改其它配置、注释和识别逻辑。
    """

    try:
        text = CONFIG_PATH.read_text(encoding="utf-8")
        tree = ast.parse(text)
    except OSError as exc:
        print(f"保存失败：无法读取配置文件：{exc}")
        return False
    except SyntaxError as exc:
        print(f"保存失败：config.py 语法异常，无法安全定位 HSV_RANGES：{exc}")
        return False

    target_node = None
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id == "HSV_RANGES":
                target_node = node
                break
        if target_node is not None:
            break

    if target_node is None or target_node.end_lineno is None:
        print("保存失败：没有在 config.py 中找到 HSV_RANGES 赋值块。")
        return False

    lines = text.splitlines()
    start = target_node.lineno - 1
    end = target_node.end_lineno
    new_lines = format_hsv_ranges(ranges).splitlines()
    updated_text = "\n".join([*lines[:start], *new_lines, *lines[end:]]) + "\n"

    try:
        CONFIG_PATH.write_text(updated_text, encoding="utf-8")
    except OSError as exc:
        print(f"保存失败：无法写入配置文件：{exc}")
        return False

    print(f"已保存当前 HSV_RANGES 到：{CONFIG_PATH}")
    return True


def run(args: argparse.Namespace) -> int:
    if cv2 is None or np is None:
        print("缺少依赖：请先运行 pip install -r requirements.txt")
        return 2

    cap = open_camera(args.camera)
    if args.width > 0:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    if args.height > 0:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    if not cap.isOpened():
        print("摄像头打开失败")
        return 1

    create_trackbars()
    print("颜色 mask 调试已启动：按 p 打印当前 HSV_RANGES，按 s 保存到 config.py，按 q 或 Esc 退出。", flush=True)

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("摄像头读取失败")
                return 1

            if args.mirror:
                frame = cv2.flip(frame, 1)

            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            ranges = read_hsv_ranges()
            masks = build_color_masks(hsv, ranges)
            overlay = build_overlay(frame, masks)

            cv2.imshow("origin", frame)
            cv2.imshow("red_mask", masks["red"])
            cv2.imshow("yellow_mask", masks["yellow"])
            cv2.imshow("green_mask", masks["green"])
            cv2.imshow("color_overlay", overlay)

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            if key == ord("p"):
                print_hsv_ranges(ranges)
            if key == ord("s"):
                save_hsv_ranges_to_config(ranges)
    finally:
        cap.release()
        destroy_windows()

    return 0


def parse_camera_source(camera: str):
    """把摄像头参数转换为 OpenCV 可接受的来源。"""

    camera_text = str(camera).strip()
    if camera_text.isdigit():
        return int(camera_text)
    return camera_text


def open_camera(camera: str):
    """跨平台打开摄像头，Ubuntu 数字编号优先使用 V4L2 后端。"""

    source = parse_camera_source(camera)
    if isinstance(source, int) and platform.system().lower() == "linux":
        return cv2.VideoCapture(source, cv2.CAP_V4L2)
    return cv2.VideoCapture(source)


def destroy_windows() -> None:
    """关闭 OpenCV 窗口，兼容无 GUI 后端的环境。"""

    try:
        cv2.destroyAllWindows()
    except cv2.error:
        pass


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
