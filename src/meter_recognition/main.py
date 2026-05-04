"""表计识别的命令行入口模块。

这个模块负责“怎么运行程序”，不负责具体识别算法：
- run_camera()：打开摄像头，循环读取画面并实时识别；
- StatusSmoother：对实时结果做多数投票，减少抖动；
- TerminalReporter：限制终端输出频率，保持中文输出清晰。

真正的图像处理算法在 detector.py 中。
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter, deque

from .config import DEFAULT_CONFIG, STATUS_UNKNOWN, result_message
from .detector import MeterDetector

try:
    import cv2
except ImportError:
    # 这里不立刻退出，是为了让 --help 在未安装依赖时仍然可用。
    # 真正执行摄像头识别时，会输出中文依赖提示。
    cv2 = None


class StatusSmoother:
    """实时识别结果平滑器。

    摄像头画面会因为手抖、反光、运动模糊导致某一帧识别错误。
    这里保存最近 window_size 帧状态，并在有效状态中用多数投票输出更稳定的状态。
    """

    def __init__(self, window_size: int, min_valid_votes: int, unknown_hold_frames: int) -> None:
        # deque(maxlen=...) 会自动丢弃最旧结果，适合维护滑动窗口。
        self.history: deque[str] = deque(maxlen=window_size)
        self.min_valid_votes = min_valid_votes
        self.unknown_hold_frames = unknown_hold_frames
        self.current_status = STATUS_UNKNOWN
        self.unknown_streak = 0

    def update(self, status: str) -> str:
        """加入最新状态，并返回平滑后的状态。"""

        self.history.append(status)
        if status == STATUS_UNKNOWN:
            self.unknown_streak += 1
            # 短暂的未识别通常来自圆/指针一帧漏检，先保持上一稳定状态，
            # 避免终端和画面在“未识别”和有效状态之间来回闪。
            if (
                self.current_status != STATUS_UNKNOWN
                and self.unknown_streak <= self.unknown_hold_frames
            ):
                return self.current_status
            if self.unknown_streak > self.unknown_hold_frames:
                self.current_status = STATUS_UNKNOWN
                return self.current_status
        else:
            self.unknown_streak = 0

        # “未识别”不参与有效状态投票，避免无效帧把红/黄/绿判断冲掉。
        # 有效状态至少累计到指定票数后才切换，减少单帧误检导致的跳变。
        valid_statuses = [item for item in self.history if item != STATUS_UNKNOWN]
        if not valid_statuses:
            return self.current_status

        status_counts = Counter(valid_statuses)
        best_status, votes = status_counts.most_common(1)[0]
        if votes >= self.min_valid_votes:
            self.current_status = best_status
        return self.current_status


class TerminalReporter:
    """中文终端输出限频器。

    比赛要求终端有中文输出，但摄像头每秒可能处理很多帧。
    如果每帧都打印，会刷屏且不利于录屏展示，所以这里做限频。
    """

    def __init__(self, interval_seconds: float) -> None:
        self.interval_seconds = interval_seconds
        self.last_status: str | None = None
        self.last_time = 0.0

    def report(self, status: str) -> None:
        """状态变化时立即输出；状态不变时按时间间隔重复输出。"""

        now = time.monotonic()
        if status != self.last_status or now - self.last_time >= self.interval_seconds:
            print(result_message(status), flush=True)
            self.last_status = status
            self.last_time = now


def run_camera(args: argparse.Namespace) -> int:
    """运行摄像头实时识别。

    返回值约定：
    0 表示正常退出；
    1 表示摄像头设备问题；
    2 表示缺少依赖等运行环境问题。
    """

    if cv2 is None:
        print("缺少依赖：请先运行 pip install -r requirements.txt")
        return 2

    # detector 负责单帧识别；smoother/reporter 负责实时展示体验。
    detector = MeterDetector()
    smoother = StatusSmoother(
        DEFAULT_CONFIG.smoothing_window,
        DEFAULT_CONFIG.smoothing_min_valid_votes,
        DEFAULT_CONFIG.smoothing_unknown_hold_frames,
    )
    reporter = TerminalReporter(DEFAULT_CONFIG.print_interval_seconds)

    # args.camera 通常为 0，若电脑有多个摄像头可改为 1、2 等。
    cap = cv2.VideoCapture(args.camera)

    # width/height 为 0 时不主动设置，使用摄像头默认分辨率。
    if args.width > 0:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    if args.height > 0:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    if not cap.isOpened():
        print("摄像头打开失败")
        return 1

    print("摄像头已打开，按 q 或 Esc 退出。", flush=True)
    try:
        while True:
            # 读取一帧 BGR 图像。OpenCV 摄像头默认颜色顺序是 BGR。
            ok, frame = cap.read()
            if not ok:
                print("摄像头读取失败")
                return 1

            try:
                result, annotated = detector.detect(frame)
            except RuntimeError as exc:
                print(str(exc))
                return 2

            # 对实时结果做多数投票，再按固定格式输出中文结果。
            stable_status = smoother.update(result.status)
            reporter.report(stable_status)
            # 视频流左上角也显示同一个投票后的状态，避免和终端输出不一致。
            annotated = detector.annotate_status(annotated, stable_status)

            # 标注图像用于录屏展示：表盘圆、圆心、指针、采样点、采样圆、状态等。
            cv2.imshow(args.window_name, annotated)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
    finally:
        # 无论正常退出还是中途错误，都释放摄像头和窗口资源。
        cap.release()
        cv2.destroyAllWindows()

    return 0


def build_parser() -> argparse.ArgumentParser:
    """创建命令行参数解析器。

    scripts/run_meter_camera.py 会自动传入 camera 子命令。
    如果直接运行 python -m meter_recognition.main，则需要自己写子命令。
    """

    parser = argparse.ArgumentParser(description="表计识别程序")
    subparsers = parser.add_subparsers(dest="mode", required=True)

    camera_parser = subparsers.add_parser("camera", help="摄像头实时识别")
    camera_parser.add_argument("--camera", type=int, default=0, help="摄像头编号，默认 0")
    camera_parser.add_argument("--width", type=int, default=1280, help="摄像头宽度，0 表示不设置")
    camera_parser.add_argument("--height", type=int, default=720, help="摄像头高度，0 表示不设置")
    camera_parser.add_argument("--window-name", default="Meter Recognition", help="窗口名称")
    camera_parser.set_defaults(func=run_camera)

    return parser


def main(argv: list[str] | None = None) -> int:
    """命令行统一入口，便于脚本和 python -m 两种方式复用。"""

    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
