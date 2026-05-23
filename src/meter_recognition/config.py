"""表计识别的集中配置文件。

这个模块只放“可调参数”和“固定标签”，尽量不要放复杂算法。
后续如果摄像头、光照、仪表盘样式发生变化，优先从这里调参，
这样可以避免把阈值散落到多个函数里，方便比赛现场快速修改。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# YOLOv8 只用于检测仪表盘 bbox，不参与状态分类。
# 项目约定模型路径为 model/best.pt。
YOLO_MODEL_PATH = PROJECT_ROOT / "model" / "best.pt"
YOLO_CONF_THRES = 0.50
YOLO_ROI_EXPAND_RATIO = 0.08
MIN_ROI_WIDTH = 80
MIN_ROI_HEIGHT = 80

# 终端输出和识别结果统一使用下面四个中文状态。
# 如果比赛要求修改输出文字，只需要改这里和 result_message()。
STATUS_HIGH = "偏高"
STATUS_LOW = "偏低"
STATUS_NORMAL = "正常"
STATUS_UNKNOWN = "未识别"

# OpenCV 的 putText 对中文支持不好，所以画面标注默认用英文。
# 终端输出仍然是中文，满足赛题要求。
STATUS_TO_ENGLISH = {
    STATUS_HIGH: "High",
    STATUS_LOW: "Low",
    STATUS_NORMAL: "Normal",
    STATUS_UNKNOWN: "Unknown",
}

# 颜色区域和中文状态的对应关系。
# 当前按赛题说明：红色=偏高，黄色=偏低，绿色=正常。
COLOR_TO_STATUS = {
    "red": STATUS_HIGH,
    "yellow": STATUS_LOW,
    "green": STATUS_NORMAL,
}

# OpenCV 的 HSV 色相 H 范围是 0~180，不是常见的 0~360。
# 红色跨越 0 度，所以要拆成两个区间；黄、绿各一个区间即可。
# 光照偏暗时，可以适当降低每个区间里的 S/V 下限。
HSV_RANGES = {
    "red": [
        ((0, 70, 45), (10, 255, 255)),
        ((170, 70, 45), (180, 255, 255)),
    ],
    "yellow": [
        ((15, 70, 60), (40, 255, 255)),
    ],
    "green": [
        ((40, 50, 45), (90, 255, 255)),
    ],
}


@dataclass(frozen=True)
class DetectorConfig:
    """传统视觉算法的可调参数。

    参数命名尽量和处理步骤对应：
    circle_* 控制表盘圆检测；
    canny_* 和 hough_* 控制边缘、直线、指针检测；
    color_* 控制沿指针方向采样颜色区域；
    smoothing_* 控制摄像头实时输出的稳定性。
    """

    # 为了提升实时速度，会把过大的摄像头画面缩小到这个宽度。
    # 如果画面很模糊，可以调大；如果帧率太低，可以调小。
    resize_width: int = 960

    # 霍夫圆参数。circle_param2 越小，越容易检测到圆，但误检也会增加。
    circle_dp: float = 1.2                #霍夫圆检测内部“投票空间”的分辨率与原图分辨率的比例关系。
    circle_min_dist_ratio: float = 0.45
    circle_param1: int = 120              #Canny 边缘检测的高阈值
    circle_param2: int = 34               #param2 越大，要求越严格：只有非常像圆的目标才会被检测出来,误检少,但容易漏检

    # 表盘半径占画面短边的比例范围，用来排除太小/太大的误检圆。
    circle_min_radius_ratio: float = 0.18
    circle_max_radius_ratio: float = 0.48

    # 圆检测缓存和平滑参数。摄像头实时识别时，霍夫圆偶尔会漏检或轻微跳动；
    # 短时间沿用上一帧圆并对新圆做平滑，可以让表盘轮廓更稳定。
    circle_cache_max_misses: int = 8
    circle_smooth_new_weight: float = 0.35
    circle_reuse_center_ratio: float = 0.20
    circle_reuse_radius_ratio: float = 0.20

    # Canny 边缘检测阈值。边缘断裂多时可以降低；噪声多时可以提高。
    canny_low: int = 50
    canny_high: int = 150

    # 霍夫直线参数。threshold 越小越容易找到线，min_line_length_ratio
    # 越小越容易接受短线段，但也更容易把刻度线误认为指针。
    hough_line_threshold: int = 45
    hough_min_line_length_ratio: float = 0.25
    hough_max_line_gap_ratio: float = 0.06

    # 指针应当穿过圆心附近，并且指针末端不能离圆心太近。
    # 这两个比例用于过滤刻度线、文字边缘等干扰线段。
    center_distance_ratio: float = 0.12
    min_tip_distance_ratio: float = 0.30

    # 沿指针方向延伸到半径 80% 的位置，在该点附近建立小圆采样区。
    # 为了减少“刚好采不到颜色区域”导致的未识别，实际统计会在多个半径比例采样。
    color_sample_ratio: float = 0.80
    color_sample_ratios: tuple[float, ...] = (0.72, 0.80, 0.88)
    color_sample_side_offset_ratio: float = 0.035
    color_sample_radius: int = 5

    # 三种颜色在采样圆内的最高像素数低于该阈值时，判为“未识别”。
    color_min_pixels: int = 12

    # 实时摄像头会对最近 15 帧中的有效状态做多数投票，减少旋转或抖动时的跳变。
    smoothing_window: int = 15
    smoothing_min_valid_votes: int = 3
    smoothing_unknown_hold_frames: int = 8

    # 终端中文输出的最短间隔，避免每秒刷出几十行。
    print_interval_seconds: float = 1.0

    # YOLOv8 仪表盘 ROI 检测参数。YOLO 只负责找表盘位置；
    # 指针识别、颜色采样和状态判断仍由 OpenCV 传统视觉完成。
    yolo_model_path: Path = YOLO_MODEL_PATH
    yolo_conf_thres: float = YOLO_CONF_THRES
    yolo_roi_expand_ratio: float = YOLO_ROI_EXPAND_RATIO
    min_roi_width: int = MIN_ROI_WIDTH
    min_roi_height: int = MIN_ROI_HEIGHT


DEFAULT_CONFIG = DetectorConfig()


def resolve_yolo_model_path(config: DetectorConfig = DEFAULT_CONFIG) -> Path:
    """返回可用的 YOLOv8 模型路径。

    项目统一使用 model/best.pt，禁止写死个人电脑绝对路径。
    """

    return config.yolo_model_path


def result_message(status: str) -> str:
    """生成统一的中文终端输出格式。"""

    return f"识别结果：仪表盘状态为{status}"
