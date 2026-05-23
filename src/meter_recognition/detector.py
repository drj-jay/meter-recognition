"""YOLOv8 ROI + 传统 OpenCV 的圆形表计识别核心模块。

主要流程：
1. 用 YOLOv8 检测仪表盘 bbox 并裁剪 ROI；
2. 在 YOLO ROI 内用传统 CV 定位表盘圆心和半径；
3. 在 ROI 中用 HSV 分割红/黄/绿颜色区域；
4. 在 ROI 中用 Canny + HoughLinesP 寻找穿过圆心的指针；
5. 沿指针方向延伸到半径 0.8 倍处建立采样圆；
6. 统计采样圆内红/黄/绿像素数量，并只用颜色投票判断状态。

YOLOv8 只负责找仪表盘位置，不直接判断偏高、偏低或正常。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

from .config import (
    COLOR_TO_STATUS,
    DEFAULT_CONFIG,
    HSV_RANGES,
    STATUS_TO_ENGLISH,
    STATUS_UNKNOWN,
    DetectorConfig,
)
from .geometry import (
    distance,
    farthest_endpoint_from_center,
    point_segment_distance,
)

try:
    import cv2
    import numpy as np
except ImportError as exc:  # pragma: no cover - handled at runtime.
    # 允许先查看 --help 或导入模块；真正调用 detect 时再提示缺少依赖。
    cv2 = None
    np = None
    _CV_IMPORT_ERROR = exc
else:
    _CV_IMPORT_ERROR = None


MeterBBox = tuple[int, int, int, int, float]


def load_yolo_model(model_path: str | Path):
    """加载 YOLOv8 仪表盘检测模型。

    模型只在程序启动时加载一次；如果模型或依赖不可用，抛出中文错误，
    由 main.py 统一输出并退出。
    """

    path = Path(model_path)
    if not path.exists():
        raise RuntimeError(f"YOLO 模型文件不存在：{path}")

    try:
        from ultralytics import YOLO
    except ImportError as exc:  # pragma: no cover - depends on runtime env.
        raise RuntimeError("缺少依赖：请先运行 pip install -r requirements.txt") from exc

    try:
        return YOLO(str(path))
    except Exception as exc:  # pragma: no cover - model loading depends on torch/weights.
        raise RuntimeError(f"YOLO 模型加载失败：{exc}") from exc


def detect_meter_bbox(frame, model, conf_thres: float = 0.5) -> MeterBBox | None:
    """使用 YOLOv8 检测仪表盘 bbox。

    返回置信度最高且面积有效的 bbox: (x1, y1, x2, y2, conf)。
    x2/y2 按图像坐标的右下角点处理，后续裁剪时会包含该点。
    """

    _require_opencv()
    if frame is None or frame.size == 0:
        return None

    results = model.predict(frame, conf=conf_thres, verbose=False)
    if not results:
        return None

    boxes = getattr(results[0], "boxes", None)
    if boxes is None or len(boxes) == 0:
        return None

    xyxy = boxes.xyxy.detach().cpu().numpy()
    confs = boxes.conf.detach().cpu().numpy()
    best_bbox = None
    best_conf = -1.0
    for coords, conf in zip(xyxy, confs):
        if float(conf) < conf_thres:
            continue
        x1, y1, x2, y2 = [float(v) for v in coords[:4]]
        if x2 <= x1 or y2 <= y1:
            continue
        if float(conf) > best_conf:
            best_conf = float(conf)
            best_bbox = (
                int(round(x1)),
                int(round(y1)),
                int(round(x2)),
                int(round(y2)),
                float(conf),
            )
    return best_bbox


def expand_and_clip_bbox(
    bbox: MeterBBox,
    frame_shape,
    expand_ratio: float = 0.08,
) -> MeterBBox | None:
    """对 YOLO bbox 进行外扩，并限制在图像边界内。"""

    if bbox is None:
        return None

    h, w = frame_shape[:2]
    x1, y1, x2, y2, conf = bbox
    box_w = x2 - x1
    box_h = y2 - y1
    if box_w <= 0 or box_h <= 0 or w <= 0 or h <= 0:
        return None

    expand_x = box_w * expand_ratio
    expand_y = box_h * expand_ratio
    new_x1 = max(0, int(math.floor(x1 - expand_x)))
    new_y1 = max(0, int(math.floor(y1 - expand_y)))
    new_x2 = min(w - 1, int(math.ceil(x2 + expand_x)))
    new_y2 = min(h - 1, int(math.ceil(y2 + expand_y)))
    if new_x2 <= new_x1 or new_y2 <= new_y1:
        return None
    return (new_x1, new_y1, new_x2, new_y2, conf)


def crop_meter_roi(
    frame,
    bbox: MeterBBox,
    min_width: int = 80,
    min_height: int = 80,
):
    """根据 bbox 从原图裁剪仪表盘 ROI。

    返回 (roi, offset)，offset 是 ROI 左上角在原图中的坐标。
    ROI 无效时返回 (None, (0, 0))，调用方输出中文提示并跳过当前帧。
    """

    _require_opencv()
    if frame is None or bbox is None:
        return None, (0, 0)

    h, w = frame.shape[:2]
    x1, y1, x2, y2, _conf = bbox
    if x1 < 0 or y1 < 0 or x2 >= w or y2 >= h:
        return None, (0, 0)
    if x2 - x1 + 1 < min_width or y2 - y1 + 1 < min_height:
        return None, (0, 0)

    roi = frame[y1 : y2 + 1, x1 : x2 + 1].copy()
    if roi.size == 0:
        return None, (0, 0)
    return roi, (x1, y1)


@dataclass(frozen=True)
class GaugeCircle:
    """检测到的仪表盘圆。

    x/y 是圆心坐标，radius 是半径，三者都使用当前处理画面的像素坐标。
    """

    x: int
    y: int
    radius: int


@dataclass(frozen=True)
class NeedleLine:
    """检测到的指针线段。

    x1/y1/x2/y2 是完整线段两端；
    tip_x/tip_y 是离圆心更远的端点，也就是指针尖端；
    score 是内部排序分数，数值越大代表越像指针。
    """

    x1: int
    y1: int
    x2: int
    y2: int
    tip_x: int
    tip_y: int
    score: float


@dataclass(frozen=True)
class DetectionResult:
    """一次识别的完整结果。

    status 是最终中文状态；
    confidence 是粗略置信度，主要用于调试观察，不用于比赛输出；
    reason 说明当前识别阶段；
    circle/needle/sample_center/color_scores 方便后续调试或可视化。
    """

    status: str
    confidence: float
    reason: str
    circle: GaugeCircle | None = None
    needle: NeedleLine | None = None
    sample_center: tuple[int, int] | None = None
    sample_radius: int = 0
    color_scores: dict[str, int] = field(default_factory=dict)
    yolo_bbox: MeterBBox | None = None


class MeterDetector:
    """检测单个圆形仪表盘并判断状态。

    这个类是表计识别的主入口。外部只需要调用 detect(frame)，
    就能拿到结构化识别结果和已经画好标注的图像。
    """

    def __init__(self, config: DetectorConfig = DEFAULT_CONFIG, yolo_model=None) -> None:
        # 配置只保留传统视觉阈值、采样位置和投票窗口等参数；
        # 状态分类完全依赖“指针方向 + 颜色采样”。
        self.config = config
        self.yolo_model = yolo_model
        self._last_circle: GaugeCircle | None = None
        self._circle_miss_count = 0

    def detect(self, frame):
        """识别一帧图像，并返回 (DetectionResult, 标注图像)。

        这里尽量不抛出普通识别失败异常：比如没找到圆、没找到指针，
        都会返回“未识别”结果，并在 reason 里说明原因。
        """

        _require_opencv()
        if frame is None or frame.size == 0:
            result = DetectionResult(STATUS_UNKNOWN, 0.0, "输入图像为空")
            return result, frame

        if self.yolo_model is not None:
            return self._detect_by_yolo_roi(frame)

        # 兼容无 YOLO 模型的调试场景：沿用原来的全图霍夫圆流程。
        return self._detect_by_full_frame_circle(frame)

    def _detect_by_full_frame_circle(self, frame):
        """原始全图霍夫圆定位流程，作为无 YOLO 模型时的调试兜底。"""

        working = self._resize(frame)

        raw_circle = self._detect_circle(working)
        circle = self._stable_circle(raw_circle)
        if circle is None:
            result = DetectionResult(STATUS_UNKNOWN, 0.0, "未检测到仪表盘")
            return result, self.annotate(working, result)

        roi, roi_circle, roi_origin = self._extract_meter_roi(working, circle)
        return self._recognize_from_roi(
            display_frame=working,
            roi=roi,
            roi_circle=roi_circle,
            roi_origin=roi_origin,
            circle=circle,
            yolo_bbox=None,
        )

    def _detect_by_yolo_roi(self, frame):
        """先用 YOLOv8 找仪表盘 ROI，再复用传统 CV 判断指针状态。"""

        raw_bbox = detect_meter_bbox(frame, self.yolo_model, self.config.yolo_conf_thres)
        if raw_bbox is None:
            result = DetectionResult(STATUS_UNKNOWN, 0.0, "未检测到仪表盘")
            return result, self.annotate(frame, result)

        bbox = expand_and_clip_bbox(raw_bbox, frame.shape, self.config.yolo_roi_expand_ratio)
        if bbox is None:
            result = DetectionResult(STATUS_UNKNOWN, 0.0, "仪表盘 ROI 无效")
            return result, self.annotate(frame, result)

        roi, roi_origin = crop_meter_roi(
            frame,
            bbox,
            self.config.min_roi_width,
            self.config.min_roi_height,
        )
        if roi is None:
            result = DetectionResult(STATUS_UNKNOWN, 0.0, "仪表盘 ROI 无效", yolo_bbox=bbox)
            return result, self.annotate(frame, result)

        # YOLO 已经完成全图定位。这里仅在裁剪后的 ROI 内寻找表盘圆，
        # 用于获得圆心和半径，后续指针检测与颜色采样逻辑保持不变。
        raw_roi_circle = self._detect_circle(roi)
        if raw_roi_circle is None:
            result = DetectionResult(STATUS_UNKNOWN, 0.0, "未检测到仪表盘", yolo_bbox=bbox)
            return result, self.annotate(frame, result)

        raw_global_circle = self._circle_to_frame(raw_roi_circle, roi_origin)
        circle = self._stable_circle(raw_global_circle)
        if circle is None:
            result = DetectionResult(STATUS_UNKNOWN, 0.0, "未检测到仪表盘", yolo_bbox=bbox)
            return result, self.annotate(frame, result)

        roi_circle = GaugeCircle(
            circle.x - roi_origin[0],
            circle.y - roi_origin[1],
            circle.radius,
        )
        if not self._circle_center_in_roi(roi_circle, roi):
            # 如果平滑后的圆心落出当前 YOLO ROI，退回本帧 ROI 内检测到的圆。
            circle = raw_global_circle
            roi_circle = raw_roi_circle

        return self._recognize_from_roi(
            display_frame=frame,
            roi=roi,
            roi_circle=roi_circle,
            roi_origin=roi_origin,
            circle=circle,
            yolo_bbox=bbox,
        )

    def _recognize_from_roi(
        self,
        display_frame,
        roi,
        roi_circle: GaugeCircle,
        roi_origin: tuple[int, int],
        circle: GaugeCircle,
        yolo_bbox: MeterBBox | None,
    ):
        """复用已有 ROI 内传统视觉流程识别指针和状态。"""

        # 第三步：在 ROI 内预先分割红、黄、绿三张 mask，分类时只统计 mask 像素。
        color_masks = self._build_color_masks(roi, roi_circle)

        # 第四步：在 ROI 内检测指针线段。候选线段必须经过 ROI 圆心附近。
        roi_needle = self._detect_needle(roi, roi_circle)
        if roi_needle is None:
            result = DetectionResult(
                STATUS_UNKNOWN,
                0.0,
                "未检测到指针",
                circle=circle,
                yolo_bbox=yolo_bbox,
            )
            return result, self.annotate(display_frame, result)
        needle = self._needle_to_frame(roi_needle, roi_origin)

        # 第五步：沿指针方向延伸到 0.8R 处建立采样小圆。
        # 最终状态只由采样圆里的红/黄/绿像素数量决定。
        (
            status,
            confidence,
            color_scores,
            sample_center_roi,
            sample_radius,
        ) = self._classify_by_color_masks(
            roi_circle,
            roi_needle,
            color_masks,
        )
        sample_center = None
        if sample_center_roi is not None:
            sample_center = (
                sample_center_roi[0] + roi_origin[0],
                sample_center_roi[1] + roi_origin[1],
            )

        result = DetectionResult(
            status=status,
            confidence=confidence,
            reason="颜色采样",
            circle=circle,
            needle=needle,
            sample_center=sample_center,
            sample_radius=sample_radius,
            color_scores=color_scores,
            yolo_bbox=yolo_bbox,
        )
        return result, self.annotate(display_frame, result)

    def annotate(self, frame, result: DetectionResult):
        """把识别信息画到图像上，用于录屏展示。

        标注内容包括：表盘圆、圆心、指针线、指针尖端、采样点、采样圆和状态。
        """

        _require_opencv()
        if frame is None:
            return frame

        image = frame.copy()
        if result.yolo_bbox is not None:
            # 蓝色矩形：YOLOv8 检测到并外扩后的仪表盘 ROI。
            x1, y1, x2, y2, conf = result.yolo_bbox
            cv2.rectangle(image, (x1, y1), (x2, y2), (255, 80, 0), 2)
            cv2.putText(
                image,
                f"YOLO {conf:.2f}",
                (x1, max(18, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 80, 0),
                2,
            )

        if result.circle is not None:
            # 绿色圆：仪表盘外轮廓；红点：圆心。
            center = (result.circle.x, result.circle.y)
            cv2.circle(image, center, result.circle.radius, (0, 220, 0), 2)
            cv2.circle(image, center, 4, (0, 0, 255), -1)

        if result.needle is not None:
            # 红线：检测到的指针；蓝点：指针尖端。
            cv2.line(
                image,
                (result.needle.x1, result.needle.y1),
                (result.needle.x2, result.needle.y2),
                (0, 0, 255),
                3,
            )
            cv2.circle(image, (result.needle.tip_x, result.needle.tip_y), 5, (255, 0, 0), -1)

        if result.sample_center is not None and result.sample_radius > 0:
            # 青色圆：最终用于统计红/黄/绿像素数量的采样区域；
            # 黄色点：采样圆心，位于圆心沿指针方向 0.8R 的位置。
            cv2.circle(image, result.sample_center, result.sample_radius, (255, 255, 0), 2)
            cv2.circle(image, result.sample_center, 3, (0, 255, 255), -1)

        label = f"Status: {STATUS_TO_ENGLISH.get(result.status, 'Unknown')}"
        detail = "color-sample"
        # OpenCV putText 原生中文支持较弱，所以画面上使用英文状态，
        # 终端输出仍使用中文，满足赛题“终端中文输出”的要求。
        cv2.rectangle(image, (8, 8), (380, 78), (0, 0, 0), -1)
        cv2.putText(image, label, (18, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 255), 2)
        cv2.putText(image, detail, (18, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (210, 210, 210), 1)
        return image

    def annotate_status(self, frame, status: str):
        """只刷新画面左上角状态文字，用于显示多帧投票后的稳定结果。

        detector.detect() 会先画出圆、中心、指针和采样圆；摄像头主循环再调用这个
        函数覆盖状态文字，保证视频流状态和终端输出使用同一个投票结果。
        """

        _require_opencv()
        if frame is None:
            return frame

        image = frame.copy()
        label = f"Status: {STATUS_TO_ENGLISH.get(status, 'Unknown')}"
        # 覆盖整块左上角区域，清掉单帧标注留下的第二行调试文字，只显示状态。
        cv2.rectangle(image, (8, 8), (380, 78), (0, 0, 0), -1)
        cv2.putText(image, label, (18, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 255), 2)
        return image

    def _stable_circle(self, detected: GaugeCircle | None) -> GaugeCircle | None:
        """对表盘圆做短期缓存和平滑，减少轮廓跳动和偶发漏检。

        霍夫圆在反光、运动模糊、边缘缺失时会短暂漏检。若上一帧已有可信圆，
        且漏检次数不多，就继续沿用上一帧圆；检测到新圆时，如果它和上一帧接近，
        则做加权平滑，让外轮廓不至于在视频中抖动。
        """

        if detected is None:
            if self._last_circle is None:
                return None
            self._circle_miss_count += 1
            if self._circle_miss_count <= self.config.circle_cache_max_misses:
                return self._last_circle
            self._last_circle = None
            return None

        self._circle_miss_count = 0
        if self._last_circle is None:
            self._last_circle = detected
            return detected

        center_shift = distance(
            (float(detected.x), float(detected.y)),
            (float(self._last_circle.x), float(self._last_circle.y)),
        )
        radius_shift = abs(detected.radius - self._last_circle.radius)
        max_center_shift = self._last_circle.radius * self.config.circle_reuse_center_ratio
        max_radius_shift = self._last_circle.radius * self.config.circle_reuse_radius_ratio

        if center_shift <= max_center_shift and radius_shift <= max_radius_shift:
            new_weight = self.config.circle_smooth_new_weight
            old_weight = 1.0 - new_weight
            smoothed = GaugeCircle(
                x=int(round(self._last_circle.x * old_weight + detected.x * new_weight)),
                y=int(round(self._last_circle.y * old_weight + detected.y * new_weight)),
                radius=int(round(self._last_circle.radius * old_weight + detected.radius * new_weight)),
            )
            self._last_circle = smoothed
            return smoothed

        # 如果新圆和上一帧相差很大，认为画面目标发生变化，直接切换到新圆。
        self._last_circle = detected
        return detected

    def _extract_meter_roi(self, frame, circle: GaugeCircle):
        """从整张图中裁剪仪表盘 ROI，并返回 ROI 内圆心坐标。

        ROI 以检测到的圆心为中心，保留约 1.05 倍半径的边界。
        后续 HSV 分割和 HoughLinesP 都在这个小区域内完成，速度更快、干扰更少。
        """

        h, w = frame.shape[:2]
        margin = int(round(circle.radius * 1.05))
        x0 = max(0, circle.x - margin)
        y0 = max(0, circle.y - margin)
        x1 = min(w, circle.x + margin + 1)
        y1 = min(h, circle.y + margin + 1)
        roi = frame[y0:y1, x0:x1].copy()
        roi_circle = GaugeCircle(circle.x - x0, circle.y - y0, circle.radius)
        return roi, roi_circle, (x0, y0)

    def _needle_to_frame(self, needle: NeedleLine, origin: tuple[int, int]) -> NeedleLine:
        """把 ROI 坐标系中的指针线段平移回整张图坐标系。"""

        ox, oy = origin
        return NeedleLine(
            x1=needle.x1 + ox,
            y1=needle.y1 + oy,
            x2=needle.x2 + ox,
            y2=needle.y2 + oy,
            tip_x=needle.tip_x + ox,
            tip_y=needle.tip_y + oy,
            score=needle.score,
        )

    def _circle_to_frame(self, circle: GaugeCircle, origin: tuple[int, int]) -> GaugeCircle:
        """把 ROI 坐标系中的表盘圆平移回整张图坐标系。"""

        ox, oy = origin
        return GaugeCircle(circle.x + ox, circle.y + oy, circle.radius)

    def _circle_center_in_roi(self, circle: GaugeCircle, roi) -> bool:
        """检查圆心是否仍位于当前 YOLO ROI 内。"""

        h, w = roi.shape[:2]
        return 0 <= circle.x < w and 0 <= circle.y < h and circle.radius > 0

    def _build_color_masks(self, roi, circle: GaugeCircle) -> dict[str, np.ndarray]:
        """在仪表盘 ROI 内用 HSV 阈值生成 red/yellow/green 三张 mask。

        颜色 mask 会再和表盘圆形 mask 相交，避免 ROI 边角或背景颜色参与投票。
        """

        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        circle_mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
        cv2.circle(circle_mask, (circle.x, circle.y), int(circle.radius * 0.95), 255, -1)

        masks = {}
        kernel = np.ones((3, 3), dtype=np.uint8)
        for color_name, ranges in HSV_RANGES.items():
            color_mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
            for lower, upper in ranges:
                lower_arr = np.array(lower, dtype=np.uint8)
                upper_arr = np.array(upper, dtype=np.uint8)
                color_mask = cv2.bitwise_or(color_mask, cv2.inRange(hsv, lower_arr, upper_arr))

            # 只保留表盘内部颜色，并做轻量开运算去掉零散噪点。
            color_mask = cv2.bitwise_and(color_mask, color_mask, mask=circle_mask)
            color_mask = cv2.morphologyEx(color_mask, cv2.MORPH_OPEN, kernel, iterations=1)
            masks[color_name] = color_mask
        return masks

    def _resize(self, frame):
        """按配置宽度等比例缩小画面。

        只缩小不放大，避免小图被插值放大后引入虚假的边缘。
        """

        h, w = frame.shape[:2]
        if w <= self.config.resize_width:
            return frame.copy()
        scale = self.config.resize_width / float(w)
        size = (self.config.resize_width, int(h * scale))
        return cv2.resize(frame, size, interpolation=cv2.INTER_AREA)

    def _detect_circle(self, frame) -> GaugeCircle | None:
        """检测仪表盘外圆。

        优先使用霍夫圆，因为它对圆形表盘最直接；
        如果霍夫圆失败，再用轮廓最小外接圆兜底。
        """

        # 灰度化 + 高斯模糊：减少纹理、刻度和噪声对圆检测的干扰。
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (9, 9), 2)
        h, w = gray.shape[:2]
        min_side = min(h, w)

        # 半径范围按画面短边比例计算，适应不同分辨率。
        min_radius = max(20, int(min_side * self.config.circle_min_radius_ratio))
        max_radius = int(min_side * self.config.circle_max_radius_ratio)
        min_dist = max(40, int(min_side * self.config.circle_min_dist_ratio))

        circles = cv2.HoughCircles(
            gray,
            cv2.HOUGH_GRADIENT,
            dp=self.config.circle_dp,
            minDist=min_dist,
            param1=self.config.circle_param1,
            param2=self.config.circle_param2,
            minRadius=min_radius,
            maxRadius=max_radius,
        )
        if circles is not None:
            candidates = np.round(circles[0]).astype(int)
            frame_center = (w / 2.0, h / 2.0)
            # 多个圆候选时，优先选择半径较大且靠近画面中心的圆。
            # 这适合录屏展示中“一个仪表盘占画面主体”的场景。
            best = max(
                candidates,
                key=lambda c: c[2] - 0.15 * distance((c[0], c[1]), frame_center),
            )
            return GaugeCircle(int(best[0]), int(best[1]), int(best[2]))

        return self._detect_circle_by_contour(gray)

    def _detect_circle_by_contour(self, gray) -> GaugeCircle | None:
        """霍夫圆失败时的兜底圆检测。

        通过 Canny 边缘找外轮廓，再计算最小外接圆，并用圆度过滤。
        这个方法更宽松，但也更容易误检，所以只作为备选。
        """

        h, w = gray.shape[:2]
        min_side = min(h, w)
        min_radius = max(20, int(min_side * self.config.circle_min_radius_ratio))
        max_radius = int(min_side * self.config.circle_max_radius_ratio)
        edges = cv2.Canny(gray, self.config.canny_low, self.config.canny_high)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        best_circle = None
        best_score = 0.0
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < 300:
                continue
            (x, y), radius = cv2.minEnclosingCircle(contour)
            if radius < min_radius or radius > max_radius:
                continue
            circle_area = math.pi * radius * radius
            if circle_area <= 0:
                continue
            circularity = area / circle_area
            # circularity 越接近 1，轮廓越像完整圆。
            if circularity < 0.28:
                continue
            score = circularity * radius
            if score > best_score:
                best_score = score
                best_circle = GaugeCircle(int(round(x)), int(round(y)), int(round(radius)))
        return best_circle

    def _detect_needle(self, frame, circle: GaugeCircle) -> NeedleLine | None:
        """在仪表盘圆内检测指针。

        按赛题要求使用 Canny + HoughLinesP 提取候选线段，
        再筛选经过圆心附近且长度较长的线段作为指针。
        """

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(gray, self.config.canny_low, self.config.canny_high)

        # 只保留仪表盘内部边缘，避免背景直线、桌面边缘等干扰。
        mask = np.zeros(gray.shape, dtype=np.uint8)
        cv2.circle(mask, (circle.x, circle.y), int(circle.radius * 0.92), 255, -1)
        edges = cv2.bitwise_and(edges, edges, mask=mask)

        # 线段长度和间隙按半径比例计算，适配不同大小的表盘。
        min_length = max(20, int(circle.radius * self.config.hough_min_line_length_ratio))
        max_gap = max(4, int(circle.radius * self.config.hough_max_line_gap_ratio))
        lines = cv2.HoughLinesP(
            edges,
            rho=1,
            theta=np.pi / 180.0,
            threshold=self.config.hough_line_threshold,
            minLineLength=min_length,
            maxLineGap=max_gap,
        )
        return self._best_needle_from_lines(lines, circle)

    def _best_needle_from_lines(self, lines, circle: GaugeCircle) -> NeedleLine | None:
        """从霍夫直线候选中挑出最像指针的一条。

        过滤标准：
        1. 线段足够长；
        2. 线段经过圆心附近；
        3. 离圆心更远的端点足够靠外；
        4. 综合长度、尖端距离、圆心偏差打分。
        """

        if lines is None:
            return None

        center = (float(circle.x), float(circle.y))
        max_center_distance = circle.radius * self.config.center_distance_ratio
        min_tip_distance = circle.radius * self.config.min_tip_distance_ratio

        best_line = None
        best_score = -1.0
        for item in lines.reshape(-1, 4):
            x1, y1, x2, y2 = [int(v) for v in item]
            start = (float(x1), float(y1))
            end = (float(x2), float(y2))
            length = distance(start, end)
            if length < circle.radius * self.config.hough_min_line_length_ratio:
                continue

            # 指针通常从圆心附近出发；刻度线虽然也直，但一般不穿过圆心。
            center_distance = point_segment_distance(center, start, end)
            if center_distance > max_center_distance:
                continue

            # 指针尖端取离圆心更远的端点，并要求它不能太靠近圆心。
            tip = farthest_endpoint_from_center(start, end, center)
            tip_distance = distance(tip, center)
            if tip_distance < min_tip_distance:
                continue

            # 分数越高越像指针：长、靠外、经过圆心附近。
            score = length + 0.8 * tip_distance - 3.0 * center_distance
            if score > best_score:
                best_score = score
                best_line = NeedleLine(
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    tip_x=int(round(tip[0])),
                    tip_y=int(round(tip[1])),
                    score=score,
                )
        return best_line

    def _classify_by_color_masks(
        self,
        circle: GaugeCircle,
        needle: NeedleLine,
        color_masks: dict[str, np.ndarray],
    ) -> tuple[str, float, dict[str, int], tuple[int, int] | None, int]:
        """用“指针方向 + 颜色采样”判断当前帧状态。

        分类依据是采样圆内 red/yellow/green 三张 mask 的像素数量。
        """

        sample_radius = self.config.color_sample_radius
        mask_shape = next(iter(color_masks.values())).shape
        sample_mask = np.zeros(mask_shape, dtype=np.uint8)

        center = np.array([float(circle.x), float(circle.y)], dtype=float)
        tip = np.array([float(needle.tip_x), float(needle.tip_y)], dtype=float)
        vector = tip - center
        vector_length = float(np.linalg.norm(vector))
        if vector_length <= 1e-6:
            # 理论上筛选指针时已排除这种情况；这里兜底避免除零。
            return STATUS_UNKNOWN, 0.0, {}, None, sample_radius

        # 由圆心指向指针尖端的单位方向向量。表盘整体旋转时，
        # 该方向和颜色区域会一起变化，所以分类不依赖图像坐标系。
        direction = vector / vector_length
        sample_point = center + direction * circle.radius * self.config.color_sample_ratio
        sample_center = (int(round(sample_point[0])), int(round(sample_point[1])))

        h, w = sample_mask.shape[:2]
        if not (0 <= sample_center[0] < w and 0 <= sample_center[1] < h):
            # 采样点落出 ROI 时，说明圆检测或指针检测不可靠，直接判为未识别。
            return STATUS_UNKNOWN, 0.0, {}, None, sample_radius

        # 中心采样点仍然画在 0.8R，便于观察；实际统计时会在指针方向上取多个点，
        # 并在左右做轻微偏移，减少旋转、抖动或色块边缘造成的“采样圆落空”。
        side = np.array([-direction[1], direction[0]], dtype=float)
        side_offset = circle.radius * self.config.color_sample_side_offset_ratio
        for ratio in self.config.color_sample_ratios:
            base_point = center + direction * circle.radius * ratio
            for offset in (0.0, -side_offset, side_offset):
                point = base_point + side * offset
                x = int(round(point[0]))
                y = int(round(point[1]))
                if 0 <= x < w and 0 <= y < h:
                    cv2.circle(sample_mask, (x, y), sample_radius, 255, -1)

        scores: dict[str, int] = {}
        for color_name, color_mask in color_masks.items():
            masked = cv2.bitwise_and(color_mask, color_mask, mask=sample_mask)
            scores[color_name] = int(cv2.countNonZero(masked))

        best_color, best_count = max(scores.items(), key=lambda item: item[1])
        total = sum(scores.values())
        confidence = best_count / float(total) if total > 0 else 0.0

        # 三种颜色数量都低于最小阈值时，说明采样点没有落在有效色块上。
        if best_count < self.config.color_min_pixels:
            return STATUS_UNKNOWN, confidence, scores, sample_center, sample_radius

        return (
            COLOR_TO_STATUS.get(best_color, STATUS_UNKNOWN),
            confidence,
            scores,
            sample_center,
            sample_radius,
        )


def _require_opencv() -> None:
    """在真正需要 OpenCV 时检查依赖是否可用。"""

    if _CV_IMPORT_ERROR is not None:
        raise RuntimeError("缺少依赖：请先运行 pip install -r requirements.txt") from _CV_IMPORT_ERROR
