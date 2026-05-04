"""表计识别包。

对外主要暴露 MeterDetector：
- 输入一帧 OpenCV 图像；
- 输出 DetectionResult 和标注后的图像；
- 内部只使用传统 OpenCV 方法，不使用深度学习模型。
"""

from .detector import DetectionResult, GaugeCircle, MeterDetector, NeedleLine

__all__ = [
    "DetectionResult",
    "GaugeCircle",
    "MeterDetector",
    "NeedleLine",
]
