"""表计识别中用到的几何计算工具。

这里的函数不依赖 OpenCV，只负责点和线段等基础计算。
把几何逻辑单独拆出来，后续如果要替换检测算法，也可以复用这些函数。
"""

from __future__ import annotations

import math

Point = tuple[float, float]


def distance(a: Point, b: Point) -> float:
    """计算两个点之间的欧氏距离。"""

    return math.hypot(a[0] - b[0], a[1] - b[1])


def point_segment_distance(point: Point, start: Point, end: Point) -> float:
    """计算一个点到线段的最短距离。

    在指针检测里，候选直线必须穿过表盘圆心附近。
    因此会用这个函数判断“圆心到候选线段”的距离是否足够小。
    """

    sx, sy = start
    ex, ey = end
    px, py = point
    dx = ex - sx
    dy = ey - sy
    length_sq = dx * dx + dy * dy
    if length_sq == 0:
        return distance(point, start)

    t = ((px - sx) * dx + (py - sy) * dy) / length_sq
    t = max(0.0, min(1.0, t))
    projection = (sx + t * dx, sy + t * dy)
    return distance(point, projection)


def farthest_endpoint_from_center(
    start: Point,
    end: Point,
    center: Point,
) -> Point:
    """返回线段两个端点中离圆心更远的点。

    候选指针线段通常一端靠近圆心，另一端靠近刻度/颜色区域。
    离圆心更远的端点会被当作指针尖端，用于确定采样方向。
    """

    return start if distance(start, center) >= distance(end, center) else end
