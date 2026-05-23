# AGENTS.md

## 1. 项目背景

本项目用于完成“2026年中国高校智能机器人创意大赛 足式机器人挑战赛专项赛（预选赛）”中的视觉识别与 ROS 相关任务。

当前重点完成第一部分：表计识别与颜色识别。

第一部分包括两个任务：

1. 表计识别
   - 根据摄像头输入，实时识别圆形仪表盘状态。
   - 仪表盘状态包括：
     - 指针指向红色区域：偏高
     - 指针指向黄色区域：偏低
     - 指针指向绿色区域：正常
   - 要求在图像中标记识别结果。
   - 要求终端输出中文识别结果。
   - 相机距离表计至少 20cm。
   - 至少识别 3 个仪表盘，每个仪表盘展示时需要旋转 2 次。

2. 颜色识别
   - 根据给定图片，识别图片中物块的颜色和形状。
   - 颜色只包括 RGB 三原色：
     - 红色
     - 绿色
     - 蓝色
   - 形状包括：
     - 长方体
     - 圆盘
     - 小球
     - 正方体
     - 圆柱
   - 要求标记每个物块轮廓。
   - 要求终端输出颜色数量和形状数量。

本项目优先使用 Python + OpenCV 完成视觉识别任务。

当前表计识别流程中的指针检测、颜色分割、颜色采样、状态判断、连续帧投票等逻辑已经基本跑通。本次只允许新增 YOLOv8 仪表盘检测功能，用于获得更准确的仪表盘 ROI 裁剪区域。除 ROI 定位与裁剪入口外，不要重写或大幅改变已有传统 CV 识别逻辑。

---

## 2. 总体开发原则

请严格遵守以下原则：

1. 代码必须可运行，不要只写伪代码。
2. 本次修改目标是“在已有流程前面增加 YOLOv8 仪表盘定位”，不是重构整个表计识别算法。
3. YOLOv8 只负责检测仪表盘位置，输出 bbox，用于后续 ROI 裁剪。
4. YOLOv8 不负责判断仪表盘状态，不要训练或使用状态分类模型。
5. 已有的指针检测、HSV 颜色分割、颜色采样、状态判断、连续帧投票逻辑不要随意改变。
6. 每个功能应尽量模块化，避免所有逻辑堆在一个函数中。
7. 所有终端输出必须使用中文。
8. 图像窗口中的英文标注可以接受，但优先使用中文标注。
9. 代码中应包含必要注释，说明关键图像处理步骤。
10. 不要写与比赛任务无关的复杂功能。
11. 不要擅自改变项目目录结构。
12. 在用户明确说明的情况下，可以删除已有代码，但是要说清楚哪些代码被删除。
13. 修改已有代码时，应尽量保持原有接口不变。
14. 如果已有函数已经实现了指针识别和状态判断，优先复用该函数，只把它的输入图像从“原始图像/旧 ROI”替换为“YOLO 裁剪后的 ROI”。

---

## 3. 推荐项目结构

请按照以下结构组织代码。

```text
robot_preselection/
├── AGENTS.md
├── README.md
├── requirements.txt
├── model/
│   └── best.pt
├── src/
│   ├── meter_recognition/
│   │   ├── __init__.py
│   │   ├── main.py
│   │   ├── detector.py
│   │   ├── geometry.py
│   │   └── config.py
│   └── color_shape_recognition/
│       ├── __init__.py
│       ├── main.py
│       ├── detector.py
│       └── config.py
└── scripts/
    ├── run_meter_camera.py
    └── run_color_shape.py
```

说明：

1. `models/best.pt` 用于存放已经训练好的 YOLOv8 仪表盘检测模型。
2. `src/meter_recognition/config.py` 用于统一配置模型路径、置信度阈值、ROI 外扩比例等参数。
3. `src/meter_recognition/detector.py` 中新增 YOLOv8 检测与 ROI 裁剪函数。
4. `src/meter_recognition/main.py` 中只做最小必要改动：在原有处理流程前调用 YOLOv8 ROI 获取函数。
5. 不要因为新增 YOLOv8 就重写颜色识别任务目录。

---

## 4. 表计识别任务要求

### 4.1 输入方式

表计识别程序只保留摄像头实时识别。

### 4.2 本次修改后的基本处理流程

本次只把原流程中的“定位仪表盘圆形区域 / 提取 ROI”替换或增强为 YOLOv8 检测 ROI。

```text
读取摄像头图像
  ↓
使用 YOLOv8 检测仪表盘 bbox
  ↓
对 bbox 进行置信度筛选、边界保护和适当外扩
  ↓
裁剪仪表盘 ROI
  ↓
把 YOLO 裁剪得到的 ROI 送入已有传统 CV 流程
  ↓
沿用原来的 ROI 内处理逻辑：
  ├─ 灰度化、滤波
  ├─ HSV 转换
  ├─ 红、黄、绿颜色分割
  ├─ Canny 边缘检测
  ├─ HoughLinesP 检测指针候选线段
  ├─ 筛选经过圆心附近的最长线段
  ├─ 确定远离圆心的一端作为指针尖端
  ├─ 计算圆心到指针尖端的方向向量
  ├─ 沿方向向外延伸到 0.75～0.85 倍半径处
  ├─ 在延伸点附近建立采样圆
  └─ 统计采样圆内红、黄、绿像素数量
  ↓
沿用原来的颜色投票判断当前帧状态
  ├─ 红色最多：偏高
  ├─ 黄色最多：偏低
  ├─ 绿色最多：正常
  └─ 有效颜色过少：未识别
  ↓
沿用原来的连续 N 帧投票
  ↓
输出最终状态
  ↓
图像中标记结果，终端中文输出
```

禁止把已有流程改成“YOLOv8 直接输出状态”。

---

## 5. YOLOv8 仪表盘检测新增要求

### 5.1 模型路径

将训练好的模型放在：

```text
models/best.pt
```

在 `config.py` 中使用相对项目根目录的方式配置路径，禁止写死个人电脑绝对路径，例如 `D:/.../best.pt`。


### 5.2 依赖要求

如果项目当前 `requirements.txt` 没有 `ultralytics`，请新增：

```text
ultralytics
```

不要额外引入与本任务无关的深度学习框架封装。

### 5.3 YOLOv8 的职责边界

YOLOv8 只做一件事：

```text
输入：摄像头原始帧 frame
输出：仪表盘 bbox = (x1, y1, x2, y2, conf)
```

YOLOv8 不负责：

```text
1. 不判断偏高、偏低、正常、未识别；
2. 不替代已有 HSV 颜色分割；
3. 不替代已有指针检测；
4. 不替代已有颜色采样；
5. 不替代已有连续帧投票。
```

---

## 6. ROI 裁剪新增要求

### 6.1 检测框筛选

如果 YOLOv8 检测到多个仪表盘，优先使用以下策略之一：

1. 如果比赛画面中一次只展示一个仪表盘，选择置信度最高的 bbox。
2. 如果可能同时出现多个仪表盘，保留所有 bbox，并分别裁剪 ROI 送入已有识别逻辑。
3. 如果现有代码暂时只支持单个 ROI，先选择置信度最高且面积合理的 bbox。

默认最低置信度：

```text
YOLO_CONF_THRES = 0.50
```

如果没有检测到仪表盘，应输出中文提示：

```text
未检测到仪表盘
```

并且不要让程序崩溃。

### 6.2 bbox 外扩

YOLO 检测框通常可能只贴近仪表盘外边缘，为避免裁剪掉表盘边框、颜色区域或指针尖端，需要对 bbox 做适当外扩。

推荐外扩比例：

```text
YOLO_ROI_EXPAND_RATIO = 0.05 ～ 0.10
```

外扩公式示例：

```text
w = x2 - x1
h = y2 - y1
expand_x = w * YOLO_ROI_EXPAND_RATIO
expand_y = h * YOLO_ROI_EXPAND_RATIO

new_x1 = x1 - expand_x
new_y1 = y1 - expand_y
new_x2 = x2 + expand_x
new_y2 = y2 + expand_y
```

外扩后必须做图像边界保护：

```text
new_x1 >= 0
new_y1 >= 0
new_x2 <= frame_width - 1
new_y2 <= frame_height - 1
```

### 6.3 ROI 有效性检查

裁剪 ROI 后需要检查：

```text
1. ROI 不能为空；
2. ROI 宽度和高度不能过小；
3. bbox 坐标不能越界；
4. bbox 面积不能异常小。
```

如果 ROI 无效，输出中文提示：

```text
仪表盘 ROI 无效
```

然后跳过当前帧，不要中断程序。

### 6.4 ROI 坐标与原图坐标映射

已有传统 CV 流程在 ROI 内得到的点、线、圆心坐标通常是 ROI 局部坐标。

如果需要在原始 frame 上画图，必须把 ROI 坐标转换回原图坐标：

```text
global_x = roi_x + x1
global_y = roi_y + y1
```

其中 `(x1, y1)` 是 ROI 左上角在原图中的坐标。

---

## 7. 需要新增或修改的函数建议

### 7.1 config.py

建议新增配置项：

```python
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
YOLO_MODEL_PATH = PROJECT_ROOT / "models" / "meter" / "best.pt"
YOLO_CONF_THRES = 0.50
YOLO_ROI_EXPAND_RATIO = 0.08
MIN_ROI_WIDTH = 80
MIN_ROI_HEIGHT = 80
```

### 7.2 detector.py

建议新增函数或方法。

```python
def load_yolo_model(model_path):
    """
    加载 YOLOv8 仪表盘检测模型。
    只在程序启动时加载一次，不要每帧重复加载。
    """
```

```python
def detect_meter_bbox(frame, model, conf_thres=0.5):
    """
    使用 YOLOv8 检测仪表盘位置。

    输入：
        frame: 摄像头原始图像
        model: 已加载的 YOLOv8 模型
        conf_thres: 置信度阈值

    输出：
        bbox: (x1, y1, x2, y2, conf)
        如果没有检测到，返回 None。
    """
```

```python
def expand_and_clip_bbox(bbox, frame_shape, expand_ratio=0.08):
    """
    对 YOLO 检测框进行外扩，并限制在图像边界内。

    输入：
        bbox: (x1, y1, x2, y2, conf)
        frame_shape: frame.shape
        expand_ratio: 外扩比例

    输出：
        clipped_bbox: (x1, y1, x2, y2, conf)
    """
```

```python
def crop_meter_roi(frame, bbox):
    """
    根据 bbox 从原图中裁剪仪表盘 ROI。

    输出：
        roi: 仪表盘 ROI 图像
        offset: ROI 左上角在原图中的坐标 (x1, y1)
    """
```

### 7.3 main.py

主循环只做最小改动。

推荐流程：

```python
# 程序启动时加载一次 YOLO 模型
model = load_yolo_model(YOLO_MODEL_PATH)

while True:
    ret, frame = cap.read()
    if not ret:
        print("摄像头读取失败")
        continue

    # 新增：YOLOv8 检测仪表盘 bbox
    bbox = detect_meter_bbox(frame, model, YOLO_CONF_THRES)
    if bbox is None:
        print("未检测到仪表盘")
        # 可以显示原图，但不要进入后续 ROI 识别流程
        continue

    bbox = expand_and_clip_bbox(bbox, frame.shape, YOLO_ROI_EXPAND_RATIO)
    roi, offset = crop_meter_roi(frame, bbox)

    if roi is None:
        print("仪表盘 ROI 无效")
        continue

    # 关键要求：这里调用已有传统 CV 识别逻辑
    # 不要重写指针检测、颜色采样和状态判断算法
    status, roi_debug = recognize_meter_status_from_roi(roi)

    # 如需在原图绘制结果，把 ROI 坐标映射回原图坐标
    # 然后画 bbox、状态文字等
```

注意：上面的 `recognize_meter_status_from_roi(roi)` 代表项目中已有的 ROI 内识别函数。实际修改时请使用现有项目中的函数名，不要强行新建一套重复逻辑。

---

## 8. 原有传统 CV 逻辑保持不变

以下内容属于已经跑通的核心识别逻辑，本次不要主动重写：

```text
1. ROI 内灰度化、滤波；
2. ROI 内 HSV 颜色分割；
3. red_mask、yellow_mask、green_mask 的阈值逻辑；
4. Canny 边缘检测；
5. HoughLinesP 指针候选线段检测；
6. 经过圆心附近的线段筛选；
7. 远离圆心的一端作为指针尖端；
8. 指针方向向量计算；
9. 沿指针方向 0.75～0.85 倍半径位置采样颜色；
10. 根据采样区域内红、黄、绿像素数量判断状态；
11. 连续多帧投票；
12. 中文终端输出格式。
```

只有当 ROI 裁剪方式改变导致坐标系发生变化时，才允许做必要的坐标偏移适配。

---

## 9. 状态判断要求

状态标签必须继续使用以下中文字符串：

```text
偏高
偏低
正常
未识别
```

终端输出格式统一为：

```text
识别结果：仪表盘状态为正常
识别结果：仪表盘状态为偏高
识别结果：仪表盘状态为偏低
识别结果：仪表盘状态为未识别
```

---

## 10. 禁止事项

### 10.1 禁止用 YOLO 直接判断状态

不要写成：

```text
YOLO 检测到 high 类 → 偏高
YOLO 检测到 low 类 → 偏低
YOLO 检测到 normal 类 → 正常
```

本项目的 `best.pt` 只用于检测仪表盘区域。

### 10.2 禁止大改已有算法

不要因为新增 YOLOv8 就重写：

```text
指针检测算法
颜色分割算法
颜色采样算法
状态投票算法
颜色识别任务代码
项目整体目录结构
```

### 10.3 禁止使用固定角度区间直接判断状态

由于赛题要求参赛选手在展示时旋转圆形仪表盘，因此程序不能依赖指针在图像坐标系中的固定角度区间判断状态。

禁止使用类似：

```text
30°～120° 判断为偏高
120°～220° 判断为正常
220°～330° 判断为偏低
```

角度只允许用于描述指针方向或辅助调试，不能作为最终分类依据。

---

## 11. 图像标注要求

在原始图像或调试窗口中，至少建议标注：

```text
1. YOLOv8 检测到的仪表盘 bbox；
2. 当前识别状态；
3. 原有流程中已经标注的仪表盘圆形轮廓；
4. 原有流程中已经标注的仪表盘中心点；
5. 原有流程中已经标注的指针线段；
6. 原有流程中已经标注的采样点。
```

如果原有标注是在 ROI 窗口中完成，可以保留 ROI 调试窗口；如果需要叠加到原图，请注意 ROI 坐标到原图坐标的转换。

---

## 12. 稳定性要求

代码需要处理以下异常情况：

```text
1. 摄像头打不开；
2. YOLO 模型文件不存在；
3. YOLO 模型加载失败；
4. YOLO 没有检测到仪表盘；
5. YOLO bbox 越界；
6. ROI 裁剪结果为空；
7. ROI 过小；
8. 原有流程未检测到指针；
9. 原有流程颜色采样无效；
10. 检测结果不稳定。
```

遇到异常时，不要让程序直接崩溃，应输出中文提示，例如：

```text
摄像头打开失败
YOLO 模型文件不存在
YOLO 模型加载失败
未检测到仪表盘
仪表盘 ROI 无效
未检测到指针
识别结果：仪表盘状态为未识别
```

---

## 13. 给 Codex 的最终任务描述

请在现有已经跑通的表计识别流程基础上，只新增 YOLOv8 仪表盘检测功能，用于提高 ROI 裁剪准确性。

具体要求：

1. 在 `models/best.pt` 放置 YOLOv8 仪表盘检测模型。
2. 在 `config.py` 中新增模型路径、置信度阈值、ROI 外扩比例等配置。
3. 在 `detector.py` 中新增：
   - YOLO 模型加载函数；
   - YOLO bbox 检测函数；
   - bbox 外扩与边界裁剪函数；
   - ROI 裁剪函数。
4. 在 `main.py` 或现有主流程中，只在原有 ROI 识别逻辑前增加 YOLO 检测与 ROI 裁剪。
5. 将 YOLO 裁剪得到的 ROI 输入到已有传统 CV 识别函数中。
6. 不要重写已有指针识别、颜色分割、颜色采样、状态判断和连续帧投票逻辑。
7. 不要使用 YOLOv8 直接判断偏高、偏低、正常。
8. 不要使用固定角度区间判断状态。
9. 所有异常提示和终端识别结果必须使用中文。
10. 代码必须可运行，并添加必要中文注释。
