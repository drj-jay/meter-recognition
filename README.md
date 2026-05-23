# 2026 高校智能预选赛视觉识别项目

本项目用于完成“2026 年中国高校智能机器人创意大赛 足式机器人挑战赛专项赛（预选赛）”中的视觉识别任务。当前优先完成第一部分的表计识别，最新方案为 **YOLOv8 检测仪表盘 ROI + OpenCV 传统方法识别指针和状态**。

YOLOv8 只负责从摄像头原始画面中检测仪表盘位置并裁剪 ROI，不直接判断“偏高、偏低、正常”。状态判断仍然使用原来的 HSV 颜色分割、Canny、HoughLinesP、指针方向采样和连续帧投票逻辑。

## 当前完成情况

已完成：

- 表计识别摄像头实时程序。
- YOLOv8 仪表盘 bbox 检测与 ROI 裁剪。
- 表盘圆形轮廓、中心点、指针线段、采样点和识别状态标注。
- YOLOv8 ROI 框和置信度标注。
- 终端中文输出。
- HSV 颜色阈值滑动窗口调试脚本。

预留：

- 颜色和形状识别任务的目录、入口和配置文件。

## 项目结构

`AGENTS.md` 中推荐的项目结构如下：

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

当前项目额外包含一个调试脚本：

```text
scripts/debug_meter_color_masks.py
```

该脚本只用于调试红、黄、绿 HSV 阈值，不属于正式识别主流程。

`model/best.pt` 是已经训练好的 YOLOv8 仪表盘检测模型。项目统一使用该路径，不要写死个人电脑上的绝对路径。

## 环境安装

建议在项目根目录执行：

```bash
pip install -r requirements.txt
```

依赖内容：

```text
opencv-python
numpy
ultralytics
```

如果未安装依赖，程序会输出中文提示：

```text
缺少依赖：请先运行 pip install -r requirements.txt
```

## 运行方法

摄像头实时识别：

```bash
python scripts/run_meter_camera.py --camera 0
```

程序启动时会加载：

```text
model/best.pt
```

如果模型文件不存在，会输出：

```text
YOLO 模型文件不存在：...
```

如果有多个摄像头，可以尝试：

```bash
python scripts/run_meter_camera.py --camera 1
```

Ubuntu 22.04 上也可以直接指定 V4L2 设备路径：

```bash
python scripts/run_meter_camera.py --camera /dev/video0
```

HSV 调试脚本同样支持设备路径：

```bash
python scripts/debug_meter_color_masks.py --camera /dev/video0
```

注意：正式识别和 HSV 调试都会调用 OpenCV 窗口显示函数。如果在 Ubuntu Server、SSH 纯终端或没有图形桌面的环境中运行，需要先配置显示环境，或在带桌面的 Ubuntu 22.04 上运行。

实时程序退出方式：

```text
按 q 或 Esc 退出窗口
```

终端输出格式：

```text
识别结果：仪表盘状态为正常
识别结果：仪表盘状态为偏高
识别结果：仪表盘状态为偏低
识别结果：仪表盘状态为未识别
```

## 模块说明

[src/meter_recognition/config.py](src/meter_recognition/config.py)  
集中保存表计识别参数，包括 YOLOv8 模型路径、YOLO 置信度阈值、ROI 外扩比例、HSV 阈值、霍夫圆参数、霍夫直线参数、颜色采样参数和连续帧投票参数。现场调试时优先改这个文件。

[src/meter_recognition/detector.py](src/meter_recognition/detector.py)  
表计识别核心算法。负责加载 YOLOv8 模型、检测仪表盘 bbox、外扩并裁剪 ROI，并在 ROI 内继续执行圆检测、颜色 mask 生成、指针检测、采样圆统计、状态判断和图像标注。

[src/meter_recognition/geometry.py](src/meter_recognition/geometry.py)  
几何工具函数。主要用于计算点到线段距离、线段端点到圆心距离，以及判断候选线段是否像指针。

[src/meter_recognition/main.py](src/meter_recognition/main.py)  
命令行入口逻辑。负责摄像头读取、启动时加载 YOLOv8 模型、终端中文输出、连续帧投票平滑和窗口显示。

[scripts/run_meter_camera.py](scripts/run_meter_camera.py)  
摄像头实时识别入口。

[scripts/debug_meter_color_masks.py](scripts/debug_meter_color_masks.py)  
HSV 阈值滑动窗口调试工具，可把滑动条结果直接保存回 `config.py` 的 `HSV_RANGES`。

## 表计识别技术路线

本项目的表计识别不使用固定角度区间作为最终分类依据。因为比赛展示时需要旋转圆形仪表盘，如果只按图像坐标中的固定角度判断，仪表盘一旋转就容易失效。

当前采用“YOLOv8 ROI 定位 + 指针方向 + 颜色区域采样”的技术路线：

```text
读取摄像头画面
  ↓
YOLOv8 检测仪表盘 bbox
  ↓
bbox 置信度筛选、外扩和边界保护
  ↓
裁剪仪表盘 ROI
  ↓
在 ROI 内灰度化 + 高斯滤波
  ↓
在 ROI 内霍夫圆检测仪表盘外圆
  ↓
短期缓存和平滑圆检测结果
  ↓
在 ROI 内进行 HSV 颜色分割
  ├─ red_mask
  ├─ yellow_mask
  └─ green_mask
  ↓
在 ROI 内进行 Canny 边缘检测
  ↓
HoughLinesP 检测候选直线
  ↓
筛选穿过圆心附近且长度较长的线段
  ↓
取离圆心更远的一端作为指针尖端
  ↓
计算圆心到指针尖端的方向向量
  ↓
沿指针方向在 0.72R、0.80R、0.88R 附近建立采样区域
  ↓
统计采样区域内红、黄、绿 mask 像素数量
  ↓
颜色投票得到当前帧状态
  ↓
连续多帧有效状态投票
  ↓
图像标注 + 终端中文输出
```

状态对应关系：

```text
采样区域红色最多：偏高
采样区域黄色最多：偏低
采样区域绿色最多：正常
有效颜色像素过少：未识别
```

这种方法的核心优势是：YOLOv8 先把复杂背景中的仪表盘定位出来，减少传统 CV 在全图找表盘时受到背景圆形物体和边缘纹理干扰；仪表盘旋转时，指针方向和颜色区域一起旋转，程序沿指针方向去找颜色区域，因此不依赖仪表盘在画面里的绝对角度。

## 关键参数说明

所有关键参数集中在：

```text
src/meter_recognition/config.py
```

颜色阈值：

```python
HSV_RANGES
```

用于生成红、黄、绿三张 mask。不同光照、屏幕、打印纸、摄像头白平衡都会影响 HSV，比赛前必须调试。

YOLOv8 ROI 检测：

```python
YOLO_MODEL_PATH
YOLO_CONF_THRES
YOLO_ROI_EXPAND_RATIO
MIN_ROI_WIDTH
MIN_ROI_HEIGHT
yolo_model_path
yolo_conf_thres
yolo_roi_expand_ratio
min_roi_width
min_roi_height
```

当前模型路径固定为：

```text
model/best.pt
```

常用调整：

- YOLO 检测不到仪表盘：确认 `model/best.pt` 是否存在，再适当降低 `YOLO_CONF_THRES`。
- ROI 裁剪太紧，表盘边缘或颜色区域被裁掉：增大 `YOLO_ROI_EXPAND_RATIO`。
- 背景误检为仪表盘：提高 `YOLO_CONF_THRES`，或补充数据重新训练模型。
- 远距离画面中 ROI 太小：适当降低 `MIN_ROI_WIDTH` 和 `MIN_ROI_HEIGHT`，同时确认模型检测框是否可靠。

ROI 内表盘圆检测：

```python
circle_dp
circle_min_dist_ratio
circle_param1
circle_param2
circle_min_radius_ratio
circle_max_radius_ratio
```

常用调整：

- 检测不到圆：适当降低 `circle_param2`。
- 误检背景圆：适当提高 `circle_param2`，或缩小半径比例范围。
- 表盘在画面中很小：降低 `circle_min_radius_ratio`。
- 表盘很大：提高 `circle_max_radius_ratio`。

圆检测稳定性：

```python
circle_cache_max_misses
circle_smooth_new_weight
circle_reuse_center_ratio
circle_reuse_radius_ratio
```

用于缓解 YOLO ROI 内圆轮廓偶发漏检或轻微跳动。YOLO 负责找仪表盘大致位置，霍夫圆仍用于获得后续指针识别需要的圆心和半径。

指针检测：

```python
canny_low
canny_high
hough_line_threshold
hough_min_line_length_ratio
hough_max_line_gap_ratio
center_distance_ratio
min_tip_distance_ratio
```

常用调整：

- 检测不到指针：降低 `hough_line_threshold`，或降低 `canny_low/canny_high`。
- 刻度线被误认为指针：提高 `hough_min_line_length_ratio`，或降低 `center_distance_ratio`。
- 指针较短：降低 `min_tip_distance_ratio`。

颜色采样：

```python
color_sample_ratio
color_sample_ratios
color_sample_side_offset_ratio
color_sample_radius
color_min_pixels
```

常用调整：

- 采样点落不到颜色区：调整 `color_sample_ratios`，例如改成 `(0.65, 0.75, 0.85)`。
- 色块较窄或抖动明显：增大 `color_sample_radius` 或 `color_sample_side_offset_ratio`。
- 经常输出未识别：降低 `color_min_pixels`，同时检查 HSV mask 是否正确。
- 背景颜色干扰：先调 HSV 阈值，不要一开始就扩大采样半径。

连续帧投票：

```python
smoothing_window
smoothing_min_valid_votes
smoothing_unknown_hold_frames
print_interval_seconds
```

常用调整：

- 输出跳变明显：增大 `smoothing_window` 或 `smoothing_min_valid_votes`。
- 状态切换太慢：减小 `smoothing_window` 或 `smoothing_min_valid_votes`。
- 偶尔未识别导致状态闪烁：增大 `smoothing_unknown_hold_frames`。
- 终端输出太频繁：增大 `print_interval_seconds`。

## HSV 滑动窗口调试方法

运行：

```bash
python scripts/debug_meter_color_masks.py --camera 0
```

如果摄像头画面左右相反：

```bash
python scripts/debug_meter_color_masks.py --camera 0 --mirror
```

窗口说明：

```text
origin        原始摄像头画面
red_mask      红色区域二值图
yellow_mask   黄色区域二值图
green_mask    绿色区域二值图
color_overlay 三种颜色 mask 叠加到原图后的效果
red_1         红色低色相段滑条
red_2         红色高色相段滑条
yellow        黄色滑条
green         绿色滑条
```

按键说明：

```text
p    打印当前 HSV_RANGES
s    保存当前 HSV_RANGES 到 src/meter_recognition/config.py
q    退出
Esc  退出
```

推荐调试步骤：

1. 把真实比赛用的仪表盘放到摄像头前，距离至少 20 cm。
2. 保持比赛录屏时差不多的光照条件。
3. 先调 `red_1` 和 `red_2`，让红色区域在 `red_mask` 中尽量完整，背景尽量少。
4. 再调 `yellow`，让黄色区域完整，避免把白色高光和浅色背景识别进去。
5. 最后调 `green`，让绿色区域完整，避免把环境中的绿色物体识别进去。
6. 观察 `color_overlay`，确认红、黄、绿只覆盖仪表盘目标区域。
7. 按 `s` 保存参数。
8. 重新运行 `run_meter_camera.py` 做正式识别测试。

调 HSV 时不要追求 mask 绝对干净，优先保证指针采样路径附近的红、黄、绿区域稳定可见。

## 表计识别调试流程

建议按下面顺序排查，不要一上来同时改很多参数。

### 1. 摄像头是否正常

运行：

```bash
python scripts/run_meter_camera.py --camera 0
```

如果输出：

```text
摄像头打开失败
```

尝试：

```bash
python scripts/run_meter_camera.py --camera 1
```

也可以把宽高设为 0，使用摄像头默认分辨率：

```bash
python scripts/run_meter_camera.py --camera 0 --width 0 --height 0
```

### 2. YOLO 模型和 ROI 是否正常

正式识别程序启动时会加载 `model/best.pt`。如果输出：

```text
YOLO 模型文件不存在：...
```

请确认模型文件是否位于：

```text
model/best.pt
```

正常检测时，识别窗口中应看到蓝色 YOLO bbox 和置信度文字。

如果没有 YOLO 框：

- 确认 `ultralytics` 已安装。
- 确认摄像头画面中仪表盘清晰可见。
- 适当降低 `YOLO_CONF_THRES`。
- 如果仍然检测不到，需要检查训练数据或重新训练 `best.pt`。

如果 YOLO 框太紧或裁掉表盘边缘：

- 增大 `YOLO_ROI_EXPAND_RATIO`。

如果输出：

```text
仪表盘 ROI 无效
```

优先检查 YOLO 框是否过小、越界或误检背景。

### 3. HSV mask 是否正确

先运行 HSV 调试脚本：

```bash
python scripts/debug_meter_color_masks.py --camera 0
```

如果 red/yellow/green mask 几乎为空，正式识别大概率会输出“未识别”。先调 HSV，不要先改指针参数。

### 4. ROI 内表盘圆是否稳定

正式识别窗口中应看到绿色圆圈和红色圆心。

如果没有圆：

- 降低 `circle_param2`。
- 检查 YOLO ROI 是否裁剪完整。
- 保证表盘边缘不要被遮挡。
- 避免强反光让圆边缘断裂。

如果圆跳动：

- 增大 `circle_cache_max_misses`。
- 减小 `circle_smooth_new_weight`。
- 让表盘尽量占画面主体。

### 5. 指针是否正确

窗口中应看到红色指针线和蓝色指针尖端。

如果没有指针：

- 降低 `hough_line_threshold`。
- 降低 `canny_low/canny_high`。
- 增强指针和表盘背景的对比度。

如果刻度线被当作指针：

- 提高 `hough_min_line_length_ratio`。
- 降低 `center_distance_ratio`，让候选线更严格地经过圆心。
- 确认仪表盘中心附近没有粗黑装饰线干扰。

### 6. 采样点是否落在颜色区

窗口中应看到黄色采样点和青色采样圆。采样区域应该靠近指针指向的红、黄、绿颜色区。

如果采样点太靠中心或太靠外：

- 调整 `color_sample_ratio`。
- 调整 `color_sample_ratios`。

如果旋转时偶尔采不到颜色：

- 增大 `color_sample_radius`。
- 增大 `color_sample_side_offset_ratio`。
- 确认 HSV mask 中目标色块连续。

### 7. 状态是否稳定

如果画面标注和终端输出频繁跳变：

- 增大 `smoothing_window`。
- 增大 `smoothing_min_valid_votes`。
- 检查是否有多个颜色 mask 在采样区域重叠。

如果状态变化太慢：

- 减小 `smoothing_window`。
- 减小 `smoothing_min_valid_votes`。

## 比赛录屏建议

- 相机距离表计至少 20 cm。
- 每次展示时让仪表盘占据画面主体，保证 YOLO 框稳定包住完整表盘。
- 避免背景中出现明显红、黄、绿色干扰物。
- 使用和调 HSV 时相同的光照。
- 展示三个状态：偏高、偏低、正常。
- 每个状态旋转圆形仪表盘 2 次，观察终端中文输出是否持续正确。
- 录屏时同时露出识别窗口和终端输出，窗口中应能看到 YOLO bbox、表盘圆、圆心、指针线和采样点。

## 常见问题

问题：程序一直输出“未识别”。  
优先检查 YOLO 框是否稳定，再检查 HSV mask 是否为空，其次检查指针线是否检测到，最后检查采样点是否落到颜色区。

问题：程序提示“YOLO 模型文件不存在”。  
确认训练好的模型文件放在 `model/best.pt`，不要放到 `models/best.pt`。

问题：程序提示缺少依赖。  
运行 `pip install -r requirements.txt`，其中需要安装 `opencv-python`、`numpy` 和 `ultralytics`。

问题：YOLO 框能检测到，但后续没有绿色圆。  
说明 ROI 已经裁出，但 ROI 内霍夫圆没有稳定定位表盘圆。可尝试增大 `YOLO_ROI_EXPAND_RATIO`，或降低 `circle_param2`。

问题：红色区域识别不全。  
红色在 HSV 中跨越 0 度，需要同时调 `red_1` 和 `red_2`。

问题：黄色容易被白色高光干扰。  
提高黄色的 `S_min`，必要时提高 `V_min` 或收窄 H 范围。

问题：绿色受背景影响明显。  
收窄绿色 H 范围，或提高 `S_min`，并减少背景中的绿色物体。

## 后续开发建议

下一步可以继续实现第二部分颜色和形状识别。建议保持当前模块化方式：

- `config.py` 放颜色阈值、面积阈值、形状分类阈值。
- `detector.py` 放图像处理和识别逻辑。
- `main.py` 放命令行参数、终端中文输出。
- `scripts/run_color_shape.py` 保持为外部运行入口。
