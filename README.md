# LensSim

LensSim 是一个 3D 几何光学与 CMOS 成像仿真项目。当前版本支持镜头光线追迹、自动对焦、3D 物体成像、事件相机模拟、网页端 3D 场景预览，以及二维自动对焦过程回放。

## 运行环境

推荐使用已有 conda 环境 `lenssim`：

```powershell
C:\Users\Admin\anaconda3\envs\lenssim\python.exe
```

安装依赖：

```powershell
pip install -r requirements.txt
```

当前主要依赖较少，核心计算使用 `numpy`，图像输出使用 `matplotlib`，网页端由项目内置的 Python HTTP 服务提供。

## 快速开始

运行一次仿真：

```powershell
C:\Users\Admin\anaconda3\envs\lenssim\python.exe D:\LensSim\main.py
```

指定镜头模式运行：

```powershell
C:\Users\Admin\anaconda3\envs\lenssim\python.exe D:\LensSim\main.py --lens-mode double_gauss
```

启动网页端：

```powershell
C:\Users\Admin\anaconda3\envs\lenssim\python.exe D:\LensSim\web_server.py
```

打开：

- 3D 工作台：http://127.0.0.1:8765
- 二维自动对焦页：http://127.0.0.1:8765/focus

## 当前主要功能

- 3D 球面折射光线追迹
- 自动对焦，扫描像面位置并最小化 RMS spot radius
- 可切换镜头模式：双凸演示镜头、双高斯演示镜头
- OBJ 模型加载，模型点采样参与真实光线追迹成像
- 传感器完整成像图生成
- 输出数据文件，包括 CSV、NPZ 和 JSON summary
- 网页端 3D 场景预览：物体、镜头、CMOS、摄像机模型和真实光线路径
- 键盘方向键移动物体，并实时重新光追生成 CMOS 图像
- 事件相机模拟，包括事件流、事件分布和渐暗点显示
- 二维自动对焦回放：镜头组移动、光线路径、成像清晰度变化和最佳对焦标记

## 镜头模式

镜头构造位于 `lens3d/system.py`。

可用模式：

| 模式 | 名称 | 说明 |
|---|---|---|
| `biconvex` | `BiconvexDemo3D` | 原始双凸演示镜头，默认模式 |
| `double_gauss` | `DoubleGaussDemo3D` | 当前新增的双高斯结构演示镜头 |

网页端顶部“镜头”下拉框会决定下一次点击“运行程序”时使用的镜头模式。已有 run 会读取各自 `simulation_summary.json` 中记录的 `lens_mode` 来重建场景。

## 当前双高斯镜头处方

单位为 mm。折射率：空气 `1.0000`，crown `1.5168`，flint `1.6200`。

| 面 | x 顶点 | 曲率半径 R | 口径半径 | 左侧 n | 右侧 n | 标签 |
|---|---:|---:|---:|---:|---:|---|
| 1 | 0.0 | +80.0 | 15.0 | 1.0000 | 1.5168 | `dg_front_positive_1` |
| 2 | 3.0 | -80.0 | 15.0 | 1.5168 | 1.0000 | `dg_front_positive_2` |
| 3 | 5.0 | -120.0 | 13.0 | 1.0000 | 1.6200 | `dg_front_negative_1` |
| 4 | 8.0 | -240.0 | 13.0 | 1.6200 | 1.0000 | `dg_front_negative_2` |
| 5 | 16.0 | +240.0 | 13.0 | 1.0000 | 1.6200 | `dg_rear_negative_1` |
| 6 | 19.0 | +120.0 | 13.0 | 1.6200 | 1.0000 | `dg_rear_negative_2` |
| 7 | 21.0 | +80.0 | 15.0 | 1.0000 | 1.5168 | `dg_rear_positive_1` |
| 8 | 24.0 | -80.0 | 15.0 | 1.5168 | 1.0000 | `dg_rear_positive_2` |

其他参数：

| 元件 | x 位置 | 参数 |
|---|---:|---|
| 光阑 | 12.0 | 半径 `7.0 mm` |
| 默认 CMOS | 82.0 | 半宽 `18.0 mm`，半高 `18.0 mm` |
| 典型自动对焦 CMOS | 约 84.541 | 当前双高斯 run 的最佳焦平面 |

## 主程序输出

每次运行 `main.py` 会在 `outputs` 下生成一个目录，例如：

```text
outputs/run_YYYYMMDD_HHMMSS
```

主要输出：

| 文件 | 说明 |
|---|---|
| `simulation_summary.json` | 本次模拟参数、结果统计、镜头模式、对焦信息 |
| `simulation_data.npz` | 数组数据，包括物体点、传感器命中、事件相机帧等 |
| `focus_curve.csv` | 自动对焦扫描曲线，包含 sensor x、RMS、命中数 |
| `sensor_hits_yz.csv` | 单点 PSF 追迹命中坐标 |
| `object_points.csv` | 物体采样点 |
| `object_sensor_hits.csv` | 物体成像命中坐标和权重 |
| `event_stream.csv` | 事件相机事件流 |
| `focus_curve.png` | 自动对焦曲线图 |
| `ray_trace_three_views.png` | 三视图光线追迹图 |
| `object_sensor_full_frame.png` | 传感器完整成像图 |
| `object_sensor_image.png` | 物体平面与传感器成像对照图 |
| `event_camera_summary.png` | 事件相机统计图 |
| `event_video_strip.png` | 事件相机输入帧序列 |

## 网页端 3D 工作台

启动 `web_server.py` 后访问：

```text
http://127.0.0.1:8765
```

3D 工作台包含：

- 左侧 run 列表和结果指标
- 中间 3D 场景，显示物体、镜头、CMOS、摄像机和光线路径
- 右侧传感器实时成像/事件相机视图
- 下方生成图片图库，点击图片可放大查看
- 加载 OBJ 模型按钮
- 运行程序按钮
- 镜头模式切换下拉框
- 二维对焦页面入口

交互：

- 鼠标左键拖动：旋转视角
- 鼠标右键拖动：平移视角
- 鼠标滚轮：前后移动视角
- 方向键：移动物体并实时重新追迹成像
- `Shift + 方向键`：更大步长移动物体

## 二维自动对焦页

访问：

```text
http://127.0.0.1:8765/focus
```

该页面用于从二维 X-Y 截面理解自动对焦过程：

- CMOS 固定在最佳像面附近
- 镜头组沿 x 轴移动
- 左侧 canvas 展示物点、镜头、光阑、CMOS 和真实折射光线段
- 右侧展示当前帧传感器成像
- 下方时间轴展示对焦步进
- 时间轴颜色越深表示相对清晰度越高
- 自动标记“最佳对焦”帧

交互：

- 播放按钮：自动播放对焦过程
- 滑条：手动选择帧
- 左右方向键：上一帧/下一帧

## 关于清晰度和对焦

当前自动对焦默认以中心物点的 RMS spot radius 最小为目标。对于有明显前后深度的 3D 物体，单一 CMOS 平面无法同时让所有深度都清晰，因此可能出现“中心点对焦正确，但整体物体仍有部分模糊”的情况。

可改进方向：

- 增加“整体物体综合清晰度”对焦目标
- 增加“景深优先”模式，减小光阑半径
- 在网页端暴露光阑、物距、镜头位移范围等参数
- 为双高斯处方加入更真实的玻璃材料、厚度和优化目标

## 目录结构

```text
LensSim
├── lens3d/          # 几何、光线、折射、采样、成像、事件相机等核心代码
├── models/          # OBJ 模型和当前 active_model.obj
├── outputs/         # 每次仿真生成的图片和数据
├── web/             # 网页前端
│   ├── index.html   # 3D 工作台
│   ├── app.js
│   ├── focus.html   # 二维自动对焦页
│   ├── focus.js
│   └── styles.css
├── main.py          # 主仿真入口
├── web_server.py    # 本地网页服务器和 API
└── requirements.txt
```

## 常用命令

运行双凸镜头：

```powershell
C:\Users\Admin\anaconda3\envs\lenssim\python.exe D:\LensSim\main.py --lens-mode biconvex
```

运行双高斯镜头：

```powershell
C:\Users\Admin\anaconda3\envs\lenssim\python.exe D:\LensSim\main.py --lens-mode double_gauss
```

启动网页：

```powershell
C:\Users\Admin\anaconda3\envs\lenssim\python.exe D:\LensSim\web_server.py
```

检查 Python 文件：

```powershell
C:\Users\Admin\anaconda3\envs\lenssim\python.exe -m py_compile D:\LensSim\main.py D:\LensSim\web_server.py
```

检查前端脚本：

```powershell
node --check D:\LensSim\web\app.js
node --check D:\LensSim\web\focus.js
```
