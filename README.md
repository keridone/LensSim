# lens3d_minimal

这是一个三维镜头最小仿真原型，现已加入：

- 自动对焦（扫描 sensor_x，最小化 RMS spot radius）
- PSF 计算（把像面命中点栅格化）
- 灰度成像（把 PSF 作为 CMOS 第一步模糊核）

## 安装

```bash
pip install -r requirements.txt
```

## 运行

```bash
python main.py
```

## 运行后会显示

1. 自动对焦曲线
2. 对焦后的三视图光线图
3. 输入场景 / PSF / 灰度成像结果

## 说明

当前“灰度成像”还是第一步：
- 还没有加入 shot noise / read noise / dark current
- 还没有 Bayer CFA
- 还没有 demosaic

但它已经能表达：

场景 -> 镜头 PSF -> 传感器灰度图

这正是接 CMOS 的第一步。
