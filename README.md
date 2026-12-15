# 照片晃动 · 单图 3D 视差

Windows 桌面小工具。导入一张照片，设置晃动幅度和循环时长，即可在窗口里预览并导出 MP4。笔记本、人物和远处背景会按各自的深度错开移动，产生类似轻轻横移相机的空间感。完成首次安装后可离线运行。

## 安装

需要 Windows 10 或 11（64 位）、Python 3.12、Git，以及驱动支持 CUDA 12.8、BF16 和 OpenGL 3.3 的 NVIDIA 显卡。已在 RTX 5060 Ti 8 GB 上跑通照片重建、预览和导出。首次安装需要联网，官方权重约 2.81 GB，另需预留 Python、PyTorch 和临时文件的磁盘空间。

在 GitHub 点击「Code → Download ZIP」并解压，或克隆本仓库。进入项目根目录后，在 PowerShell 中依次执行以下步骤。每一步成功后再继续。

### 1. 创建 Python 环境并安装依赖

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -c "import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(); print(torch.cuda.get_device_name(0))"
```

### 2. 获取苹果官方源码和模型

模型用于非商业科研，请先阅读[苹果代码许可](https://github.com/apple/ml-sharp/blob/main/LICENSE)和[苹果模型许可](https://github.com/apple/ml-sharp/blob/main/LICENSE_MODEL)。

```powershell
git clone https://github.com/apple/ml-sharp.git ml-sharp
git -C ml-sharp checkout aed6527499ef91cba3b54c18d49a870f25947190
New-Item -ItemType Directory -Force models | Out-Null
curl.exe -fL --retry 3 --output models/weights.pt.part https://ml-site.cdn-apple.com/models/sharp/sharp_2572gikvuh.pt
if ((Get-FileHash models/weights.pt.part -Algorithm SHA256).Hash -ne '94211A75198C47F61FCA7D739BA08A215418D8D398D48FDDF023BACCC24F073D') { throw '模型校验失败，请重新下载。' }
Move-Item models/weights.pt.part models/weights.pt
```

已有通过相同 SHA-256 校验的权重时，可以直接将它复制为 `models/weights.pt`。项目仅发布小工具源码与说明。模型、第三方源码、测试照片、视频及 3D 场景均由本机准备或生成。

## 使用

1. 双击仓库根目录的 `打开照片晃动.cmd`。
2. 点击「选择照片」，导入 JPG、PNG、WebP 等常见格式。
3. 选择「轻微」「标准」或「明显」的晃动幅度，以及 3、4 或 6 秒的循环时长。默认是标准幅度、4 秒。
4. 点击「生成预览」。完成后窗口会循环播放，可以暂停，也可以调整参数后再次生成。同一张照片调整参数时会复用 3D 重建结果。
5. 点击「保存 MP4」，选择保存位置。导出为 H.264 视频，30 帧/秒，长边 1280 像素，按照片比例计算另一边并取偶数。播放器开启循环后可连续播放。

## 技术方案

| 阶段 | 实现 |
| --- | --- |
| 读取照片 | Pillow 读取照片并应用 EXIF 方向，保留横图或竖图比例。 |
| 单图重建 | Apple SHARP 在 CUDA 上推理。程序将照片缩放至模型输入尺寸，预测高斯的位置、三轴尺度、旋转、颜色和不透明度，再结合相机内参转换到三维坐标并写入临时 PLY。缺少焦距元数据时使用 SHARP 的默认估计。 |
| 相机运动 | 虚拟相机沿水平方向做周期性平移，并叠加很小的垂直变化。用场景中间深度作会聚参考，让近处和远处在画面上产生不同的位移。用少量放大给边缘留出移动空间。 |
| 高斯渲染 | GLFW 创建 OpenGL 上下文，ModernGL 将三维高斯的协方差投影为屏幕上的二维椭圆，用 GPU 按由远到近的顺序混合透明度，最后将线性颜色转回 sRGB。 |
| 预览与导出 | Tkinter 提供界面，推理和渲染放在后台进程。FFmpeg 编码 MP4，OpenCV 解码供窗口循环播放。 |

单张照片只提供原视角看到的信息。晃动幅度越大，遮挡边缘、细发丝和画面边缘越容易出现拉伸或缺口，有这种情况可以选择「轻微」。场景内人物保留原照片的姿势，动感由相机视角变化产生。

### 代码入口

- [PhotoSway/app.py](PhotoSway/app.py) · 界面、后台任务、循环预览与保存
- [PhotoSway/predict.py](PhotoSway/predict.py) · SHARP 推理和 PLY 输出
- [PhotoSway/render.py](PhotoSway/render.py) · 高斯投影、相机轨迹和视频编码

### 常见问题

- **双击没有窗口** · 在项目目录运行 `.\.venv\Scripts\python.exe PhotoSway/app.py` 查看报错。
- **提示 CUDA 不可用** · 确认安装了 CUDA 版 PyTorch，更新显卡驱动后重跑安装步骤中的显卡检查。遇到显存不足时，可以先关闭占用显存的应用。
- **提示缺少模型** · 检查 `ml-sharp/src/sharp/models` 和 `models/weights.pt` 是否都在项目目录内。
- **已经有 SHARP 和模型** · 可以在 PowerShell 中设置 `PHOTOSWAY_SHARP_SRC` 为现有的 `ml-sharp/src` 绝对路径，设置 `PHOTOSWAY_MODEL` 为权重文件的绝对路径，然后从同一窗口启动程序。

参考资料 · [Apple SHARP 官方项目](https://github.com/apple/ml-sharp) · [SHARP 论文](https://arxiv.org/abs/2512.10685) · [官方权重与 SHA-256](https://huggingface.co/apple/Sharp/blob/main/sharp_2572gikvuh.pt)
