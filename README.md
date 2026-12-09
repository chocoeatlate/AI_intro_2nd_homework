# 人工智能导论第二次实验作业

输入一张蝴蝶停在红色石蒜上的照片。CycleGAN 和 Stable Diffusion v1.5 图生图分别生成莫奈式印象派、梵高式油画、浮世绘木版画，合计 6 张 4683 × 3255 像素的 PNG。报告用全图和固定局部比较画风、构图和细节保留，并记录单图耗时和峰值显存。

## Git 保存的文件

| 路径 | 内容 |
| --- | --- |
| `inputs/original/picture.jpg` | 未转码的输入原图 |
| `configs/experiment.json`、`configs/weights.sha256` | 输入照片摘要、提示词、风格、推理参数、权重版本和 SHA-256 清单 |
| `scripts/` | 下载与检查权重、预处理、两种模型推理、结果图排版以及运行入口 |
| `vendor/cyclegan-src/` | 实验调用的 CycleGAN 生成器源码及原许可证 |
| `requirements.txt` | 实验的 Python 依赖版本 |
| `outputs/` | 六张正式出图，按 `gan_*.png` 和 `sd_*.png` 命名 |
| `logs/` | 实测的两组计时与参数记录、运行环境和结果校验值 |

## 原图尺寸与模型处理

两种方法都使用同一张 4683 × 3255 像素的 JPEG 原图。解码后仅在左、右、下边界分别补 2 列、3 列和 1 行，使空间尺寸对齐到 4688 × 3256。CycleGAN 一次处理整幅图像。Stable Diffusion 使用 VAE 分块编解码，在 586 × 407 的潜空间画布上按重叠窗口计算并融合每一步的噪声。窗口对应 512 × 512 原图像素，名义重叠量为 128 像素。保存前去除补边，报告图按版面显示。

模型权重下载到 `models/`，运行环境和缓存保存在本机。预处理生成的 `inputs/prepared/`、重新生成的 `figures/` 以及日志和编译临时文件按 `.gitignore` 管理。

## 复现

实验使用 Python 3.10、PyTorch 2.5.1 + CUDA 12.1 和 Diffusers 0.32.2。推理需要兼容 CUDA 12.1 的 NVIDIA GPU 与驱动。原实验运行在学校课题组的一张 RTX 4090 上。复现时应选择显存余量充足的 GPU，CycleGAN 的整图前向是显存占用最高的阶段。以下命令在 Linux 或 Windows PowerShell 中均可用，在项目根目录执行。

```text
git clone --branch main https://github.com/chocoeatlate/AI_intro_2nd_homework.git
cd AI_intro_2nd_homework
conda create -p ./env python=3.10 pip -y
conda activate ./env
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
python -m pip check
python scripts/fetch_weights.py
python scripts/run_experiment.py --gpu 0
```

下载脚本按固定版本获取三套 CycleGAN 权重与 Stable Diffusion 图生图组件，并按 `configs/weights.sha256` 校验。下载或拷贝完成后可运行 `python scripts/fetch_weights.py --verify-only` 离线核验。有网络限制时可在可联网的机器下载后原样复制 `models/`，也可通过 `--sd-endpoint` 指定提供同一版本文件的镜像。

运行入口先核对照片，再依次生成三个 GAN 结果和三个扩散结果，更新 `outputs/`、`logs/` 并在 `figures/` 生成总览及局部图。相同配置用于比较生成现象。跨显卡与驱动的耗时和 PNG 字节可能不同。

## 上游来源

- [CycleGAN 项目与预训练权重](https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix/blob/2a7afba2895d52556dd5dfe07e8555ef657ced6f/scripts/download_cyclegan_model.sh)
- [Stable Diffusion v1.5 固定版本](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/tree/451f4fe16113bff5a5d2269ed5ad43b0592e9a14)
