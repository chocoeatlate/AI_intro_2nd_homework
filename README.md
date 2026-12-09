# 人工智能导论第二次实验作业

使用 CycleGAN 和 Stable Diffusion v1.5 进行图生图风格转换。每个模型分别生成莫奈式印象派、梵高式油画和浮世绘木版画，共六张 PNG。通过全图与固定局部对比两种模型的构图、细节与画风表现。

## 目录结构

| 路径 | 内容 |
| --- | --- |
| `inputs/original/` | 实验输入原图 |
| `models/cyclegan/` | 三种画风的预训练生成器 |
| `models/sd15/` | Stable Diffusion v1.5 图生图所需的 FP16 权重、分词器和配置 |
| `configs/` | 提示词、推理参数、来源版本及模型文件 SHA-256 清单 |
| `scripts/` | 输入预处理、两种模型推理、生成对照图及运行入口 |
| `vendor/cyclegan-src/` | CycleGAN 生成器源码及上游许可证 |
| `outputs/` | 六张正式结果图 |
| `figures/` | 全图对照和蝶翅、花朵的局部对照 |
| `requirements.txt` | Python 依赖版本 |

## 复现

准备具有仓库访问权限的 Git、Git LFS 和 Conda。模型文件约 2.7 GiB。推理使用 Python 3.10 和 PyTorch 2.5.1（CUDA 12.1），需配备兼容的 NVIDIA 驱动和显卡。CycleGAN 整图推理在 RTX 4090 上的峰值已分配显存约为 11.5 GiB，运行时请预留显存余量。

在 Linux 终端或 Windows PowerShell 中执行以下命令：

```text
git lfs install
git clone --branch main https://github.com/chocoeatlate/AI_intro_2nd_homework.git
cd AI_intro_2nd_homework
git lfs pull

conda create -p ./env python=3.10 pip -y
conda activate ./env
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
python -m pip check
python scripts/fetch_weights.py --verify-only
python scripts/run_experiment.py --gpu 0
```

模型文件随仓库下载。SHA-256 校验通过后，推理可离线运行。将 `--gpu 0` 中的数字换成要使用的 GPU 编号。运行入口会重新生成 `outputs/` 中的六张图、`figures/` 中的对照图，并在本机 `logs/` 记录耗时和显存。显卡与驱动不同可能影响耗时和输出像素。

## 模型来源

- [CycleGAN 预训练权重](https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix/blob/2a7afba2895d52556dd5dfe07e8555ef657ced6f/scripts/download_cyclegan_model.sh)和[源码许可证](vendor/cyclegan-src/LICENSE)
- [Stable Diffusion v1.5 固定版本](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/tree/451f4fe16113bff5a5d2269ed5ad43b0592e9a14)和[模型许可证](models/sd15/LICENSE)
