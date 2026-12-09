# Starfish · 实时逐 Token 动态路由

基于 **LFM2.5-VL-450M** 的本机 CPU 推理演示。HTML/CSS/JavaScript 负责路由动画，Python 后端运行真实模型和 `eye.pt`，通过 NDJSON 实时发送 token、动作、概率、top-k 与前向次数。

目前只测试了纯 CPU，未测试 CUDA。未来可能引入 WebGPU。

## 涵盖方法

（目前已经实现了前5个）

| 模型名 | 发表 | 官方代码 |
| ------ | ---- | -------- |
| [AvisC](https://aclanthology.org/2025.findings-acl.99/)（Attentional Vision Calibration） | ACL 2025 Findings | [sangminwoo/AvisC](https://github.com/sangminwoo/AvisC) |
| [VCD](https://openaccess.thecvf.com/content/CVPR2024/html/Leng_Mitigating_Object_Hallucinations_in_Large_Vision-Language_Models_through_Visual_Contrastive_CVPR_2024_paper.html)（Visual Contrastive Decoding） | CVPR 2024 Highlight | [DAMO-NLP-SG/VCD](https://github.com/DAMO-NLP-SG/VCD) |
| [M3ID](https://arxiv.org/abs/2403.14003)（Multi-Modal Mutual-Information Decoding） | CVPR 2024 | - |
| [ICD](https://aclanthology.org/2024.findings-acl.937/)（Instruction Contrastive Decoding） | ACL 2024 Findings | [PostMindLab/ICD](https://github.com/PostMindLab/ICD) |
| [MFCD](https://aclanthology.org/2025.emnlp-main.1452/)（Multi-Frequency Contrastive Decoding） | EMNLP 2025 | [liubq-dev/mfcd](https://github.com/liubq-dev/mfcd) |
| [CODE](https://ivy-lvlm.github.io/CODE/)（COuntering DEscription Contrastive Decoding） | NeurIPS 2024 | [IVY-LVLM/CODE](https://github.com/IVY-LVLM/CODE) |
| [SID](https://arxiv.org/abs/2408.02032)（Self-Introspective Decoding） | ICLR 2025 | [huofushuo/SID](https://github.com/huofushuo/SID) |
| [DAMRO](https://aclanthology.org/2024.emnlp-main.439/)（Dive into the Attention Mechanism of LVLM to Reduce Object Hallucination） | EMNLP 2024 | [coder-gx/DAMRO](https://github.com/coder-gx/DAMRO) |
| [AGLA](https://sg-vilab.github.io/publication/an2024agla/)（Assembly of Global and Local Attention） | CVPR 2025 | [Lackel/AGLA](https://github.com/Lackel/AGLA) |
| [HALC](https://proceedings.mlr.press/v235/chen24bi.html)（Adaptive Focal-Contrast Decoding） | ICML 2024 | [BillChan226/HALC](https://github.com/BillChan226/HALC) |

## 文件结构

```text
.
├── index.html                 # 转到实时页面
├── live.html / live.js / live.css
├── styles.css / icons.js / engine.js
├── lfm_octopus/
│   ├── __init__.py
│   └── engine.py              # 随仓库提供的 LFM 解码/Eye 实现
├── train/
│   ├── lfm_octopus/           # 训练包：data.py / pipeline.py / engine.py
│   ├── data/train_all_idt.json # COCO 实例标注，约 5.7 MB
│   └── requirements.txt       # 仅训练需要的依赖
├── weights/eye.pt             # 小型六分类路由器，约 0.54 MB
├── server/
│   ├── server.py / live_engine.py
│   ├── start.cmd
│   └── test_*.py / test_live_ui.cjs
├── requirements.txt
└──  .gitignore
```

**主模型权重、实验结果、截图、日志与缓存未打包。**训练代码与 COCO 实例标注已随 `train/` 提供，其余数据需自行下载。

## 安装

建议 Python 3.11–3.13；本机验证环境为 Python 3.13、PyTorch 2.8.0+cpu、Transformers 5.2.0。

```shell
python -m venv .venv
```

激活环境：Windows 命令提示符用 `.venv\Scripts\activate.bat`；Linux/macOS 用 `source .venv/bin/activate`。

先安装 CPU 版 PyTorch，再安装其余依赖：

```shell
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

## 启动

在仓库根目录执行：

```shell
python server/server.py
```

默认从 Hugging Face 加载 `LiquidAI/LFM2.5-VL-450M`。首次运行需要网络、主模型下载和缓存空间；之后可使用缓存。

也可以指定本地 **Transformers 模型目录**（包含 `config.json`、`model.safetensors` 和 tokenizer/processor 文件；不是 GGUF）：

```shell
python server/server.py --model "C:\models\LFM2.5-VL-450M"
```

Windows 也可双击 `server/start.cmd`，或向它传入相同参数。等待状态变为“就绪 · cpu”，打开：

**http://127.0.0.1:8765/**

然后上传图片、选择动作并开始生成。更新程序后需重启后端、刷新页面。

仅上传代码到 GitHub 或 GitHub Pages **不会自动提供模型推理**；仍需运行 Python 后端。服务默认只监听本机，不建议直接暴露公网。

## 路由器

当前 Eye 是 `LayerNorm(1024) → Linear(1024,128) → GELU → Linear(128,6)`，读取主模型当前最后位置的隐藏状态。

**和octopus论文中的CLS可学习路由器不同**。

### AMBER 200 张测试结果

七种配置在同一批生成式图片上用官方脚本评分，表中数值均为百分比。[AMBER 官方评分脚本](https://github.com/junyangwang0410/AMBER/blob/master/inference.py)

| 方法     | CHAIR ↓  | Cover ↑  | Hal ↓   | Cog ↓ |
| -------- | -------- | -------- | ------- | ----- |
| 原始 LFM | 6.2      | 41.9     | 24.0    | 0.5   |
| VCD      | 7.3      | 43.3     | 26.5    | 0.6   |
| M3ID     | 7.7      | 44.1     | 27.0    | 1.0   |
| AvisC    | 10.7     | 45.0     | 35.5    | 1.3   |
| ICD      | 8.1      | 34.9     | 23.0    | 1.2   |
| MFCD     | 7.5      | 42.7     | 26.5    | 0.9   |
|路由器| **8.0**  | **41.5** | **29.0** | **0.8** |

## 训练

流程：800 张 COCO 训练图各生成 10 条候选轨迹（6 个固定动作 + 4 条随机逐 token 动作），用 COCO 实例标注与 CHAIR 同义词表挑出覆盖更多真实对象、幻觉更少的偏好对（722 张有效）；冻结 LFM 后，在轨迹末位隐状态上训练 MLP `Eye`，损失为带 0.1 温度缩放的 Bradley-Terry，AdamW `lr=2e-4`、batch 32、3 个 epoch；每轮在 150 张 COCO 验证集上按 `Cover − CHAIRi` 选 checkpoint（本次为第 2 个 epoch），最后在 AMBER 200 张上评估。

训练在单张 NVIDIA L4 上完成。数据准备、依赖和完整命令见 [`train/README.md`](train/README.md)。

