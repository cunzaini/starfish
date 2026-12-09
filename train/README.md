# 训练：`eye.pt` 是怎么来的

这个目录里的代码产出了根目录的 `weights/eye.pt`，不是另写的复述版本。

- `train/lfm_octopus/engine.py` 与根目录 `lfm_octopus/engine.py` **逐字节一致**（SHA-256 `d1e1b01460e7546a366c91e7424a08991fbae4b4c46129e25ce03fa7e0b424f0`），所以训练时的前向路径就是服务时的前向路径。改动其中一份就必须同步另一份。
- 产出的 `weights/eye.pt` SHA-256 为 `57378d13dc145c56cd790ede1fbdb1de225e0cf722d98d551b2fa72a5c748861`。

## 目录

```text
train/
├── lfm_octopus/
│   ├── __init__.py
│   ├── engine.py      # 冻结 LFM 的前向 + Eye 定义（与根目录同名文件相同）
│   ├── data.py        # COCO/AMBER 划分、CHAIR 打分、偏好对构造
│   └── pipeline.py    # train_eye：轨迹收集 → 特征 → 偏好训练 → 选 checkpoint → AMBER 测试
├── data/
│   └── train_all_idt.json   # COCO 训练集实例标注，约 5.7 MB
└── requirements.txt
```

## 环境

训练当初在单张 NVIDIA L4 上完成。纯 CPU 不现实：每张训练图要生成 10 条 64 token 的轨迹。

```shell
python -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements.txt
```

上游记录的训练依赖是 `transformers==5.1.0`，而根目录 `requirements.txt`（推理）锁定 `5.2.0`。两者不同，复现训练请用本目录的版本。

AMBER 官方评估还需要 spaCy 模型和 NLTK 语料：

```shell
python -m spacy download en_core_web_lg
python -c "import nltk; [nltk.download(p) for p in ('punkt','punkt_tab','averaged_perceptron_tagger','averaged_perceptron_tagger_eng','wordnet','omw-1.4')]"
```

## 准备数据

`--root` 指向工作目录（下面记作 `run/`，建议放在仓库之外）。需要的文件：

```text
run/inputs/coco/
├── annotations/captions_val2014.json
├── annotations/instances_val2014.json
├── synonyms.txt                # CHAIR 词表
├── val2014.tar                 # 可选；没有就走逐张下载
└── images/                     # 脚本解压/下载到这里
run/inputs/amber/
├── inference.py                # AMBER 官方仓库
├── data/                       # 含 query/query_generative.json 与 annotations.json
└── images.zip
```

然后从本目录执行，把划分固定下来：

```shell
python -m lfm_octopus.data --root ../run
```

这一步写入 `run/manifest.json`、解压 AMBER 测试图、并从 `val2014.tar` 解压或直接下载选中的 COCO 图。训练+验证取 800+150 张 COCO，测试取 200 张 AMBER，种子 1208。

## 训练

```shell
python -m lfm_octopus.pipeline --root ../run --batch-size 16 --epochs 3
```

五步：

1. 每张训练图用 6 个固定动作（No action / AvisC / VCD / M3ID / ICD / MFCD）加 4 条随机逐 token 动作，生成 10 条候选轨迹。
2. 用 COCO 实例标注加 CHAIR 同义词表给轨迹打分，挑出覆盖不少于、且幻觉更少或覆盖更多的那条，构成偏好对。800 张图里 722 张能构造出有效偏好。
3. 冻结 LFM，取每条候选轨迹最后一个 token 的隐状态作为特征。
4. 训练 `Eye`，即 `LayerNorm(1024) → Linear(1024,128) → GELU → Linear(128,6)`；AdamW `lr=2e-4`、batch 32、梯度裁剪 1.0、3 个 epoch；损失是带 0.1 温度缩放的 Bradley-Terry，`-logsigmoid(0.1 * (chosen_logp - rejected_logp))`。
5. 每轮在 150 张 COCO 验证集上跑推理，按 `Cover − CHAIRi` 选最优 checkpoint，存成 `run/eye.pt`。

轨迹、特征和每轮 checkpoint 都按批落盘，中断后重跑会跳过已完成的批次，所以用同一个 `run/` 和相同的 `--batch-size` 续跑即可。

## 本次结果

| epoch | loss | CHAIRi | CHAIRs | Cover |
|---|---|---|---|---|
| 1 | 0.7341 | 6.80 | 16.67 | 52.68 |
| 2 | 0.6252 | 5.90 | 14.67 | 52.45 |
| 3 | 0.5621 | 6.35 | 13.33 | 46.85 |

最优为 epoch 2，对应根目录的 `weights/eye.pt`。AMBER 测试（200 张）上，路由得到的 OCTOPUS 为 CHAIR 8.0 / Cover 41.5 / Hal 29.0 / Cog 0.8，七种配置的完整对照见训练产出的 `results.json`（不入库）。

## 注意

- `run/` 是训练产物，不要提交。根 `.gitignore` 排除了 `results/`，但不包括 `run/`，所以请放在仓库外。
- 主模型 `LiquidAI/LFM2.5-VL-450M` 首次运行会下载，占数 GB。
- 这里只保留复现 `eye.pt` 必需的部分。上游还有 `demo.py`（导出静态页面）以及 Qwen3.5 / SmolVLM2 的对照脚本，与本仓库的实时演示重复或无关，没有收录。
