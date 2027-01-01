# 本地实验验收清单

本页汇总从无 GPU 离线复核到本地单卡实战的可验收节点，用来检查“学完后自己做到了哪一步”。环境安装与详细命令分别维护在对应项目页，本页仅保留跨项目验收标准与 `MiniLLaVA` 复现包解包核验步骤。

**按作品勾选。** 1A 只需下面前两项，再交[边界测试和失败复盘](./WORKED_REPORTS.md#offline-report)。1B 按[毕业模板](./CAPSTONE_TEMPLATE.md)交 API 评测与 Demo。路线 2 选与设备匹配的单卡和服务检查。路线 3 看第二节及[训练报告](./WORKED_REPORTS.md#train-report)。离线五路线冒烟供复查仓库用，可按需运行。

## 一、全链路验收清单

| 验收任务 | 执行入口 | 完成条件 | 验收 |
| --- | --- | --- | :---: |
| 离线基础热身 | [六张小票跨章实验](./RECEIPT_LAB.md#run-cases) | 跑通 `receipt_lab.py` 与离线回放，6 个样本齐全且能解释同分异错 | ⬜ |
| 跨章证据诊断 | [从找页到回答](./evidence_lab/README.md) | 复算归档结果并定位至少一例找错页、漏读或计算失败来源 | ⬜ |
| 离线五路线冒烟 | `python scripts/release_preflight.py --docqa-smoke` | 全量离线单测与文档校验全部 `PASS` | ⬜ |
| 单卡文档问答与 Demo | [8GB 快速启动](./docqa_flagship/QUICKSTART_8GB.md) / [16GB 实测记录](./docqa_flagship/results/rtx5060ti_vllm/README.md) | 完成单页/多页 PDF 问答，或复现 PNG 五路线与 PDF 三路线对照 | ⬜ |
| 本地 HTTP 压测与 Agent | [DocQA HTTP 压测](./docqa_flagship/README.md#http-load) / [第八章 Agent](../chapter8/第八章%20从单模态%20Agent%20到多模态%20Agent.md) | 跑通串行与并发压测并保存 JSONL 与汇总；保存视觉 Agent 轨迹归档 | ⬜ |
| MiniLLaVA 复现包核验 | 见下方第二节 | 解包 SHA-256 校验通过、固定样图推理与清单一致 | ⬜ |

## 二、MiniLLaVA 复现包验收（CPU 即可运行）

训练与 Hugging Face 导出步骤见[第十一章](../chapter11/第十一章%20从零搭建%20ViT、CLIP%20与%20Mini-LLaVA.md)。下表说明打包脚本所需的输入目录；下文命令中的路径为作者实测示例，如果训练或导出时使用了不同的 `--save-dir` / `--export-dir`，请替换为自己的实际目录：

| 参数 | 应提供的内容 |
| --- | --- |
| `--ckpt` | 实际训练保存的 `MiniLLaVA` 检查点目录 |
| `--hf-dir` | `hf_export_minillava.py` 生成的 Hugging Face 导出目录 |
| `--cifar10-dir` | CIFAR-10 数据目录 |

在仓库根目录执行以下跨平台单行命令（Windows PowerShell 与 Linux Shell 通用）：

```bash
# 1. 打包复现包（若尚未生成）
python docs/chapter11/code/package_minillava_release.py --ckpt output/minillava_cifar10_ckpt --hf-dir output/minillava_cifar10_hf_export --cifar10-dir output/cifar10_data --version 1.0.0 --out-zip output/releases/minillava-cifar10-v1.0.0.zip

# 2. 解压到全新的空目录（避免旧文件混入）
python -m zipfile -e output/releases/minillava-cifar10-v1.0.0.zip output/unpack_verify_v1

# 3. 校验包内所有文件的 SHA-256
python -c "import sys; from pathlib import Path; sys.path.insert(0, 'docs/chapter11/code'); import package_minillava_release as p; print(p.verify_sha256_manifest(Path('output/unpack_verify_v1')))"

# 4. 使用随包固定样图执行单图推理（三张样图用于核对预测一致性）
python docs/chapter11/code/infer_minillava.py --ckpt output/unpack_verify_v1/ckpt --image output/unpack_verify_v1/samples/sample_3_airplane.png
```

**验收标准**：

| 验收项目 | 验收依据 |
| --- | --- |
| 包完整性 | 返回值第二项（错误列表）必须为空 `[]`，第一项与当前包 `SHA256SUMS.txt` 文件数一致（例如作者 `v1.0.0` 示例包返回 `(10, [])`）；列表非空表示存在文件缺失或内容不一致 |
| 推理一致性 | 固定样图预测结果与当前包 `manifest.json` 记录一致（作者 `v1.0.0` 示例权重在 `sample_3_airplane.png` 上输出 `pred_token=10 (airplane)`；自训权重若使用不同种子或超参，以自身清单为准） |
| HF 导出一致性 | 在第十一章执行 `hf_export_minillava.py` 导出并重载，确认 `max_diff < 1e-6` 且固定样例的预测结果与导出前一致。作者实测 `max_diff=0.00e+00`。本节 4 步不重复执行导出校验。 |

## 三、下一步：毕业项目

完成以上验收后，带着你的逐题日志与失败复盘进入[毕业项目模板与验收路线](./CAPSTONE_TEMPLATE.md)。

## 导航

- [DocQA 旗舰项目](./docqa_flagship/README.md) | [DocQA 8GB 启动指南](./docqa_flagship/QUICKSTART_8GB.md) | [全书验证矩阵](../VERIFICATION_MATRIX.md)
