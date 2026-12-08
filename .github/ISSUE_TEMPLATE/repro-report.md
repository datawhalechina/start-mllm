---
name: 复现报告（Repro Report）
about: 提交你在真实 API、单卡 GPU 或多卡环境下复跑本章或旗舰项目的实测记录
title: "[Repro] 章节/项目名 - 硬件或 API 环境"
labels: reproduction
---

### 复现对象
- 对应章节或项目（如 `旗舰文档问答项目` / `第四章 LoRA` / `第十一章 CIFAR-10`）：
- 仓库 Commit Hash（`git rev-parse --short HEAD`）：
- 复现日期：

### 硬件与软件环境
- 路线类型：☐ 云端 API  ☐ 本地单卡 GPU  ☐ 多卡 GPU
- GPU 型号与显存 / API 提供商：
- 驱动 / CUDA / Python 版本：
- 关键库版本（`torch` / `transformers` / `vllm` / `ms-swift`）：

### 执行命令与实测结果
```bash
# 请粘贴完整复现命令
```

| 指标 / 路线 | 实测值 | 备注（显存峰值 / 错误率 / 异常） |
| --- | --- | --- |
| | | |

### 复现过程中发现的文档/默认参数问题
- （如下载源、显存 OOM 阈值、依赖版本冲突等，方便我们直接修进教程）
