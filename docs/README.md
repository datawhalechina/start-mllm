# 阅读目录

建议先读[前言](./前言.md)选定自己的学习路线，再按下方顺序进入对应模块；项目介绍与开发检查见[仓库 README](https://github.com/datawhalechina/start-mllm/blob/main/README.md)。

## 入门导航（先选路线，再按需查阅）

| 分册 | 入口 | 定位 |
| --- | --- | --- |
| 前言 | [全书导读与选路指南](./前言.md) | 四条学习路线与前置页分工 |
| 第一次实验 | [六张小票，两个同分的系统](./projects/RECEIPT_LAB.md) | 用标准库手算、生成配对图片和核验逐题记录 |
| 进阶阅读 | [按疑问选书、论文与源码](./READING_GUIDE.md) | 找对应实现、复现论文思路、构造反例 |
| 术语表 | [术语速查](./术语表.md) | 全书高频术语与缩写 |
| 离线评测 | [两份 OCR 归档为什么同分](./projects/docqa_flagship/README.md#ocr-paired-replay) | 一条命令比较同一批题，定位原来答对、现在答错的样例 |

## 基础篇（00～09，只有 Python 基础从这里起步）

| 分册 | 入口 |
| --- | --- |
| 基础篇总览 | [基础篇总览](./foundation/README.md) |
| 第 00 章 | [环境、命令行与 Python 项目基础（含 GPU / API 与依赖总览）](./foundation/00-环境命令行与Python项目基础.md) |
| 第 01 章 | [向量、矩阵与张量基础](./foundation/01-向量矩阵与张量基础.md) |
| 第 02 章 | [NumPy 基础](./foundation/02-NumPy基础.md) |
| 第 03 章 | [PyTorch 张量与自动求导](./foundation/03-PyTorch张量与自动求导.md) |
| 第 04 章 | [神经网络与学习过程](./foundation/04-神经网络与学习过程.md) |
| 第 05 章 | [Embedding 与 Tokenizer](./foundation/05-Embedding与Tokenizer.md) |
| 第 06 章 | [Transformer 与自回归 LLM 基础](./foundation/06-Transformer基础.md) |
| 第 07 章 | [CV 基础与 ViT](./foundation/07-CV基础与ViT.md) |
| 第 08 章 | [CLIP 与图文对齐](./foundation/08-CLIP与图文对齐.md) |
| 第 09 章 | [多模态大模型入口](./foundation/09-多模态大模型入口.md) |

## 理论篇（第 1～4 章）

| 章节 | 入口 |
| --- | --- |
| 第一章 | [多模态大模型概览](./chapter1/第一章%20多模态大模型概览.md) |
| 第二章 | [视觉编码器与跨模态对齐](./chapter2/第二章%20视觉编码器与跨模态对齐.md) |
| 第三章 | [多模态生成架构](./chapter3/第三章%20多模态生成架构.md) |
| 第四章 | [数据、训练与微调](./chapter4/第四章%20数据、训练与微调.md) |

## 实战篇（第 5～10 章）

| 章节 | 入口 |
| --- | --- |
| 第五章 | [动手跑通你的第一个 VLM](./chapter5/第五章%20动手跑通你的第一个%20VLM.md) |
| 第六章 | [评测体系与工程选型](./chapter6/第六章%20评测体系与工程选型.md) |
| 第七章 | [构建一个图像问答 Demo](./chapter7/第七章%20构建一个图像问答%20Demo.md) |
| 第八章 | [从单模态 Agent 到多模态 Agent](./chapter8/第八章%20从单模态%20Agent%20到多模态%20Agent.md) |
| 第九章 | [推理部署与 Serving](./chapter9/第九章%20推理部署与%20Serving.md) |
| 第十章 | [学习路线与开源项目实战建议](./chapter10/第十章%20学习路线与开源项目实战建议.md) |

## 手写模型与复现篇（第 11～12 章）

| 章节 | 入口 |
| --- | --- |
| 第十一章 | [从零搭建 ViT、CLIP 与 Mini-LLaVA](./chapter11/第十一章%20从零搭建%20ViT、CLIP%20与%20Mini-LLaVA.md) |
| 第十二章 | [经典模型复现与多卡分布式训练](./chapter12/第十二章%20经典模型复现与多卡分布式训练.md) |

## 扩展与专题

| 类型 | 入口 |
| --- | --- |
| 扩展阅读 | [按场景选专题与查阅来源](./扩展阅读.md) |
| Extra-Chapter | [专题目录（Extra01～Extra12）](./Extra-Chapter/README.md) |

## 旗舰项目、实验讲义与验证矩阵

| 模块 | 入口 | 说明 |
| --- | --- | --- |
| 旗舰项目总览 | [多模态文档问答五路线评测](./projects/docqa_flagship/README.md) | v1.1.0 + PDF 扩展/冻结留出集、五路线对照与本地 HTTP 压测 |
| 8GB 一页启动 | [DocQA 8GB 单卡快速启动指南](./projects/docqa_flagship/QUICKSTART_8GB.md) | RTX 4060 8GB 环境、预算参数与 Web Demo 一站式复现 |
| 离线实验讲义 | [离线实验讲义（DocQA + MiniLLaVA）](./projects/OFFLINE_LAB_MANUAL.md) | 前置条件、执行步骤、预期输出与验收清单 |
| 毕业验收模板 | [毕业项目模板与三条验收路线](./projects/CAPSTONE_TEMPLATE.md) | 无 GPU / 单卡 / 模型实现三条路线与项目提交模板 |
| 验证与兼容矩阵 | [全书验证状态与配方兼容矩阵](./VERIFICATION_MATRIX.md) | 正文 / 离线 / API / 单卡 / 多卡五级验证状态与实测口径 |
