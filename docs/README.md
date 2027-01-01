# 阅读目录

本页为全书完整章节索引；选学习路线见[前言](./前言.md)，项目介绍见[仓库 README](https://github.com/datawhalechina/start-mllm/blob/main/README.md)。

## 入门导航

| 分册 | 入口 | 定位 |
| --- | --- | --- |
| 前言 | [全书导读与选路指南](./前言.md) | 四条学习路线、设备分流与跳读建议 |
| 术语表 | [术语速查](./术语表.md) | 全书高频术语与缩写 |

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
| 扩展阅读 | [按场景选专题、实验地图与论文/源码导读](./扩展阅读.md) |
| Extra-Chapter | [专题目录（Extra01～Extra12）](./Extra-Chapter/README.md) |

## 实战项目与验收（由浅入深）

| 模块 | 入口 | 说明 |
| --- | --- | --- |
| 零依赖热身 | [六张小票跨章实验](./projects/RECEIPT_LAB.md) | 5 分钟纯标准库受控实验，串联对齐、监督位置与逐题评测 |
| 跨章对照 | [从找页到回答](./projects/evidence_lab/README.md) | 复算 20 道文档题、6 对视频、两种检索问法、切块、剪枝与混合缓存 |
| 第九章选读 | [一张小票的专家路由](./projects/moe_serving/README.md) | [启动 InferSSD](./projects/moe_serving/START.md)，复算 [5060 Ti 预读收益](./projects/moe_serving/cuda_lab/README.md)或[离线复算路由和预取](./projects/moe_serving/PREFILL.md) |
| 旗舰项目 | [DocQA 多模态文档问答评测](./projects/docqa_flagship/README.md) | PNG 五路线与 PDF 三路线评测、[8GB 快速启动](./projects/docqa_flagship/QUICKSTART_8GB.md) 与 [16GB 部署与实测](./projects/docqa_flagship/results/rtx5060ti_vllm/README.md) |
| 本地验收清单 | [本地实验验收清单](./projects/OFFLINE_LAB_MANUAL.md) | 离线热身、单卡文档问答、HTTP 压测与 MiniLLaVA 复现包验收核对 |
| 毕业验收模板 | [毕业项目模板与三条验收路线](./projects/CAPSTONE_TEMPLATE.md) | 无 GPU / 单卡 / 模型实现三条路线与项目提交模板 |
| 验证与兼容矩阵 | [全书验证状态与配方兼容矩阵](./VERIFICATION_MATRIX.md) | 正文 / 离线 / API / 单卡 / 多卡五级验证状态与实测口径 |
