# 参与贡献指南（Contributing to Start-MLLM）

感谢你愿意参与共建 `Start-MLLM`！无论你是修正一个错别字、提交一份单卡 GPU 复现报告，还是接手一个独立专题，每一份贡献都会让这份中文多模态大模型教程更扎实。

## 一、最适合社区直接接手的 4 类贡献

| 贡献类型 | 对应目录 | 独立验收命令与预期输出 |
| --- | --- | --- |
| **1. OCR 与文档理解专题** | `docs/projects/docqa_flagship/`、`docs/Extra-Chapter/Extra01-*` | `python -m unittest discover -s docs/projects/docqa_flagship/tests -v`（预期 `OK`）。修改判分或对比逻辑时也运行 `python -m unittest discover -s docs/tests -p test_paired_eval.py -v` |
| **2. 长图切块与多模态 Agent** | `docs/chapter8/app/`、`docs/Extra-Chapter/Extra03-*` | `python -m unittest discover -s docs/chapter8/app -v`（预期 `OK`，无 Pillow 亦通过） |
| **3. Serving 配方与并发压测** | `docs/chapter9/`、`docs/projects/docqa_flagship/benchmark_vllm_load.py` | `python docs/projects/docqa_flagship/benchmark_vllm_load.py --mock --num-requests 6 --concurrency 3`（预期：`errors: 0` 并输出 P50/P95/QPS） |
| **4. 模型训练、多卡与新配方复现** | `docs/chapter11~12/`、`docs/VERIFICATION_MATRIX.md` | `python scripts/release_preflight.py --docqa-smoke`（预期：全部 `PASS`）；提交「复现报告」或「毕业项目投稿」Issue |

## 二、提交 PR 前的本地必跑检查

推荐 Python 3.12（最低兼容 Python 3.10）。GitHub Actions 的纯标准库离线检查覆盖 Ubuntu Python 3.10 与 Windows Python 3.13；涉及 `.py` / `.ipynb` / 依赖文件改动时，独立 `cpu-integration` 任务会在 Ubuntu Python 3.12 上验证 CPU 集成用例。提交前请在仓库根目录运行以下检查：

```bash
python scripts/run_tests.py
python scripts/check_docs.py
git diff --check
```

- **离线测试**：`run_tests.py` 自动发现 `docs/` 下所有 `test_*.py` 目录并汇总退出码；测试使用标准库、本地张量或 SDK 桩，不下载模型权重、不调用外部 API；缺少可选依赖或 Windows 无符号链接权限时，相关子用例会明确跳过。
- **文档检查**：`check_docs.py` 扫描仓库内全部 Markdown 文件，校验本地路径、显式 HTML 锚点与代码围栏；不检查外部网址可用性、浏览器渲染或真实模型运行。
- **CPU 集成（仅代码/Notebook/依赖改动时触发）**：由独立 `cpu-integration` 任务运行。本地可按[第十一章](./docs/chapter11/第十一章%20从零搭建%20ViT、CLIP%20与%20Mini-LLaVA.md#cifar-delivery)安装交付依赖和 `docs/chapter5/code/requirements-api.txt` 后执行 `python scripts/check_cpu_examples.py`（训练、重载、KL 梯度与本机模拟接口测试出现跳过即失败）；Linux 上另跑[两进程分片对照](./docs/chapter12/第十二章%20经典模型复现与多卡分布式训练.md#fsdp-parity)。具体配置见[工作流](./.github/workflows/offline-checks.yml)。
- **完整发版复测（按硬件选择）**：

```bash
# CPU 离线验收（含全部离线单测、文档检查与 DocQA 五路线冒烟）
python scripts/release_preflight.py --docqa-smoke

# NVIDIA GPU 完整验收（额外运行 CUDA 单卡冒烟，无 CUDA 时会拒绝执行）
python scripts/release_preflight.py --docqa-smoke --gpu-smoke --report output/release_preflight.json
```

## 三、编写、实验与 PR 约定

1. **实测与预期分开记录**：性能、显存和准确率数据须注明实测硬件/环境、日期与对应 Commit；未独立实跑的配置请标为 `_待实测_` 或 `🚧 待验`，估算结果须说明计算依据。
2. **新增对照实验的最低验收要求**：提交新实验时请写清——要验证的问题、明确基线与唯一主要改动（对照组保持可比预算）、样本来源及训练/验证/留出划分、指标与分母口径、可复算原始记录，以及典型失败案例与结论适用边界。对照条件不同的结果须分开呈现。
3. **离线测试保持零外网依赖**：`docs/**/test_*.py` 在纯 Python 标准库环境（无 Pillow、无 PyTorch、无网络）下也应能正常通过或显式 `skipUnless`。
4. **跨页锚点使用显式 HTML `id`**：如 `<a id="section-anchor"></a>`，以同时兼容 GitHub 与 Docsify 渲染。
5. **所有 arXiv 论文链接保持可追溯**：新增论文引用时，同步将其 arXiv ID 登记到 `docs/tests/test_arxiv_citations.py` 的 `VERIFIED_ARXIV_IDS` 中，在注释中列出第一作者、题名和核对的版本。评审者按原文抽查一条关键陈述，重名论文需核对完整标题。
6. **聚焦单主题与人工审校责任**：建议一个 PR 聚焦一个可独立验收的主题，大范围新增模块或目录调整请先开 Issue 讨论。允许借助 AI 辅助查资料、写测试或润色文字，但贡献者须亲自通读、理解并验证全部改动，能用自己的话在 PR 描述与评审中说明改动依据与复现结果；不接受未经核验的批量生成或短时密集拆分刷 PR。
