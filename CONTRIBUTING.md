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

使用 Python 3.10 或更高版本。所有 PR 都会自动触发 GitHub Actions（覆盖 Ubuntu Python 3.10 与 Windows Python 3.13），提交前请在仓库根目录运行：

```bash
python scripts/run_tests.py
python scripts/check_docs.py
git diff --check
```

- **离线测试**：`run_tests.py` 自动发现 `docs/` 下所有 `test_*.py` 目录并汇总退出码；测试使用标准库、本地张量或 SDK 桩，不下载模型权重、不调用外部 API；缺少可选依赖或 Windows 无符号链接权限时，相关子用例会明确跳过。
- **文档检查**：`check_docs.py` 扫描仓库内全部 Markdown 文件，校验本地路径、显式 HTML 锚点与代码围栏；不检查外部网址可用性、浏览器渲染或真实模型运行。
- **完整发版复测（按硬件选择）**：

```bash
# CPU 离线验收（含全部离线单测、文档检查与 DocQA 五路线冒烟）
python scripts/release_preflight.py --docqa-smoke

# NVIDIA GPU 完整验收（额外运行 CUDA 单卡冒烟，无 CUDA 时会拒绝执行）
python scripts/release_preflight.py --docqa-smoke --gpu-smoke --report output/release_preflight.json
```

## 三、编写与测试约定

1. **绝不伪造实测数据**：未在真实硬件或真实 API 上跑出的显存、速度、准确率必须标为 `_待实测_` 或 `🚧 建设中`，实测记录须附日期、硬件/驱动/库版本与对应 Commit。
2. **离线测试保持零外网依赖**：`docs/**/test_*.py` 在纯 Python 标准库环境（无 Pillow、无 PyTorch、无网络）下也应能正常通过或显式 `skipUnless`。
3. **跨页锚点使用显式 HTML `id`**：如 `<a id="section-anchor"></a>`，以同时兼容 GitHub 与 Docsify 渲染。
4. **所有 arXiv 论文链接保持可追溯**：新增论文引用时，同步将其 arXiv ID 登记到 `docs/tests/test_arxiv_citations.py` 的 `VERIFIED_ARXIV_IDS` 中。
5. **建议单 PR 聚焦一个可独立验收的主题**：同一项工作的代码、测试、实测记录和对应教程可一并提交；若同时涉及多个能够独立合入的方向（例如模型微调、推理部署与音频生成），建议拆分为多个 PR 方便逐项复核。欢迎提交完整实验过程（包括失败案例与未达预期结果），文件较多时在 PR 描述中指明主要阅读入口即可。
