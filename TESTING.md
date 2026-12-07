# 开发检查

在仓库根目录运行，使用 Python 3.10 或更高版本：

```bash
python scripts/run_tests.py
python scripts/check_docs.py
```

测试入口会查找 `docs` 下所有 `test_*.py` 所在目录（涵盖基础篇零依赖实验、LoRA/DPO/GRPO、评测与数值/JSON 汇总、多轮 `crop_image` Agent、手写 `MiniViT/MiniCLIP/MiniLLaVA`、变长分桶采样以及 arXiv 引用校验），分别执行 unittest 并汇总退出码。测试使用标准库、本地张量或 SDK 桩，不下载模型权重、不调用外部 API；Windows 无符号链接权限时，相关子用例会明确跳过。

文档检查扫描仓库内全部 Markdown 文件，校验本地目标路径、显式片段 ID 与代码围栏。跨页片段链接应指向显式 HTML `id`，以兼容 GitHub 和 Docsify。它不检查外部网址可用性或浏览器渲染。

上述命令可在 Windows 与 Linux 中执行。真实 GPU 训练、模型兼容性和在线 API 行为需要单独验证。

GitHub Actions 对 PR 和 main 推送运行以上检查，覆盖 Ubuntu / Python 3.10 和 Windows / Python 3.13。
