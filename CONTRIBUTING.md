# Contributing to Start-MLLM

**Both Chinese and English are welcome. Please use whichever language you are most comfortable with.**

Thank you for contributing to `Start-MLLM`! Whether you are fixing a typo, sharing a single-GPU reproduction report, or contributing a self-contained lab or topic, every verified improvement makes this open-source multimodal LLM course stronger.

## 1. From Issue to Pull Request

1. **Search first.** Check [existing issues](https://github.com/datawhalechina/start-mllm/issues) and [open pull requests](https://github.com/datawhalechina/start-mllm/pulls) to avoid duplicate work. Documentation fixes and small bug fixes can go straight to a PR. For new modules or large directory changes, open a [Proposal / Enhancement](https://github.com/datawhalechina/start-mllm/issues/new/choose) issue first to align on scope. Questions and reproduction reports also have dedicated issue forms.
2. **Keep scope focused.** Branch from the latest `main`. Each PR should solve one independently reviewable problem—code, corresponding tests, and docs belong together, while unrelated repo-wide formatting or new topics should be submitted separately.
3. **Write a clear title.** Use `type(scope): concise description` (the scope is optional), e.g. `docs(chapter6): clarify accuracy denominator` or `fix(eval): reject empty evaluation datasets`. Avoid generic titles such as "update tutorial".
4. **Complete the [PR template](./.github/PULL_REQUEST_TEMPLATE.md).** Open the PR against upstream `main`, describing the original problem, where reviewers should start, and how you verified the change. Use `Refs #123` to link related discussions, and use `Closes #123` only when merging the PR should automatically close that issue. Leave any unrun check unchecked and explain why.

Example verification note for an evaluation bug fix:

> Previously, a JSONL file containing only blank lines exited with status 0. After this fix, running Chapter 6 `--check-config` reports an empty dataset and exits non-zero, while valid sample datasets still pass preflight with no external API calls.

## 2. Four High-Impact Areas Open for Contribution

| Contribution Area | Target Paths | Independent Verification Command & Expected Result |
| --- | --- | --- |
| **1. OCR & Document Understanding** | `docs/projects/docqa_flagship/`, `docs/Extra-Chapter/Extra01-*` | `python -m unittest discover -s docs/projects/docqa_flagship/tests -v` (expected: `OK`). When modifying scoring or comparison logic, also run `python -m unittest discover -s docs/tests -p test_paired_eval.py -v` |
| **2. Long-Image Tiling & Multimodal Agents** | `docs/chapter8/app/`, `docs/Extra-Chapter/Extra03-*` | `python -m unittest discover -s docs/chapter8/app -v` (expected: `OK`, passes without Pillow as well) |
| **3. Serving Recipes & Concurrency Benchmarks** | `docs/chapter9/`, `docs/projects/docqa_flagship/benchmark_vllm_load.py` | `python docs/projects/docqa_flagship/benchmark_vllm_load.py --mock --num-requests 6 --concurrency 3` (expected: `errors: 0` with P50/P95/QPS summary) |
| **4. Model Training, Multi-GPU & New Recipes** | `docs/chapter11~12/`, `docs/VERIFICATION_MATRIX.md` | `python scripts/release_preflight.py --docqa-smoke` (expected: all `PASS`); submit a Reproduction Report or Capstone Project Submission issue |

## 3. Required Local Checks Before Opening a PR

Python 3.12 is recommended (minimum supported version: Python 3.10). GitHub Actions runs pure-stdlib offline checks on Ubuntu Python 3.10 and Windows Python 3.13; whenever `.py`, `.ipynb`, or dependency files change, a separate `cpu-integration` job runs CPU integration tests on Ubuntu Python 3.12. Run the following checks from the repository root before submitting:

```bash
python scripts/run_tests.py
python scripts/check_docs.py
git diff --check
```

If you have staged changes, also run `git diff --cached --check`. After committing, verify the full branch with `git diff --check origin/main...HEAD` (replace `origin/main` with your synced upstream main ref when working from a fork).

- **Offline unit tests**: `run_tests.py` automatically discovers all `test_*.py` directories under `docs/` and aggregates exit codes. Tests use the Python standard library, local tensors, or SDK stubs—no model downloads and no external API calls. Subtests that require optional dependencies or Windows symlink privileges explicitly skip when unavailable.
- **Documentation check**: `check_docs.py` scans all Markdown files in the repository for valid local links, explicit HTML anchors, and balanced code fences. It does not check external URL availability, live browser rendering, or real model execution.
- **CPU integration (triggered on code, notebook, or dependency changes)**: Runs in the dedicated `cpu-integration` CI job. Locally, install the delivery requirements from [Chapter 11](./docs/chapter11/第十一章%20从零搭建%20ViT、CLIP%20与%20Mini-LLaVA.md#cifar-delivery) plus `docs/chapter5/code/requirements-api.txt`, then run `python scripts/check_cpu_examples.py` (any skipped test fails the check). On Linux, also run the [two-process FSDP2 parity check](./docs/chapter12/第十二章%20经典模型复现与多卡分布式训练.md#fsdp-parity). See the [CI workflow](./.github/workflows/offline-checks.yml) for exact commands.
- **Full release preflight (choose by hardware)**:

```bash
# CPU offline verification (all offline unit tests, docs check, and 5 DocQA dry-run routes)
python scripts/release_preflight.py --docqa-smoke

# Full NVIDIA GPU verification (adds single-GPU CUDA smoke test; refuses to run without CUDA)
python scripts/release_preflight.py --docqa-smoke --gpu-smoke --report output/release_preflight.json
```

## 4. Writing, Experiment, and Review Standards

1. **Separate measured data from estimates**: Throughput, VRAM, and accuracy numbers must record exact hardware/environment, measurement date, and commit hash. Unverified configurations must be marked as `_待实测_` or `🚧 待验`, and estimates must state their calculation assumptions.
2. **Minimum bar for new controlled experiments**: Clearly state the question being tested, the baseline and single primary change (keeping comparable budgets across control groups), dataset source and train/val/held-out splits, metrics and denominators, reproducible raw logs, representative failure cases, and scope boundaries. Present runs with different control conditions separately.
3. **Zero-network offline tests**: All `docs/**/test_*.py` suites must pass or explicitly `skipUnless` in a pure Python standard-library environment (no Pillow, no PyTorch, no network access).
4. **Explicit HTML `id` anchors for cross-page links**: Use explicit `<a id="section-anchor"></a>` anchors so links work consistently on both GitHub and Docsify.
5. **Traceable arXiv citations**: When adding a paper citation, register its arXiv ID in `VERIFIED_ARXIV_IDS` inside `docs/tests/test_arxiv_citations.py`, commenting the first author, full title, and verified version. Reviewers spot-check at least one key claim against the paper, and same-named papers must be verified by full title.
6. **Human review responsibility**: AI tools may assist with research, test drafting, or copy-editing, but contributors must personally read, understand, and verify all changes and be able to explain the rationale and reproduction results in their own words. Unverified AI-generated contributions and artificially fragmented pull requests are not accepted.
