"""Offline gate tests for verified arXiv citations, per-chapter bibliography, and full-tree MD links."""

import importlib.util
from pathlib import Path
import re
import unittest


ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"

CHECKER_SPEC = importlib.util.spec_from_file_location("doc_checks_full", ROOT / "scripts" / "check_docs.py")
CHECKER = importlib.util.module_from_spec(CHECKER_SPEC)
CHECKER_SPEC.loader.exec_module(CHECKER)

# Verified arXiv IDs (4-digit prefix . 4 or 5-digit suffix) allowed across the repository.
VERIFIED_ARXIV_IDS = {
    # Chapter experiments and the 2026 research map. Check titles on the abstract pages.
    "2601.04720", # Qwen3-VL-Embedding and Qwen3-VL-Reranker
    "2602.00288", # TimeBlind
    "2603.09715", # Does the Question Really Matter?
    "2604.27393", # MiniCPM-o 4.5
    "2607.26326", # Seeing or Knowing?
    "2608.24112", # Scalable Question-Centric Text-to-Image Evaluation
    "2609.03438", # Do GUI Agents Know When Not to Act?
    "2610.01908", # Same Reward, Different Skills
    "2612.07578", # Known in Latent, Lost in Decoding
    "2612.16496", # Unlocking Compositional Visual Generation via Reinforcement Learning
    "2612.38367", # Reading More from the Kept Tokens
    "2612.38955", # DocLayout-MM-RAG Bench
    "2612.42791", # HyperPrune
    "2410.13848", # Janus
    "2505.14683", # BAGEL
    # Visual MoE routing, caching and expert computation
    "2401.14361", # MoE-Infinity
    "2605.05899", # VisMMOE
    "2609.38823", # DecoMoE
    # Controlled evaluation, documentation and compositionality
    "1612.00837", # Complementary images in VQA v2
    "1803.09010", # Datasheets for Datasets
    "1810.03993", # Model Cards for Model Reporting
    "2204.03162", # Winoground
    "2306.14610", # SugarCrepe
    "2407.06581", # Vision language models are blind
    # Foundations, math, optimization, systems
    "1301.3781",  # Word2Vec
    "1412.6980",  # Adam
    "1502.01852", # He initialization
    "1508.07909", # BPE
    "1604.06174", # Gradient Checkpointing
    "1608.03983", # SGDR / Cosine Annealing
    "1706.03762", # Transformer
    "1710.03740", # Mixed Precision Training
    "1711.05101", # AdamW
    "1904.09751", # Nucleus Sampling (top-p)
    "1910.02054", # ZeRO
    "1910.07467", # RMSNorm
    "1912.01703", # PyTorch
    "2002.05202", # SwiGLU / GLU variants
    "2005.14165", # GPT-3
    "2104.09864", # RoPE
    "2106.09685", # LoRA
    "2205.14135", # FlashAttention
    "2210.17323", # GPTQ
    "2304.11277", # PyTorch FSDP
    "2305.13245", # GQA
    "2305.14314", # QLoRA
    "2306.00978", # AWQ
    "2307.08691", # FlashAttention-2
    "2309.06180", # PagedAttention / vLLM
    "2312.07104", # SGLang / RadixAttention
    # Vision, alignment, MLLM architectures
    "2010.11929", # ViT
    "2103.00020", # CLIP
    "2111.06377", # MAE
    "2111.15664", # Donut
    "2204.08387", # LayoutLMv3
    "2204.14198", # Flamingo
    "2301.12597", # BLIP-2
    "2303.15343", # SigLIP
    "2304.07193", # DINOv2
    "2304.08485", # LLaVA
    "2307.06304", # NaViT
    "2308.12966", # Qwen-VL
    "2310.03744", # LLaVA-1.5
    "2312.11805", # Gemini 1.0
    "2312.14238", # InternVL
    "2402.14289", # TinyLLaVA
    "2403.06764", # FastV
    "2403.09611", # MM1
    "2404.16821", # InternVL 1.5
    "2405.02246", # Idefics2
    "2405.09818", # Chameleon
    "2406.16860", # Cambrian-1
    "2407.07895", # LLaVA-NeXT-Interleave
    "2408.03326", # LLaVA-OneVision
    "2408.12637", # Idefics3
    "2409.11402", # NVLM
    "2409.12191", # Qwen2-VL
    "2409.18869", # Emu3
    "2410.07073", # Pixtral 12B
    "2412.05271", # InternVL 2.5
    "2412.10302", # DeepSeek-VL2
    "2502.13923", # Qwen2.5-VL
    "2503.01743", # Phi-4-multimodal
    "2503.19786", # Gemma 3
    "2503.20215", # Qwen2.5-Omni
    "2504.10479", # InternVL3
    "2508.18265", # InternVL3.5
    "2511.21631", # Qwen3-VL
    # Audio, Omni, Diffusion & Unified MLLM
    "2006.11239", # DDPM
    "2210.02747", # Flow Matching
    "2210.13438", # EnCodec
    "2211.09800", # Brooks et al., InstructPix2Pix
    "2212.04356", # Whisper
    "2212.09748", # DiT
    "2408.11039", # Transfusion
    # Multimodal RAG, Quantization/Pruning & Safety
    "2004.12832", # ColBERT
    "2210.09461", # ToMe (Token Merging)
    "2211.10438", # SmoothQuant
    "2311.16922", # VCD (Visual Contrastive Decoding)
    "2311.17600", # MM-SafetyBench
    "2407.01449", # ColPali
    # Embodied VLA
    "2307.15818", # RT-2
    "2406.09246", # OpenVLA
    "2410.24164", # pi0
    # Post-training, RL & Agents
    "2210.03629", # ReAct
    "2305.18290", # DPO
    "2312.00849", # RLHF-V
    "2312.08914", # CogAgent
    "2312.10665", # VLFeedback / Silkie
    "2401.10935", # SeeClick
    "2402.01306", # KTO
    "2402.03300", # DeepSeekMath / GRPO
    "2402.11411", # POVID
    "2404.07972", # OSWorld
    "2405.17220", # RLAIF-V
    "2406.11839", # mDPO
    "2410.09421", # VLFeedback revised
    "2501.12948", # DeepSeek-R1
    "2503.06749", # v4, Wenxuan Huang et al., Vision-R1: Incentivizing Reasoning Capability in Multimodal Large Language Models
    # Benchmarks & evaluation toolkits
    "1603.07396", # AI2D
    "1904.08920", # TextVQA
    "2007.00398", # DocVQA
    "2203.10244", # ChartQA
    "2305.07895", # OCRBench
    "2305.10355", # POPE
    "2306.13394", # MME
    "2307.06281", # MMBench
    "2307.16125", # SEED-Bench
    "2310.02255", # MathVista
    "2310.14566", # HallusionBench
    "2311.16502", # MMMU
    "2402.19474", # CRPE
    "2403.20330", # MMStar
    "2404.12390", # BLINK
    "2405.21075", # Video-MME
    "2407.11691", # VLMEvalKit
    "2407.12772", # LMMs-Eval
    "2308.02490", # MM-Vet v1 (already cited in 术语表.md)
    "2408.00765", # MM-Vet v2
    "2409.02813", # MMMU-Pro
}


class ArxivCitationAndDocTests(unittest.TestCase):
    def target_chapters(self) -> list[Path]:
        files = []
        files.extend(sorted((DOCS / "foundation").glob("0[1-9]-*.md")))
        for n in range(1, 13):
            files.extend(sorted((DOCS / f"chapter{n}").glob("*.md")))
        files.extend(sorted((DOCS / "Extra-Chapter").glob("Extra*.md")))
        return files

    def test_every_content_chapter_has_inline_and_end_arxiv_citations(self):
        chapters = self.target_chapters()
        self.assertGreaterEqual(len(chapters), 25)
        bib_heading_re = re.compile(r"^##\s+.*参考文献", re.MULTILINE)
        arxiv_abs_re = re.compile(r"https://arxiv\.org/abs/(\d{4}\.\d{4,5})\b")

        for path in chapters:
            text = path.read_text(encoding="utf-8")
            with self.subTest(chapter=path.relative_to(ROOT).as_posix()):
                match = bib_heading_re.search(text)
                self.assertIsNotNone(match, f"{path.name} missing '## 参考文献' section")
                body = text[:match.start()]
                bib = text[match.start():]
                self.assertTrue(arxiv_abs_re.search(body), f"{path.name} missing inline https://arxiv.org/abs/... citation in body")
                self.assertTrue(arxiv_abs_re.search(bib), f"{path.name} missing https://arxiv.org/abs/... citation in bibliography")

    def test_vision_r1_title_and_author_match_the_cited_work(self):
        # 两篇论文的标题都以 Vision-R1 开头，Huang 的冷启动实验有独立编号。
        for folder in ("chapter4", "Extra-Chapter"):
            pattern = "Extra08-*.md" if folder == "Extra-Chapter" else "*.md"
            path, = (DOCS / folder).glob(pattern)
            text = path.read_text(encoding="utf-8")
            links = re.findall(r"\[Vision-R1[^\]]*\]\(https://arxiv.org/abs/([\d.]+)(?:v\d+)?\)", text)
            self.assertTrue(links)
            self.assertEqual(set(links), {"2503.06749"})
            self.assertIn("Huang 等，2025，[Vision-R1", text)
            if folder == "Extra-Chapter":
                self.assertIn("https://arxiv.org/abs/2503.06749v4)", text)
                self.assertIn("Vision-R1: Incentivizing Reasoning Capability in Multimodal Large Language Models", text)

    def test_all_arxiv_urls_use_verified_ids(self):
        url_re = re.compile(r"https?://arxiv\.org/([^\s)>\"]+)")
        id_re = re.compile(r"^(?:abs|html)/(\d{4}\.\d{4,5})(?:v\d+)?(?:#.*)?$")
        for path in CHECKER.markdown_files(ROOT):
            text = path.read_text(encoding="utf-8")
            for m in url_re.finditer(text):
                raw_tail = m.group(1)
                parsed = id_re.match(raw_tail)
                self.assertIsNotNone(parsed, f"{path}: invalid arXiv URL tail {m.group(0)}")
                arxiv_id = parsed.group(1)
                self.assertIn(arxiv_id, VERIFIED_ARXIV_IDS, f"{path}: unverified arXiv ID {arxiv_id}")

    def test_all_markdown_files_pass_local_link_and_fence_checks(self):
        all_errors = []
        for path in CHECKER.markdown_files(ROOT):
            _, errors = CHECKER.check_file(path, ROOT)
            all_errors.extend(errors)
        self.assertEqual(all_errors, [], "\n".join(all_errors))


if __name__ == "__main__":
    unittest.main()
