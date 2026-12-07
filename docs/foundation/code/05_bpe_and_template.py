"""基础篇 05：极简 Byte-Pair Encoding (BPE) 合并过程与多模态 <image> 占位展开。

从仓库根运行：python docs/foundation/code/05_bpe_and_template.py
"""

from __future__ import annotations

from collections import Counter


def train_bpe(words: dict[str, int], num_merges: int):
    """在带词频的词表上运行标准 BPE 合并，返回合并规则序列与当前词表。"""
    vocab = {tuple(list(word) + ["</w>"]): freq for word, freq in words.items()}
    merges: list[tuple[str, str]] = []
    for _ in range(num_merges):
        pair_counts: Counter[tuple[str, str]] = Counter()
        for symbols, freq in vocab.items():
            for a, b in zip(symbols, symbols[1:]):
                pair_counts[(a, b)] += freq
        if not pair_counts:
            break
        best_pair = max(pair_counts, key=lambda p: (pair_counts[p], -ord(p[0][0]), p))
        if pair_counts[best_pair] < 2:
            break
        merges.append(best_pair)
        merged_token = best_pair[0] + best_pair[1]
        next_vocab = {}
        for symbols, freq in vocab.items():
            new_symbols = []
            i = 0
            while i < len(symbols):
                if i < len(symbols) - 1 and (symbols[i], symbols[i + 1]) == best_pair:
                    new_symbols.append(merged_token)
                    i += 2
                else:
                    new_symbols.append(symbols[i])
                    i += 1
            next_vocab[tuple(new_symbols)] = freq
        vocab = next_vocab
    return merges, vocab


def bpe_encode_word(word: str, merges: list[tuple[str, str]]) -> list[str]:
    symbols = list(word) + ["</w>"]
    for a, b in merges:
        merged = a + b
        updated = []
        i = 0
        while i < len(symbols):
            if i < len(symbols) - 1 and symbols[i] == a and symbols[i + 1] == b:
                updated.append(merged)
                i += 2
            else:
                updated.append(symbols[i])
                i += 1
        symbols = updated
    return symbols


def bpe_decode_word(tokens: list[str]) -> str:
    joined = "".join(tokens)
    return joined[:-4] if joined.endswith("</w>") else joined


def expand_image_placeholder(prompt_tokens: list[str], answer_tokens: list[str], num_vision_tokens: int):
    """把文本中的单一 <image> 标记展开为 N 个视觉占位，并构造同位置对齐的 labels。"""
    if prompt_tokens.count("<image>") != 1:
        raise ValueError("单图示例要求 prompt 中恰好出现 1 个 <image> 标记")
    idx = prompt_tokens.index("<image>")
    vision_slots = [f"<IMG_{i}>" for i in range(num_vision_tokens)]
    full_prefix = prompt_tokens[:idx] + vision_slots + prompt_tokens[idx + 1:]
    input_tokens = full_prefix + answer_tokens
    labels = [-100] * len(full_prefix) + answer_tokens[:]
    attention_mask = [1] * len(input_tokens)
    return input_tokens, attention_mask, labels


def main() -> None:
    corpus = {"low": 5, "lower": 2, "newest": 6, "widest": 3}
    merges, _ = train_bpe(corpus, num_merges=6)
    encoded = bpe_encode_word("lowest", merges)
    assert merges[0] == ("e", "s")  # 'es' 在 newest(6) + widest(3) 中共出现 9 次
    assert bpe_decode_word(encoded) == "lowest"

    prompt = ["<|user|>", "<image>", "amount?", "<|assistant|>"]
    answer = ["12", ".00", "<|eos|>"]
    seq, attn, labels = expand_image_placeholder(prompt, answer, num_vision_tokens=4)
    assert len(seq) == 10
    assert attn == [1] * 10
    assert labels[:7] == [-100] * 7 and labels[7:] == ["12", ".00", "<|eos|>"]

    print("BPE merges:", merges)
    print("encode('lowest'):", encoded, "-> decode:", bpe_decode_word(encoded))
    print("expanded multimodal sequence:", seq)
    print("aligned labels:", labels)
    print("self-test: PASS (BPE merge/encode/decode & multimodal <image> placeholder expansion)")


if __name__ == "__main__":
    main()
