"""第六章实验：学术基准标准评分协议手写核验（CircularEval、POPE、ANLS）。

对应论文：MMBench (arXiv:2307.06281)、POPE (arXiv:2305.10355)、DocVQA (arXiv:2007.00398)。
从仓库根运行：python docs/chapter6/code/benchmark_protocol_lab.py
"""

from __future__ import annotations


def circular_eval_accuracy(questions: list[dict]) -> tuple[float, float]:
    """比较单次直接准确率与 MMBench CircularEval（K 次选项轮换全部正确才得分）。

    每条 question 含 shifts: list[tuple[pred_option, gold_option]]，第 0 项为未轮换原始顺序。
    """
    if not questions:
        raise ValueError("评测题目列表不能为空")
    single_hits = 0
    circular_hits = 0
    for q in questions:
        shifts = q["shifts"]
        if not shifts:
            raise ValueError("每条题目至少需要 1 个评测轮次")
        if shifts[0][0] == shifts[0][1]:
            single_hits += 1
        if all(pred == gold for pred, gold in shifts):
            circular_hits += 1
    total = len(questions)
    return single_hits / total, circular_hits / total


def _yes_label(text: str) -> bool:
    """本实验只接收已归一化的二分类标签，不把拒答或解析失败默认当成 no。"""
    label = text.strip().lower().rstrip(".!。！") if isinstance(text, str) else ""
    if label not in {"yes", "no"}:
        raise ValueError(f"需要 yes/no 标签，收到 {text!r}。请先单独处理未解析的回答。")
    return label == "yes"


def pope_metrics(predictions: list[str], references: list[str]) -> dict[str, float]:
    """计算 POPE 指标和 Yes-Ratio，输入为二分类标签，不复现官方自由文本解析器。"""
    if len(predictions) != len(references) or not predictions:
        raise ValueError("预测与标注必须非空且等长")
    tp = fp = tn = fn = yes_count = 0
    for pred, gold in zip(predictions, references):
        p_yes = _yes_label(pred)
        g_yes = _yes_label(gold)
        if p_yes:
            yes_count += 1
        if p_yes and g_yes:
            tp += 1
        elif p_yes and not g_yes:
            fp += 1
        elif not p_yes and not g_yes:
            tn += 1
        else:
            fn += 1
    total = len(predictions)
    acc = (tp + tn) / total
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "yes_ratio": yes_count / total,
    }


def levenshtein_distance(a: str, b: str) -> int:
    """标准动态规划计算编辑距离。"""
    if len(a) < len(b):
        return levenshtein_distance(b, a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def docvqa_anls(prediction: str, ground_truths: list[str], threshold: float = 0.5) -> float:
    """DocVQA / ST-VQA 标准 ANLS：相似度低于 threshold 时截断为 0。"""
    pred = " ".join(prediction.strip().lower().split())
    best = 0.0
    for gt_raw in ground_truths:
        gt = " ".join(gt_raw.strip().lower().split())
        if not pred and not gt:
            return 1.0
        denom = max(len(pred), len(gt))
        sim = 1.0 - levenshtein_distance(pred, gt) / denom if denom else 1.0
        best = max(best, sim)
    return best if best >= threshold else 0.0


def main() -> None:
    # 1. CircularEval 暴露永远猜 'A' 的选项位置偏置
    # 设 4 道题原始正确选项分别为 A, B, A, C；永远猜 'A' 的模型原始单次答对 2/4=50%
    # 但经过 4 次循环移位后，真答案总会移到 B/C/D，永远猜 'A' 的模型 CircularEval 得 0%！
    biased_always_a = [
        {"shifts": [("A", "A"), ("A", "B"), ("A", "C"), ("A", "D")]},
        {"shifts": [("A", "B"), ("A", "C"), ("A", "D"), ("A", "A")]},
        {"shifts": [("A", "A"), ("A", "B"), ("A", "C"), ("A", "D")]},
        {"shifts": [("A", "C"), ("A", "D"), ("A", "A"), ("A", "B")]},
    ]
    single_acc, circ_acc = circular_eval_accuracy(biased_always_a)
    assert single_acc == 0.50 and circ_acc == 0.0

    # 2. POPE 暴露全回答 "Yes" 的表面 F1 假象
    refs = ["yes", "yes", "no", "no"]
    all_yes = ["yes", "yes", "yes", "yes"]
    m = pope_metrics(all_yes, refs)
    assert m["accuracy"] == 0.50
    assert abs(m["f1"] - 2 / 3) < 1e-9
    assert m["yes_ratio"] == 1.0  # 严重偏置：真均衡模型 yes_ratio 应接近 0.5

    # 3. DocVQA ANLS：拼写差 1 字符且过阈值给连续分，过半截断为 0
    s_exact = docvqa_anls("12.00", ["12.00"])
    s_near = docvqa_anls("inv0ice", ["invoice"])  # 距离 1 / 7 => 0.8571
    s_far = docvqa_anls("totally wrong", ["12.00"])
    assert s_exact == 1.0 and 0.85 < s_near < 0.86 and s_far == 0.0

    print(f"Always-'A' model: single-pass={single_acc*100:.0f}% vs CircularEval={circ_acc*100:.0f}%")
    print(f"All-'Yes' on POPE: acc={m['accuracy']:.2f}, f1={m['f1']:.3f}, yes_ratio={m['yes_ratio']:.2f}")
    print(f"DocVQA ANLS: exact={s_exact:.2f}, 1-char typo={s_near:.4f}, far={s_far:.2f}")
    print("self-test: PASS (MMBench CircularEval, POPE bias diagnostic, DocVQA ANLS)")


if __name__ == "__main__":
    main()
