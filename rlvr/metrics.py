"""Pass-at-k and paired, family-stratified intervals."""

import math
import random


def _is_strict_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_num(value: object) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90."""
    if not (_is_strict_int(n) and _is_strict_int(c) and _is_strict_int(k)):
        raise ValueError("n, c, k phải là kiểu int (không nhận bool).")
    if not (1 <= k <= n) or not (0 <= c <= n):
        raise ValueError("Yêu cầu 1 <= k <= n và 0 <= c <= n.")
    if n - c < k:
        return 1.0
    return float(1.0 - (math.comb(n - c, k) / math.comb(n, k)))


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93."""
    if not isinstance(a, dict) or not isinstance(b, dict) or not isinstance(families, dict):
        raise ValueError("a, b, families phải là dict.")
    if not a or set(a.keys()) != set(b.keys()) or set(a.keys()) != set(families.keys()):
        raise ValueError("a, b, families phải khác rỗng và có cùng tập khóa ID.")
    if not _is_strict_int(iters) or iters < 1:
        raise ValueError("iters phải là int dương.")
    if not _is_strict_int(seed):
        raise ValueError("seed phải là int.")

    by_family: dict[str, list[tuple[str, float]]] = {}
    for task_id in a:
        if not isinstance(task_id, str) or not task_id:
            raise ValueError("Khóa ID phải là str khác rỗng.")
        va, vb, fam = a[task_id], b[task_id], families[task_id]
        if not _is_finite_num(va) or not _is_finite_num(vb):
            raise ValueError("Điểm trong a và b phải là số hữu hạn.")
        if not isinstance(fam, str) or not fam:
            raise ValueError("Tên họ trong families phải là str khác rỗng.")
        by_family.setdefault(fam, []).append((task_id, float(va) - float(vb)))

    ordered_groups: list[list[float]] = []
    for fam in sorted(by_family.keys()):
        items = sorted(by_family[fam], key=lambda pair: pair[0])
        ordered_groups.append([delta for _, delta in items])

    total_n = len(a)
    all_deltas = [delta for group in ordered_groups for delta in group]
    point_estimate = sum(all_deltas) / total_n

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(iters):
        sample_sum = 0.0
        for group in ordered_groups:
            m = len(group)
            for _ in range(m):
                sample_sum += group[rng.randrange(m)]
        boot_means.append(sample_sum / total_n)

    boot_means.sort()
    lo_idx = max(0, math.ceil(0.025 * iters) - 1)
    hi_idx = max(0, math.ceil(0.975 * iters) - 1)
    return (float(point_estimate), float(boot_means[lo_idx]), float(boot_means[hi_idx]))


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91."""
    if not isinstance(rows, list):
        raise ValueError("rows phải là list các dict.")
    if not isinstance(k_list, (list, tuple)) or not all(_is_strict_int(k) and k >= 1 for k in k_list):
        raise ValueError("k_list phải là dãy các int dương.")
    k_tuple = tuple(k_list)
    if len(set(k_tuple)) != len(k_tuple):
        raise ValueError("Các giá trị trong k_list không được trùng nhau.")

    if not rows:
        return {}

    by_ckpt: dict[str, list[dict]] = {}
    pair_family: dict[tuple[str, str], str] = {}
    pair_samples: dict[tuple[str, str], set[int]] = {}

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi phần tử trong rows phải là dict.")
        ckpt = row.get("checkpoint")
        fam = row.get("family")
        tid = row.get("id")
        sidx = row.get("sample_idx")
        greedy = row.get("greedy")
        formatted = row.get("formatted")
        truncated = row.get("truncated")
        correct = row.get("correct")
        length = row.get("length")

        if not (isinstance(ckpt, str) and ckpt and isinstance(fam, str) and fam and isinstance(tid, str) and tid):
            raise ValueError("checkpoint, family, id phải là str khác rỗng.")
        if not _is_strict_int(sidx) or sidx < 0:
            raise ValueError("sample_idx phải là int không âm.")
        if not (isinstance(greedy, bool) and isinstance(formatted, bool) and isinstance(truncated, bool)):
            raise ValueError("greedy, formatted, truncated phải là kiểu bool.")
        if not _is_strict_int(correct) or correct not in (0, 1):
            raise ValueError("correct phải là int 0 hoặc 1.")
        if not _is_strict_int(length) or length < 0:
            raise ValueError("length phải là int không âm.")

        pair = (ckpt, tid)
        if pair in pair_family and pair_family[pair] != fam:
            raise ValueError(f"Cặp {pair} có nhiều hơn một family.")
        pair_family[pair] = fam

        seen_sidx = pair_samples.setdefault(pair, set())
        if sidx in seen_sidx:
            raise ValueError(f"Trùng sample_idx={sidx} trong cặp {pair}.")
        seen_sidx.add(sidx)

        by_ckpt.setdefault(ckpt, []).append(row)

    def _aggregate_subset(subset_rows: list[dict]) -> dict:
        by_id: dict[str, list[dict]] = {}
        for r in subset_rows:
            by_id.setdefault(r["id"], []).append(r)

        sorted_ids = sorted(by_id.keys())
        pass_sums = {k: 0.0 for k in k_tuple}
        greedy_correct_sum = 0
        ordered_rows: list[dict] = []

        for tid in sorted_ids:
            id_rows = sorted(by_id[tid], key=lambda item: item["sample_idx"])
            ordered_rows.extend(id_rows)
            greedy_rows = [r for r in id_rows if r["greedy"]]
            sampled_rows = [r for r in id_rows if not r["greedy"]]
            if len(greedy_rows) != 1 or len(sampled_rows) < 1:
                raise ValueError(f"ID {tid} cần đúng 1 mẫu greedy và ít nhất 1 mẫu thường.")
            n_sampled = len(sampled_rows)
            c_sampled = sum(r["correct"] for r in sampled_rows)
            for k in k_tuple:
                if k > n_sampled:
                    raise ValueError(f"k={k} vượt quá số mẫu thường ({n_sampled}) của ID {tid}.")
                pass_sums[k] += pass_at_k(n_sampled, c_sampled, k)
            greedy_correct_sum += greedy_rows[0]["correct"]

        num_ids = len(sorted_ids)
        num_rows = len(ordered_rows)
        metrics: dict[str, object] = {}
        for k in k_tuple:
            metrics[f"pass_at_{k}"] = pass_sums[k] / num_ids
        metrics["greedy_accuracy"] = greedy_correct_sum / num_ids
        metrics["format_rate"] = sum(1 if r["formatted"] else 0 for r in ordered_rows) / num_rows
        metrics["truncation_rate"] = sum(1 if r["truncated"] else 0 for r in ordered_rows) / num_rows
        metrics["mean_length"] = sum(r["length"] for r in ordered_rows) / num_rows
        return metrics

    output: dict[str, dict] = {}
    for ckpt in sorted(by_ckpt.keys()):
        ckpt_rows = by_ckpt[ckpt]
        ckpt_summary = _aggregate_subset(ckpt_rows)
        by_fam: dict[str, list[dict]] = {}
        for r in ckpt_rows:
            by_fam.setdefault(r["family"], []).append(r)
        ckpt_summary["by_family"] = {
            fam: _aggregate_subset(by_fam[fam]) for fam in sorted(by_fam.keys())
        }
        output[ckpt] = ckpt_summary
    return output
