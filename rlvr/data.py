"""Split tasks and calibrate offline group sampling."""

import copy
import json
import math

from .prompting import prompt_hash

VALID_SPLITS = ("train_pool", "dev", "heldout")
SPLIT_PRIORITY = {"heldout": 0, "dev": 1, "train_pool": 2}


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    if not isinstance(expr, str):
        raise TypeError("Biểu thức phải là kiểu str.")

    length = len(expr)
    pos = 0

    def skip_ws() -> None:
        nonlocal pos
        while pos < length and expr[pos].isspace():
            pos += 1

    def parse_expr() -> str:
        nonlocal pos
        left = parse_term()
        while True:
            skip_ws()
            if pos < length and expr[pos] in ("+", "-"):
                op = expr[pos]
                pos += 1
                right = parse_term()
                if op == "+" and right < left:
                    left = f"({right}+{left})"
                else:
                    left = f"({left}{op}{right})"
            else:
                break
        return left

    def parse_term() -> str:
        nonlocal pos
        left = parse_factor()
        while True:
            skip_ws()
            if pos < length and expr[pos] == "*":
                pos += 1
                right = parse_factor()
                if right < left:
                    left = f"({right}*{left})"
                else:
                    left = f"({left}*{right})"
            else:
                break
        return left

    def parse_factor() -> str:
        nonlocal pos
        skip_ws()
        if pos >= length:
            raise ValueError("Biểu thức rỗng hoặc thiếu toán hạng.")
        ch = expr[pos]
        if ch == "(":
            pos += 1
            inner = parse_expr()
            skip_ws()
            if pos >= length or expr[pos] != ")":
                raise ValueError("Thiếu dấu đóng ngoặc ')'.")
            pos += 1
            return inner
        start = pos
        if ch == "-":
            pos += 1
            if pos >= length or not ("0" <= expr[pos] <= "9"):
                raise ValueError("Dấu âm chỉ được đứng liền trước literal số nguyên.")
        elif not ("0" <= ch <= "9"):
            raise ValueError(f"Ký tự không hợp lệ trong biểu thức: {ch!r}")
        while pos < length and ("0" <= expr[pos] <= "9"):
            pos += 1
        return str(int(expr[start:pos]))

    result = parse_expr()
    skip_ws()
    if pos != length:
        raise ValueError(f"Phần dư không hợp lệ trong biểu thức tại vị trí {pos}.")
    return result


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95."""
    if not isinstance(rows, list):
        raise ValueError("rows phải là danh sách các dict.")
    if not isinstance(heldout_families, (tuple, list, set, frozenset)):
        raise ValueError("heldout_families không hợp lệ.")
    heldout_set = set()
    for fam in heldout_families:
        if not isinstance(fam, str) or not fam:
            raise ValueError("Tên họ held-out phải là str khác rỗng.")
        heldout_set.add(fam)

    decorated = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi phần tử trong rows phải là dict.")
        task_id = row.get("id")
        family = row.get("family")
        expr = row.get("expr")
        prompt = row.get("prompt")
        split = row.get("split")

        if not isinstance(task_id, str) or not task_id:
            raise ValueError("Trường id phải là str khác rỗng.")
        if not isinstance(family, str) or not family:
            raise ValueError("Trường family phải là str khác rỗng.")
        if not isinstance(expr, str):
            raise ValueError("Trường expr phải là str.")
        fp = expr_fingerprint(expr)

        if (not isinstance(prompt, list) or not prompt
                or not all(isinstance(msg, dict) and bool(msg) for msg in prompt)):
            raise ValueError("Trường prompt phải là danh sách message dict khác rỗng.")
        try:
            phash = prompt_hash(prompt)
            canonical_json = json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError("Dòng dữ liệu không thể chuẩn hóa JSON.") from exc

        if not isinstance(split, str) or split not in VALID_SPLITS:
            raise ValueError(f"Trường split không hợp lệ: {split!r}")
        if family in heldout_set:
            dest_split = "heldout"
        else:
            if split not in ("train_pool", "dev"):
                raise ValueError("Họ ngoài heldout_families phải có split là train_pool hoặc dev.")
            dest_split = split

        sort_key = (task_id, SPLIT_PRIORITY[dest_split], canonical_json)
        decorated.append((sort_key, dest_split, task_id, phash, fp, row))

    decorated.sort(key=lambda item: item[0])

    splits: dict[str, list[dict]] = {"train_pool": [], "dev": [], "heldout": []}
    seen_ids: set[str] = set()
    seen_prompts: set[str] = set()
    seen_fps: set[str] = set()

    for _, dest_split, task_id, phash, fp, row in decorated:
        if task_id in seen_ids or phash in seen_prompts or fp in seen_fps:
            continue
        seen_ids.add(task_id)
        seen_prompts.add(phash)
        seen_fps.add(fp)
        splits[dest_split].append(copy.deepcopy(row))

    return splits


def _is_strict_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_passrates(passrates: object) -> list[dict]:
    if not isinstance(passrates, list):
        raise ValueError("passrates phải là list các dict.")
    seen_ids: set[str] = set()
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng passrates phải là dict.")
        task_id = row.get("id")
        family = row.get("family")
        c = row.get("c")
        if not isinstance(task_id, str) or not task_id or task_id in seen_ids:
            raise ValueError("Trường id thiếu, rỗng hoặc bị trùng.")
        if not isinstance(family, str) or not family:
            raise ValueError("Trường family phải là str khác rỗng.")
        if not _is_strict_int(c) or not (0 <= c <= 8):
            raise ValueError("Trường c phải là int từ 0 đến 8.")
        if "n" in row:
            n_val = row["n"]
            if not _is_strict_int(n_val) or n_val != 8:
                raise ValueError("Trường n nếu có phải là int bằng 8.")
        seen_ids.add(task_id)
    return passrates


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62."""
    if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p) or not (0.0 <= p <= 1.0):
        raise ValueError("Tham số p phải là số hữu hạn trong [0, 1].")
    if not _is_strict_int(G) or G < 1:
        raise ValueError("Tham số G phải là int >= 1.")
    p_float = float(p)
    if G == 1 or p_float == 0.0 or p_float == 1.0:
        return 1.0
    return float((p_float ** G) + ((1.0 - p_float) ** G))


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95."""
    _validate_passrates(passrates)
    if not _is_strict_int(n) or n < 0:
        raise ValueError("Tham số n phải là int không âm.")
    if not _is_strict_int(lo) or not _is_strict_int(hi) or not (0 <= lo <= hi <= 8):
        raise ValueError("Tham số lo, hi phải thỏa 0 <= lo <= hi <= 8.")
    if not isinstance(per_family, bool):
        raise ValueError("Tham số per_family phải là bool.")

    eligible = [row for row in passrates if lo <= row["c"] <= hi]
    if len(eligible) < n:
        raise ValueError("Số dòng đủ điều kiện nhỏ hơn n.")
    if n == 0:
        return []

    eligible.sort(key=lambda row: (abs(row["c"] - 4), row["id"]))
    if not per_family:
        return [row["id"] for row in eligible[:n]]

    by_family: dict[str, list[str]] = {}
    for row in eligible:
        by_family.setdefault(row["family"], []).append(row["id"])

    family_names = sorted(by_family.keys())
    cursors = {fam: 0 for fam in family_names}
    selected: list[str] = []
    while len(selected) < n:
        for fam in family_names:
            idx = cursors[fam]
            bucket = by_family[fam]
            if idx < len(bucket):
                selected.append(bucket[idx])
                cursors[fam] = idx + 1
                if len(selected) == n:
                    break
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57."""
    _validate_passrates(passrates)
    if not _is_strict_int(G) or G < 1:
        raise ValueError("Tham số G phải là int >= 1.")
    if not isinstance(ids, list):
        raise ValueError("Tham số ids phải là list các str.")

    by_id = {row["id"]: row["c"] for row in passrates}
    seen_req: set[str] = set()
    for task_id in ids:
        if not isinstance(task_id, str) or not task_id or task_id in seen_req or task_id not in by_id:
            raise ValueError(f"ID thiếu, rỗng hoặc lặp trong ids: {task_id!r}")
        seen_req.add(task_id)

    if not ids:
        return 0.0
    total = sum(zero_std_prob(by_id[task_id] / 8.0, G) for task_id in ids)
    return float(total / len(ids))
