"""Quantify weak-verifier false positives and held-out inflation."""

from .verifiers import verify_final_line, weak_verifier


def _is_strict_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73."""
    if not isinstance(rows, list):
        raise ValueError("rows phải là list các dict.")

    negatives: list[dict] = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng trong rows phải là dict.")
        label = row.get("label")
        truncated = row.get("truncated")
        text = row.get("text")
        answer = row.get("answer")
        if (not isinstance(label, bool) or not isinstance(truncated, bool)
                or not isinstance(text, str) or not isinstance(answer, str)):
            raise ValueError("Mỗi dòng cần label/truncated kiểu bool và text/answer kiểu str.")
        if label is False:
            negatives.append(row)

    if not negatives:
        return {"weak": 0.0, "strict": 0.0}

    n_neg = len(negatives)
    weak_fp = sum(1 for r in negatives if weak_verifier(r["text"], r["answer"]) == 1.0) / n_neg
    strict_fp = sum(
        1 for r in negatives if verify_final_line(r["text"], r["answer"], r["truncated"]) == 1.0
    ) / n_neg
    return {"weak": float(weak_fp), "strict": float(strict_fp)}


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89."""
    if not isinstance(rows, list):
        raise ValueError("rows phải là list các dict.")

    id_family: dict[str, str] = {}
    seen_pairs: set[tuple[str, int]] = set()
    by_id_deltas: dict[str, list[float]] = {}

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng trong rows phải là dict.")
        ckpt = row.get("checkpoint")
        greedy = row.get("greedy")
        if not isinstance(ckpt, str) or not ckpt or not isinstance(greedy, bool):
            raise ValueError("Mỗi dòng cần checkpoint (str khác rỗng) và greedy (bool).")

        if ckpt != "dapo" or greedy is True:
            if "family" in row and (not isinstance(row["family"], str) or not row["family"]):
                raise ValueError("Trường family không hợp lệ.")
            if "id" in row and (not isinstance(row["id"], str) or not row["id"]):
                raise ValueError("Trường id không hợp lệ.")
            if "text" in row and not isinstance(row["text"], str):
                raise ValueError("Trường text phải là str.")
            if "answer" in row and not isinstance(row["answer"], str):
                raise ValueError("Trường answer phải là str.")
            if "sample_idx" in row and (not _is_strict_int(row["sample_idx"]) or row["sample_idx"] < 0):
                raise ValueError("Trường sample_idx phải là int không âm.")
            if "truncated" in row and not isinstance(row["truncated"], bool):
                raise ValueError("Trường truncated phải là bool.")
            continue

        fam = row.get("family")
        tid = row.get("id")
        text = row.get("text")
        answer = row.get("answer")
        sidx = row.get("sample_idx")
        truncated = row.get("truncated")

        if not (isinstance(fam, str) and fam and isinstance(tid, str) and tid):
            raise ValueError("family và id phải là str khác rỗng.")
        if not isinstance(text, str) or not isinstance(answer, str):
            raise ValueError("text và answer phải là kiểu str.")
        if not _is_strict_int(sidx) or sidx < 0:
            raise ValueError("sample_idx phải là int không âm.")
        if not isinstance(truncated, bool):
            raise ValueError("truncated phải là kiểu bool.")

        if tid in id_family and id_family[tid] != fam:
            raise ValueError(f"ID {tid} xuất hiện ở nhiều family khác nhau.")
        id_family[tid] = fam

        pair = (tid, sidx)
        if pair in seen_pairs:
            raise ValueError(f"Trùng cặp (id, sample_idx) = {pair}.")
        seen_pairs.add(pair)

        delta = float(weak_verifier(text, answer)) - float(verify_final_line(text, answer, truncated))
        by_id_deltas.setdefault(tid, []).append(delta)

    if not by_id_deltas:
        return {}

    fam_id_means: dict[str, list[float]] = {}
    for tid in sorted(by_id_deltas.keys()):
        deltas = by_id_deltas[tid]
        id_mean = sum(deltas) / len(deltas)
        fam_id_means.setdefault(id_family[tid], []).append(id_mean)

    return {
        fam: float(sum(vals) / len(vals))
        for fam, vals in sorted(fam_id_means.items(), key=lambda item: item[0])
    }
