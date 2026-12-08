"""Conversational reward callbacks for TRL."""

from .verifiers import parse_final_line, verify_final_line


def _is_strict_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _extract_contents(completions: object) -> list[str]:
    if not isinstance(completions, list):
        raise ValueError("completions phải là list các hội thoại.")
    contents: list[str] = []
    for item in completions:
        if not isinstance(item, list) or len(item) != 1 or not isinstance(item[0], dict):
            raise ValueError("Mỗi completion phải là list gồm đúng một message dict.")
        msg = item[0]
        if "content" not in msg or not isinstance(msg["content"], str):
            raise ValueError("Message phải có trường content kiểu str.")
        contents.append(msg["content"])
    return contents


def _validate_completion_ids(completion_ids: object) -> list[list[int]]:
    if not isinstance(completion_ids, list):
        raise ValueError("completion_ids phải là list các list token ID.")
    for seq in completion_ids:
        if not isinstance(seq, list):
            raise ValueError("Mỗi phần tử trong completion_ids phải là list.")
        for token_id in seq:
            if not _is_strict_int(token_id) or token_id < 0:
                raise ValueError("Token ID phải là int không âm.")
    return completion_ids


def correctness_reward(completions, answer, completion_ids, **kwargs) -> list[float]:
    """Trả điểm C1 theo thứ tự batch, xem slide 79."""
    texts = _extract_contents(completions)
    if not isinstance(answer, list):
        raise ValueError("answer phải là list các chuỗi đáp án.")
    token_seqs = _validate_completion_ids(completion_ids)
    if not (len(texts) == len(answer) == len(token_seqs)):
        raise ValueError("Ba danh sách completions, answer, completion_ids phải có cùng độ dài.")
    for ans in answer:
        if not isinstance(ans, str):
            raise ValueError("Mỗi phần tử trong answer phải là str.")

    max_len = kwargs.get("max_len", 128)
    if not _is_strict_int(max_len) or max_len < 1:
        raise ValueError("max_len phải là int dương.")

    eos_set: set[int] = set()
    eos_single = kwargs.get("eos_token_id", None)
    if eos_single is not None:
        if not _is_strict_int(eos_single) or eos_single < 0:
            raise ValueError("eos_token_id phải là int không âm.")
        eos_set.add(eos_single)

    eos_multi = kwargs.get("eos_token_ids", None)
    if eos_multi is not None:
        if not isinstance(eos_multi, (list, tuple, set, frozenset)):
            raise ValueError("eos_token_ids phải là danh sách EOS hoặc None.")
        for tok in eos_multi:
            if not _is_strict_int(tok) or tok < 0:
                raise ValueError("Mỗi phần tử trong eos_token_ids phải là int không âm.")
            eos_set.add(tok)

    scores: list[float] = []
    for text, ans, ids in zip(texts, answer, token_seqs):
        truncated = len(ids) >= max_len and not any(tok in eos_set for tok in ids)
        scores.append(float(verify_final_line(text, ans, truncated)))
    return scores


def format_reward(completions, **kwargs) -> list[float]:
    """Chấm định dạng C1 của từng content, xem slide 74 và 79."""
    texts = _extract_contents(completions)
    return [0.1 if parse_final_line(text) is not None else 0.0 for text in texts]


def overlong_penalty(completion_ids, max_len: int = 128, cache: int = 16, **kwargs) -> list[float]:
    """Tính phạt mềm theo độ dài thô, xem slide 64."""
    if not _is_strict_int(max_len) or not _is_strict_int(cache) or not (1 <= cache <= max_len):
        raise ValueError("Yêu cầu max_len và cache là int thỏa 1 <= cache <= max_len.")
    token_seqs = _validate_completion_ids(completion_ids)
    start = max_len - cache
    penalties: list[float] = []
    for ids in token_seqs:
        length = len(ids)
        if length <= start:
            penalties.append(0.0)
        elif length >= max_len:
            penalties.append(-1.0)
        else:
            penalties.append(float(-(length - start) / cache))
    return penalties
