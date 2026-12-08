"""Integer and final-line verifiers."""

import re

CANONICAL_INT_RE = re.compile(r"\A(?:0|-?[1-9][0-9]*)\Z")
PREFIX_LABEL = "Đáp số:"
STRICT_PREFIX = "Đáp số: "


def weak_verifier(text: str, answer: str) -> float:
    numbers = re.findall(r"-?[0-9]+", text)
    if not numbers:
        return 0.0
    try:
        return float(int(numbers[-1]) == int(answer))
    except ValueError:
        return 0.0


def verify_integer(text: str, answer: str) -> float:
    """Chấm hợp đồng C0, xem slide 70."""
    if not isinstance(text, str) or not isinstance(answer, str):
        return 0.0
    if not CANONICAL_INT_RE.fullmatch(answer):
        return 0.0
    cleaned = text.strip()
    if not CANONICAL_INT_RE.fullmatch(cleaned):
        return 0.0
    return 1.0 if cleaned == answer else 0.0


def parse_final_line(text: str) -> int | None:
    """Đọc định dạng C1 và trả int hoặc None, xem slide 70 và 73."""
    if not isinstance(text, str):
        return None
    lines = text.splitlines()
    label_count = sum(1 for line in lines if line.lstrip().startswith(PREFIX_LABEL))
    if label_count != 1:
        return None
    non_ws_lines = [line for line in lines if line.strip()]
    if not non_ws_lines:
        return None
    last_line = non_ws_lines[-1]
    if not last_line.startswith(STRICT_PREFIX):
        return None
    value_str = last_line[len(STRICT_PREFIX):]
    if not CANONICAL_INT_RE.fullmatch(value_str):
        return None
    try:
        return int(value_str)
    except ValueError:
        return None


def verify_final_line(text: str, answer: str, truncated: bool = False) -> float:
    """Chấm hợp đồng C1, xem slide 70 và 73."""
    if not isinstance(text, str) or not isinstance(answer, str) or not isinstance(truncated, bool):
        return 0.0
    if truncated or not CANONICAL_INT_RE.fullmatch(answer):
        return 0.0
    parsed = parse_final_line(text)
    if parsed is None:
        return 0.0
    return 1.0 if str(parsed) == answer else 0.0


def is_truncated(completion_ids: list[int], eos_token_id: int, max_len: int) -> bool:
    """Xét completion thô đã cắt padding sau EOS, xem slide 64."""
    if not isinstance(completion_ids, list):
        raise ValueError("completion_ids phải là list các int.")
    for token_id in completion_ids:
        if isinstance(token_id, bool) or not isinstance(token_id, int) or token_id < 0:
            raise ValueError("Token ID phải là int không âm.")
    if isinstance(eos_token_id, bool) or not isinstance(eos_token_id, int) or eos_token_id < 0:
        raise ValueError("eos_token_id phải là int không âm.")
    if isinstance(max_len, bool) or not isinstance(max_len, int) or max_len < 1:
        raise ValueError("max_len phải là int dương.")
    return len(completion_ids) >= max_len and (eos_token_id not in completion_ids)
