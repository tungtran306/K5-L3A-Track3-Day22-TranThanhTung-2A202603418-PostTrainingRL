"""Bonus S3: Strict JSON output verifier for the `net_quantity` field."""

import json


def _reject_duplicate_keys_hook(pairs: list[tuple[str, object]]) -> dict[str, object]:
    obj: dict[str, object] = {}
    for key, val in pairs:
        if key in obj:
            raise ValueError(f"Duplicate JSON key detected: {key!r}")
        obj[key] = val
    return obj


def verify_net_quantity_json(text: str, answer: int | str, truncated: bool = False) -> float:
    """Chấm đầu ra JSON thuần chứa đúng khóa `net_quantity` là int chuẩn, chặn khóa trùng và bool."""
    if not isinstance(text, str) or not isinstance(truncated, bool) or truncated:
        return 0.0
    if isinstance(answer, bool):
        return 0.0
    if isinstance(answer, str):
        stripped = answer.strip()
        if not stripped:
            return 0.0
        try:
            expected = int(stripped)
        except ValueError:
            return 0.0
        if str(expected) != stripped:
            return 0.0
    elif isinstance(answer, int):
        expected = answer
    else:
        return 0.0

    try:
        parsed = json.loads(text.strip(), object_pairs_hook=_reject_duplicate_keys_hook)
    except (ValueError, json.JSONDecodeError):
        return 0.0

    if not isinstance(parsed, dict) or "net_quantity" not in parsed:
        return 0.0
    val = parsed["net_quantity"]
    if isinstance(val, bool) or not isinstance(val, int):
        return 0.0
    return 1.0 if val == expected else 0.0
