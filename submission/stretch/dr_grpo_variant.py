"""Bonus S4: Dr. GRPO objective variant (mean-only advantage & constant length denominator)."""

import math


def dr_grpo_advantages(rewards: list[float], G: int) -> list[float]:
    """Dr. GRPO bỏ bước chia std mẫu (chỉ trừ mean nhóm) để tránh khuếch đại độ khó dễ."""
    if not isinstance(rewards, list) or not isinstance(G, int) or isinstance(G, bool) or G < 1 or len(rewards) % G != 0:
        raise ValueError("Invalid rewards or group size G.")
    if not all(not isinstance(r, bool) and isinstance(r, (int, float)) and math.isfinite(r) for r in rewards):
        raise ValueError("Rewards must be finite numbers.")
    out: list[float] = []
    for start in range(0, len(rewards), G):
        group = [float(r) for r in rewards[start : start + G]]
        mean_g = sum(group) / G
        out.extend(r - mean_g for r in group)
    return out


def dr_grpo_aggregate_loss(per_token: list[list[float]], mask: list[list[int]], max_len: int) -> float:
    """Dr. GRPO chia tổng loss được mask cho (len(per_token) * max_len) để triệt length bias."""
    if not isinstance(max_len, int) or isinstance(max_len, bool) or max_len < 1:
        raise ValueError("max_len must be a positive int.")
    if len(per_token) != len(mask):
        raise ValueError("Mismatched rows.")
    if not per_token:
        return 0.0
    total = 0.0
    for t_row, m_row in zip(per_token, mask, strict=True):
        if len(t_row) != len(m_row):
            raise ValueError("Mismatched row lengths.")
        for t, m in zip(t_row, m_row, strict=True):
            if m not in (0, 1):
                raise ValueError("Mask values must be 0 or 1.")
            if m == 1:
                total += float(t)
    return total / (len(per_token) * max_len)
