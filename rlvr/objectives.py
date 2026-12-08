"""Scalar exercises for grouped policy objectives."""

import math


def _is_finite_num(value: object) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def _is_strict_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _sample_std(values: list[float]) -> float:
    n = len(values)
    if n <= 1:
        return 0.0
    mean_val = sum(values) / n
    variance = sum((x - mean_val) ** 2 for x in values) / (n - 1)
    return math.sqrt(variance)


def group_advantages(rewards: list[float], G: int, scale: str = "group",
                     eps: float = 1e-4) -> tuple[list[float], float]:
    """Trả (advantage theo thứ tự, tỷ lệ nhóm zero-std), xem slide 54–57."""
    if not isinstance(rewards, list) or not all(_is_finite_num(r) for r in rewards):
        raise ValueError("rewards phải là list các số hữu hạn.")
    if not _is_strict_int(G) or G < 1:
        raise ValueError("G phải là int dương.")
    if len(rewards) % G != 0:
        raise ValueError("Độ dài rewards phải chia hết cho G.")
    if scale not in ("group", "batch", "none"):
        raise ValueError("scale phải thuộc {'group', 'batch', 'none'}.")
    if not _is_finite_num(eps) or eps < 0:
        raise ValueError("eps phải là số hữu hạn không âm.")

    if not rewards:
        return ([], 0.0)

    float_rewards = [float(r) for r in rewards]
    eps_f = float(eps)
    batch_std = _sample_std(float_rewards) if scale == "batch" else 0.0

    advantages: list[float] = []
    zero_std_groups = 0
    num_groups = len(float_rewards) // G

    for start in range(0, len(float_rewards), G):
        group = float_rewards[start : start + G]
        mean_g = sum(group) / G
        std_g = _sample_std(group)

        check_std = batch_std if scale == "batch" else std_g
        if check_std <= 1e-8:
            zero_std_groups += 1

        if scale == "group":
            denom = std_g + eps_f
        elif scale == "batch":
            denom = batch_std + eps_f
        else:
            denom = 1.0

        for r in group:
            diff = r - mean_g
            if denom == 0.0 or diff == 0.0:
                advantages.append(0.0)
            else:
                advantages.append(float(diff / denom))

    return (advantages, float(zero_std_groups / num_groups))


def clipped_token_loss(ratio: float, adv: float, eps_low: float = 0.2,
                       eps_high: float | None = None) -> float:
    """Trả surrogate loss (một số thực) của một token, xem slide 43–44 và 61."""
    if not _is_finite_num(ratio) or ratio < 0:
        raise ValueError("ratio phải là số hữu hạn không âm.")
    if not _is_finite_num(adv):
        raise ValueError("adv phải là số hữu hạn.")
    if not _is_finite_num(eps_low) or eps_low < 0:
        raise ValueError("eps_low phải là số hữu hạn không âm.")
    if eps_high is None:
        eps_high_f = float(eps_low)
    else:
        if not _is_finite_num(eps_high) or eps_high < 0:
            raise ValueError("eps_high phải là số hữu hạn không âm.")
        eps_high_f = float(eps_high)

    r = float(ratio)
    a = float(adv)
    lo = 1.0 - float(eps_low)
    hi = 1.0 + eps_high_f
    clipped = min(max(r, lo), hi)
    loss = -min(r * a, clipped * a)
    return 0.0 if loss == 0.0 else float(loss)


def aggregate_loss(per_token: list[list[float]], mask: list[list[int]], loss_type: str) -> float:
    """Trả loss gộp trên một batch, xem slide 56 và 63."""
    if loss_type not in ("grpo", "dapo"):
        raise ValueError("loss_type phải là 'grpo' hoặc 'dapo'.")
    if not isinstance(per_token, list) or not isinstance(mask, list) or len(per_token) != len(mask):
        raise ValueError("per_token và mask phải là hai list có cùng số hàng.")

    for t_row, m_row in zip(per_token, mask):
        if not isinstance(t_row, list) or not isinstance(m_row, list) or len(t_row) != len(m_row):
            raise ValueError("Mỗi hàng của per_token và mask phải là list cùng độ dài.")
        for tok_loss, tok_mask in zip(t_row, m_row):
            if not _is_finite_num(tok_loss):
                raise ValueError("Mỗi token loss phải là số hữu hạn.")
            if not _is_strict_int(tok_mask) or tok_mask not in (0, 1):
                raise ValueError("Mask phải là int 0 hoặc 1.")

    if not per_token:
        return 0.0

    if loss_type == "grpo":
        seq_means: list[float] = []
        for t_row, m_row in zip(per_token, mask):
            kept = [float(t) for t, m in zip(t_row, m_row) if m == 1]
            seq_means.append(sum(kept) / len(kept) if kept else 0.0)
        res = sum(seq_means) / len(seq_means)
        return 0.0 if res == 0.0 else float(res)

    kept_all = [
        float(t)
        for t_row, m_row in zip(per_token, mask)
        for t, m in zip(t_row, m_row)
        if m == 1
    ]
    if not kept_all:
        return 0.0
    res = sum(kept_all) / len(kept_all)
    return 0.0 if res == 0.0 else float(res)
