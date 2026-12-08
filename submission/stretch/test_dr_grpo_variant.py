"""Hand-worked tests comparing Dr. GRPO against GRPO length/std bias."""

import pytest

from rlvr.objectives import aggregate_loss, group_advantages
from submission.stretch.dr_grpo_variant import dr_grpo_advantages, dr_grpo_aggregate_loss


def test_dr_grpo_advantages_hand_worked():
    # Nhóm 1 (dễ, p gần 1): [1, 1, 1, 0] -> std mẫu = 0.5, GRPO chuẩn hóa đẩy sai lệch lên ±1.5 / ±0.5
    # Dr. GRPO giữ nguyên chênh lệch thô: [+0.25, +0.25, +0.25, -0.75]
    adv = dr_grpo_advantages([1.0, 1.0, 1.0, 0.0], G=4)
    assert adv == pytest.approx([0.25, 0.25, 0.25, -0.75])
    grpo_adv, frac = group_advantages([1.0, 1.0, 1.0, 0.0], G=4)
    assert frac == 0.0
    assert abs(grpo_adv[-1]) > abs(adv[-1])


def test_dr_grpo_removes_per_token_length_bias():
    # Ví dụ tính tay: 2 completion, độ dài 1 và 3 token, max_len = 4
    # Token loss [-1.0] (1 token) và [1.0, 1.0, 1.0] (3 token):
    # - GRPO cho (-1 + 1)/2 = 0.0 (phóng đại 3x mỗi token của câu ngắn)
    # - Dr. GRPO cho (-1 + 3) / (2 * 4) = 2 / 8 = 0.25 (mỗi token đóng góp đều 1 / (N * max_len))
    tokens = [[-1.0], [1.0, 1.0, 1.0]]
    mask = [[1], [1, 1, 1]]
    assert aggregate_loss(tokens, mask, "grpo") == 0.0
    assert dr_grpo_aggregate_loss(tokens, mask, max_len=4) == pytest.approx(0.25)
