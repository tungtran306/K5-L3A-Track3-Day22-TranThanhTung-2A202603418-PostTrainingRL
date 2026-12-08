"""Tests for Bonus S3 strict JSON verifier (`net_quantity`)."""

from submission.stretch.json_verifier import verify_net_quantity_json


def test_valid_json_net_quantity():
    assert verify_net_quantity_json('{"net_quantity": 135}', 135) == 1.0
    assert verify_net_quantity_json('{"reasoning": "120+45-30", "net_quantity": -24}', "-24") == 1.0
    assert verify_net_quantity_json('{"net_quantity": 0}', 0) == 1.0


def test_rejects_duplicate_keys():
    payload = '{"net_quantity": 999, "net_quantity": 135}'
    assert verify_net_quantity_json(payload, 135) == 0.0


def test_rejects_bool_values():
    assert verify_net_quantity_json('{"net_quantity": true}', 1) == 0.0
    assert verify_net_quantity_json('{"net_quantity": false}', 0) == 0.0
    assert verify_net_quantity_json('{"net_quantity": 1}', True) == 0.0


def test_rejects_wrong_values_floats_strings_and_truncated():
    assert verify_net_quantity_json('{"net_quantity": 134}', 135) == 0.0
    assert verify_net_quantity_json('{"net_quantity": "135"}', 135) == 0.0
    assert verify_net_quantity_json('{"net_quantity": 135.0}', 135) == 0.0
    assert verify_net_quantity_json('{"total": 135}', 135) == 0.0
    assert verify_net_quantity_json('{"net_quantity": 135}', 135, truncated=True) == 0.0
    assert verify_net_quantity_json('Đáp số: {"net_quantity": 135}', 135) == 0.0
