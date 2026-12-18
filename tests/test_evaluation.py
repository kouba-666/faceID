from faceid.evaluation import evaluate_all


def test_evaluate_all_has_required_schemes_and_flags():
    result = evaluate_all(include_encrypted=False)
    assert result["metadata"]["is_synthetic"] is True
    assert set(result["schemes"]) == {"baseline", "scheme_a", "scheme_b"}

    a = result["schemes"]["scheme_a"]["privacy"]
    assert a["revocable_by_key_destroy"] is True
    assert a["revocation_verified"] is True
    assert a["archived_backup_template_count"] >= 1

    b = result["schemes"]["scheme_b"]["privacy"]
    assert b["alternative_channel_verified"] is True
    assert b["identification_scope"].startswith("1:1")


def test_evaluate_is_deterministic_except_timing():
    r1 = evaluate_all(include_encrypted=False)
    r2 = evaluate_all(include_encrypted=False)
    for key in ("baseline", "scheme_a", "scheme_b"):
        assert r1["schemes"][key]["task_effect"] == r2["schemes"][key]["task_effect"]
        assert r1["schemes"][key]["privacy"] == r2["schemes"][key]["privacy"]

