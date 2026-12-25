import pandas as pd

from credit_risk.fairness.bias_check import audit_protected_attributes


def test_audit_flags_the_disadvantaged_group():
    # 1 = predicted default (rejected). A: 100% approved, B: 50% approved.
    protected = pd.DataFrame({"gender": ["B", "B", "A", "A"], "age_group": ["x", "y", "x", "y"]})
    result = audit_protected_attributes([1, 0, 0, 0], protected).set_index(["attribute", "group"])
    assert result.loc[("gender", "A"), "disparate_impact_ratio"] == 1.0
    assert result.loc[("gender", "B"), "disparate_impact_ratio"] == 0.5
    assert result.loc[("gender", "B"), "alert"]
    assert not result.loc[("gender", "A"), "alert"]
    assert set(result.index.get_level_values("attribute")) == {"gender", "age_group"}
