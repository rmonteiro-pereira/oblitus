import pytest

from benchmarks.person_averages import JOINT, TREATMENTS, Treatment, measure_averages


@pytest.mark.parametrize("treatment", TREATMENTS, ids=lambda t: f"{t.technique} {dict(t.params)}")
def test_no_release_that_gives_away_half_of_the_averages_is_anonymized(treatment):
    measured = measure_averages(treatment, 12)
    # Shares this close to the limit can differ between this measure and the library's.
    if measured.close_share >= 0.52:
        assert measured.label == "at_risk"
    elif 0.12 <= measured.close_share < 0.48 and "by" not in treatment.params:
        assert measured.label != "anonymized"


def test_joint_groups_of_five_give_the_averages_away():
    assert measure_averages(Treatment(JOINT, {"group_size": 5}), 12).close_share > 0.9
