from faceid.baseline import BaselineMatcher
from faceid.config import DEFAULT_THRESHOLD
from faceid.demo_data import build_demo_dataset


def test_baseline_identifies_enrolled_identities():
    ds = build_demo_dataset()
    matcher = BaselineMatcher(threshold=DEFAULT_THRESHOLD)
    for uid, embedding in ds.gallery.items():
        matcher.enroll(uid, embedding)

    for probe in ds.probes:
        result = matcher.identify(probe.embedding)
        assert result.predicted_user_id == probe.user_id
        assert result.top_score >= DEFAULT_THRESHOLD
        assert result.accepted

    for probe in ds.intruder_probes:
        result = matcher.identify(probe.embedding)
        assert not result.accepted

