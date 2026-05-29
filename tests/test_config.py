# There is no license for this code. You can use it for educational purposes.
# This code is part of the PhD in Artificial Intelligence at UPM.
# Author: Andrea G. Martinez (andrea.gmartinez@alumnos.upm.es)

"""
Tests for idc.config - validates constants are internally consistent.
"""

from idc.config import (
    FAMILIES,
    HIGHER_BETTER,
    LOWER_BETTER,
    METRIC_TO_PROPS,
    PROPERTIES_MEASURED,
    PROPERTIES_OPEN,
    SEED_F1,
    SEED_F2,
    SEED_SAMPLE,
    SEED_SPLIT,
    TH,
)

# ── Seeds ─────────────────────────────────────────────────────────────


def test_all_seeds_are_distinct():
    """
    All seeds should be different to avoid accidental correlations between
    different random processes.
    """
    assert len({SEED_F1, SEED_F2, SEED_SPLIT, SEED_SAMPLE}) == 4


def test_seeds_are_positive_integers():
    """Seeds should be positive integers to be valid for random number generation."""
    for s in (SEED_F1, SEED_F2, SEED_SPLIT, SEED_SAMPLE):
        assert isinstance(s, int) and s > 0


# ── TH thresholds ─────────────────────────────────────────────────────

_REQUIRED_TH_KEYS = {
    "aopc_adj_min",
    "gini_min",
    "stability_min",
    "rankdis_dissoc",
    "indep_min_triggers",
    "cov_family_min_pass",
    "cov_global_min_fams",
    "informative_eps",
    "dis_ratio_min",
}


def test_th_contains_all_required_keys():
    """All required threshold keys should be present in the TH dictionary."""
    assert _REQUIRED_TH_KEYS.issubset(TH.keys())


def test_th_thresholds_are_in_valid_range():
    """Thresholds should be in a valid range."""
    assert 0.0 < TH["aopc_adj_min"] < 1.0
    assert 0.0 < TH["gini_min"] < 1.0
    assert 0.0 < TH["rankdis_dissoc"] < 2.0
    assert TH["informative_eps"] > 0.0
    assert TH["indep_min_triggers"] >= 1
    assert TH["cov_family_min_pass"] >= 1
    assert TH["cov_global_min_fams"] >= 1


# ── HIGHER_BETTER / LOWER_BETTER ─────────────────────────────────────


def test_higher_and_lower_better_are_disjoint():
    """A metric cannot be both higher-better and lower-better."""
    assert not set(HIGHER_BETTER) & set(LOWER_BETTER)


def test_higher_lower_better_cover_all_metric_to_props_keys():
    """
    Every metric in METRIC_TO_PROPS should be classified as either higher-better
    or lower-better.
    """
    known = set(HIGHER_BETTER) | set(LOWER_BETTER)
    for m in METRIC_TO_PROPS:
        # Every metric should be classified - warn if new ones are added
        assert m in known, f"{m} is not in HIGHER_BETTER or LOWER_BETTER"


# ── FAMILIES ─────────────────────────────────────────────────────────


def test_families_metrics_are_in_metric_to_props():
    """All metrics in FAMILIES should be present in METRIC_TO_PROPS."""
    for fam, metrics in FAMILIES.items():
        for m in metrics:
            assert (
                m in METRIC_TO_PROPS
            ), f"{m} (family {fam}) missing from METRIC_TO_PROPS"


def test_families_not_empty():
    """Families should not be empty."""
    for fam, metrics in FAMILIES.items():
        assert len(metrics) > 0, f"Family {fam} has no metrics"


# ── METRIC_TO_PROPS ───────────────────────────────────────────────────


def test_metric_to_props_all_values_nonempty():
    """All metrics in METRIC_TO_PROPS should map to non-empty property sets."""
    for m, props in METRIC_TO_PROPS.items():
        assert len(props) > 0, f"{m} maps to empty property set"


def test_metric_to_props_properties_subset_of_measured_and_open():
    """
    All properties referenced in METRIC_TO_PROPS should be declared in either
    PROPERTIES_MEASURED or PROPERTIES_OPEN.
    """
    all_declared = PROPERTIES_MEASURED | PROPERTIES_OPEN
    for m, props in METRIC_TO_PROPS.items():
        assert props.issubset(
            all_declared
        ), f"{m} references undeclared properties: {props - all_declared}"


# ── Properties ───────────────────────────────────────────────────────


def test_properties_measured_and_open_are_disjoint():
    """A property cannot be both measured and open."""
    assert not PROPERTIES_MEASURED & PROPERTIES_OPEN


def test_properties_measured_are_reachable():
    """
    All properties in PROPERTIES_MEASURED should be covered by at least one metric
    in METRIC_TO_PROPS.
    """
    all_covered = set().union(*METRIC_TO_PROPS.values())
    assert PROPERTIES_MEASURED.issubset(all_covered)
