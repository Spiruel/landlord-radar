"""Tests use inline fixtures only (CLAUDE.md invariant 7), so fitted data files in data/
are not read: each test that needs a fit supplies its own."""

import pytest


@pytest.fixture(autouse=True)
def _no_fitted_register_staleness(monkeypatch):
    import landlord_radar.register_staleness as rs

    monkeypatch.setattr(rs, "load_fit", lambda path=None: {})


@pytest.fixture(autouse=True)
def _no_audit_miss_rates(monkeypatch):
    import landlord_radar.calibration as cal

    monkeypatch.setattr(cal, "_MISS_RATES_CACHE", {})


NO_IDENTITY_CAP = {"routes": {"licence": {"lo": 1.0}, "house": {"lo": 1.0}, "confirmed": {"lo": 1.0}}}


@pytest.fixture(autouse=True)
def _no_fitted_identity_cap(monkeypatch):
    """Caps of 1.0, so tests see the logic; tests of the caps set their own fit."""
    import landlord_radar.identity_fit as idf

    monkeypatch.setattr(idf, "load_fit", lambda path=None: NO_IDENTITY_CAP)


@pytest.fixture(autouse=True)
def _hand_set_linkage_weights(monkeypatch):
    """Tests pin the matching logic on the documented hand-set weights; the fit is
    checked against invariant 2 by scripts/fit_linkage_weights.py before it is written."""
    import landlord_radar.linkage as lk

    monkeypatch.setattr(lk, "_weights_fit", lambda: {})
