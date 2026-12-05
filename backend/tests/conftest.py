"""Tests use inline fixtures only (CLAUDE.md invariant 7), so fitted data files in data/
are not read: each test that needs a fit supplies its own."""

import pytest


@pytest.fixture(autouse=True)
def _no_fitted_register_staleness(monkeypatch):
    import landlord_radar.register_staleness as rs

    monkeypatch.setattr(rs, "load_fit", lambda path=None: {})
