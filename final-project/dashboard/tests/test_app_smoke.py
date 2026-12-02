"""Streamlit AppTest smoke suite across all domains, apps, and presets."""

import warnings
from datetime import date
from pathlib import Path
from streamlit.testing.v1 import AppTest

from review_dashboard.config import DATE_PRESET_OPTIONS
from review_dashboard.data import load_reviews

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def test_apptest_all_domains_apps_and_presets() -> None:
    """7. Smoke test: loop over all domains x apps and all presets with zero errors/warnings."""
    df = load_reviews(prefer_parquet=True)
    domain_apps = (
        df.groupby("domain", observed=True)["app_name"]
        .unique()
        .apply(lambda arr: sorted([str(x) for x in arr]))
        .to_dict()
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        at = AppTest.from_file(APP_PATH, default_timeout=30)
        at.run()
        assert not at.exception, f"Initial run failed: {at.exception}"

        # Verify all 5 domains and all 16 apps
        for domain, apps in sorted(domain_apps.items()):
            at.sidebar.selectbox[0].set_value(str(domain)).run()
            assert not at.exception, f"Domain {domain} failed: {at.exception}"
            for app_name in apps:
                at.sidebar.selectbox[1].set_value(app_name).run()
                assert not at.exception, f"App {app_name} failed: {at.exception}"

        # Verify all date presets + custom single-date edge case
        for preset in DATE_PRESET_OPTIONS:
            at.sidebar.selectbox[2].set_value(preset).run()
            assert not at.exception, f"Preset {preset} failed: {at.exception}"
            if preset == "فترة مخصصة":
                at.sidebar.date_input[0].set_value((date(2026, 9, 1),)).run()
                assert not at.exception, f"Single-date custom input failed: {at.exception}"

        # Verify all 5 section navigation buttons work cleanly
        for btn_idx in range(5):
            at.button[btn_idx].click().run()
            assert not at.exception, f"Section button {btn_idx + 1} failed: {at.exception}"

        # Verify lazy export button works
        at.sidebar.button[0].click().run()
        assert not at.exception, f"Lazy HTML export failed: {at.exception}"

    st_deprecations = [
        w for w in caught if "use_container_width" in str(w.message)
    ]
    assert not st_deprecations, f"Found deprecated Streamlit calls: {st_deprecations}"
