from __future__ import annotations

import math
import unittest

import pandas as pd

from modeling.final_domestic_forecast import (
    build_feature_row,
    build_rolling_examples,
    canonical_movie_url,
    christmas_date,
    filter_predictions_by_min_final_domestic,
    is_christmas_corridor,
    is_major_holiday_window,
    is_summer_release,
    is_thanksgiving_window,
    normalize_date_label,
    parse_currency,
    parse_partial_dates,
    parse_percent,
    parse_theatres,
    school_break_proxy,
    summarize_predictions_with_thresholds,
    thanksgiving_date,
)


class DataPrepTest(unittest.TestCase):
    def test_numeric_parsers(self) -> None:
        self.assertEqual(parse_currency("$12,345"), 12345.0)
        self.assertEqual(parse_currency("-"), 0.0)
        self.assertAlmostEqual(parse_percent("+12.5%"), 0.125)
        self.assertIsNone(parse_percent("-"))
        self.assertEqual(parse_theatres("4,263"), 4263.0)
        self.assertEqual(
            canonical_movie_url("https://www.boxofficemojo.com/release/rl2303754241/?ref_=bo_yld_table_5"),
            "https://www.boxofficemojo.com/release/rl2303754241",
        )

    def test_date_normalization_and_rollover(self) -> None:
        self.assertEqual(normalize_date_label("Dec 25 <br>Christmas Day"), "Dec 25")
        parsed = parse_partial_dates(["Dec 30", "Dec 31", "Jan 1"], 2025)
        self.assertEqual(parsed[0].isoformat(), "2025-12-30")
        self.assertEqual(parsed[2].isoformat(), "2026-01-01")

    def test_holiday_helpers(self) -> None:
        thanksgiving = thanksgiving_date(2025)
        self.assertEqual(thanksgiving.isoformat(), "2025-11-27")
        christmas = christmas_date(2025)
        self.assertEqual(christmas.isoformat(), "2025-12-25")
        self.assertEqual(is_thanksgiving_window(pd.Timestamp("2025-11-26").date()), 1)
        self.assertEqual(is_christmas_corridor(pd.Timestamp("2025-12-19").date()), 1)
        self.assertEqual(is_summer_release(pd.Timestamp("2025-06-15").date()), 1)
        self.assertEqual(is_major_holiday_window(pd.Timestamp("2025-06-15").date()), 1)
        self.assertEqual(school_break_proxy(pd.Timestamp("2025-11-26").date()), 1)
        self.assertEqual(school_break_proxy(pd.Timestamp("2025-02-10").date()), 0)

    def test_build_feature_row_uses_history_only(self) -> None:
        history = pd.DataFrame(
            [
                {
                    "date": "Apr 1",
                    "dow": "Tuesday",
                    "daily_gross": "$100",
                    "pct_yesterday": "-",
                    "pct_last_week": "-",
                    "theatres": "100",
                    "movie_name": "Example",
                    "movie_url": "example://movie",
                    "distributor": "Test Studio",
                    "daily_gross_value": 100.0,
                    "pct_yesterday_value": None,
                    "pct_last_week_value": None,
                    "theatres_value": 100.0,
                    "observation_span_days": 1.0,
                    "reported_days_in_release": 0.0,
                    "is_animation": 1.0,
                    "is_family": 1.0,
                    "is_franchise": 1.0,
                    "genre_primary": "Animation",
                    "genre_secondary": "Adventure",
                    "mpaa_rating": "PG",
                    "runtime_minutes": 105.0,
                    "sequel_number": 2.0,
                    "observed_date": pd.Timestamp("2025-04-01"),
                },
                {
                    "date": "Apr 2",
                    "dow": "Wednesday",
                    "daily_gross": "$80",
                    "pct_yesterday": "-20%",
                    "pct_last_week": "-",
                    "theatres": "98",
                    "movie_name": "Example",
                    "movie_url": "example://movie",
                    "distributor": "Test Studio",
                    "daily_gross_value": 80.0,
                    "pct_yesterday_value": -0.2,
                    "pct_last_week_value": None,
                    "theatres_value": 98.0,
                    "observation_span_days": 1.0,
                    "reported_days_in_release": 0.0,
                    "is_animation": 1.0,
                    "is_family": 1.0,
                    "is_franchise": 1.0,
                    "genre_primary": "Animation",
                    "genre_secondary": "Adventure",
                    "mpaa_rating": "PG",
                    "runtime_minutes": 105.0,
                    "sequel_number": 2.0,
                    "observed_date": pd.Timestamp("2025-04-02"),
                },
            ]
        )
        feature_row = build_feature_row(history, 2025)
        self.assertEqual(feature_row["observed_day"], 2)
        self.assertEqual(feature_row["current_cumulative_domestic"], 180.0)
        self.assertEqual(feature_row["recent_3_day_avg"], 90.0)
        self.assertAlmostEqual(feature_row["current_vs_prev_day"], 0.8)
        self.assertEqual(feature_row["days_since_release"], 1)
        self.assertEqual(feature_row["release_week_of_year"], 14)
        self.assertEqual(feature_row["is_thanksgiving_window"], 0)
        self.assertEqual(feature_row["is_christmas_corridor"], 0)
        self.assertEqual(feature_row["school_break_proxy"], 0)
        self.assertEqual(feature_row["is_animation"], 1.0)
        self.assertEqual(feature_row["is_family"], 1.0)
        self.assertEqual(feature_row["is_franchise"], 1.0)
        self.assertEqual(feature_row["genre_primary"], "Animation")
        self.assertEqual(feature_row["genre_secondary"], "Adventure")
        self.assertEqual(feature_row["mpaa_rating"], "PG")
        self.assertEqual(feature_row["runtime_minutes"], 105.0)
        self.assertEqual(feature_row["sequel_number"], 2.0)

    def test_build_rolling_examples_does_not_require_future_columns(self) -> None:
        master = pd.DataFrame(
            [
                {
                    "movie_url": "example://movie",
                    "movie_name": "Example",
                    "distributor": "Test Studio",
                    "final_domestic_gross": 260.0,
                    "dataset_year": 2025,
                    "is_animation": 1.0,
                    "is_family": 1.0,
                    "is_franchise": 1.0,
                    "genre_primary": "Animation",
                    "genre_secondary": "Adventure",
                    "mpaa_rating": "PG",
                    "runtime_minutes": 105.0,
                    "sequel_number": 2.0,
                }
            ]
        )
        daily = pd.DataFrame(
            [
                {
                    "movie_url": "example://movie",
                    "movie_name": "Example",
                    "distributor": "Test Studio",
                    "daily_gross_value": 100.0,
                    "pct_yesterday_value": None,
                    "pct_last_week_value": None,
                    "theatres_value": 100.0,
                    "observation_span_days": 1.0,
                    "reported_days_in_release": 0.0,
                    "observed_date": pd.Timestamp("2025-04-01"),
                    "dow": "Tuesday",
                },
                {
                    "movie_url": "example://movie",
                    "movie_name": "Example",
                    "distributor": "Test Studio",
                    "daily_gross_value": 80.0,
                    "pct_yesterday_value": -0.2,
                    "pct_last_week_value": None,
                    "theatres_value": 98.0,
                    "observation_span_days": 1.0,
                    "reported_days_in_release": 0.0,
                    "observed_date": pd.Timestamp("2025-04-02"),
                    "dow": "Wednesday",
                },
                {
                    "movie_url": "example://movie",
                    "movie_name": "Example",
                    "distributor": "Test Studio",
                    "daily_gross_value": 60.0,
                    "pct_yesterday_value": -0.25,
                    "pct_last_week_value": None,
                    "theatres_value": 95.0,
                    "observation_span_days": 1.0,
                    "reported_days_in_release": 0.0,
                    "observed_date": pd.Timestamp("2025-04-03"),
                    "dow": "Thursday",
                },
            ]
        )
        rolling = build_rolling_examples(master, daily, 2025)
        day_two = rolling[rolling["observed_day"] == 2].iloc[0]
        self.assertEqual(day_two["current_cumulative_domestic"], 180.0)
        self.assertAlmostEqual(day_two["recent_3_day_avg"], 90.0)
        self.assertAlmostEqual(day_two["target_log_multiplier"], math.log(260.0 / 180.0))
        self.assertNotIn("total_run_days", rolling.columns)
        self.assertEqual(day_two["genre_primary"], "Animation")
        self.assertEqual(day_two["genre_secondary"], "Adventure")
        self.assertEqual(day_two["mpaa_rating"], "PG")
        self.assertEqual(day_two["runtime_minutes"], 105.0)
        self.assertEqual(day_two["sequel_number"], 2.0)

    def test_calendar_features_reflect_thanksgiving_release(self) -> None:
        history = pd.DataFrame(
            [
                {
                    "date": "Nov 26",
                    "dow": "Wednesday",
                    "daily_gross": "$100",
                    "pct_yesterday": "-",
                    "pct_last_week": "-",
                    "theatres": "100",
                    "movie_name": "Holiday Example",
                    "movie_url": "example://holiday",
                    "distributor": "Test Studio",
                    "daily_gross_value": 100.0,
                    "pct_yesterday_value": None,
                    "pct_last_week_value": None,
                    "theatres_value": 100.0,
                    "observation_span_days": 1.0,
                    "reported_days_in_release": 0.0,
                    "observed_date": pd.Timestamp("2025-11-26"),
                }
            ]
        )
        feature_row = build_feature_row(history, 2025)
        self.assertEqual(feature_row["days_to_thanksgiving"], 1.0)
        self.assertEqual(feature_row["is_thanksgiving_window"], 1)
        self.assertEqual(feature_row["is_major_holiday_window"], 1)
        self.assertEqual(feature_row["school_break_proxy"], 1)

    def test_summarize_predictions_with_thresholds_reports_filtered_metrics(self) -> None:
        predictions = pd.DataFrame(
            [
                {
                    "movie_url": "movie://tiny",
                    "movie_name": "Tiny",
                    "day_bucket": "1-3",
                    "final_domestic_gross": 50_000.0,
                    "predicted_final_domestic": 250_000.0,
                },
                {
                    "movie_url": "movie://mid",
                    "movie_name": "Mid",
                    "day_bucket": "4-7",
                    "final_domestic_gross": 2_000_000.0,
                    "predicted_final_domestic": 1_800_000.0,
                },
                {
                    "movie_url": "movie://wide",
                    "movie_name": "Wide",
                    "day_bucket": "8-14",
                    "final_domestic_gross": 20_000_000.0,
                    "predicted_final_domestic": 18_000_000.0,
                },
            ]
        )

        summary = summarize_predictions_with_thresholds(predictions, evaluation_thresholds=(100_000.0, 1_000_000.0))

        self.assertAlmostEqual(summary["overall_mape"], (4.0 + 0.1 + 0.1) / 3)
        filtered = {item["min_final_domestic"]: item for item in summary["filtered_metrics"]}
        self.assertEqual(filtered[100_000.0]["examples"], 2)
        self.assertEqual(filtered[100_000.0]["movies"], 2)
        self.assertAlmostEqual(filtered[100_000.0]["overall_mape"], 0.1)
        self.assertEqual(filtered[1_000_000.0]["examples"], 2)
        self.assertEqual(filtered[1_000_000.0]["movies"], 2)
        self.assertAlmostEqual(filtered[1_000_000.0]["overall_mape"], 0.1)

    def test_filter_predictions_by_min_final_domestic(self) -> None:
        predictions = pd.DataFrame(
            [
                {"movie_url": "movie://tiny", "final_domestic_gross": 50_000.0},
                {"movie_url": "movie://wide", "final_domestic_gross": 2_000_000.0},
            ]
        )

        filtered = filter_predictions_by_min_final_domestic(predictions, 100_000.0)

        self.assertEqual(len(filtered), 1)
        self.assertEqual(filtered.iloc[0]["movie_url"], "movie://wide")


if __name__ == "__main__":
    unittest.main()
