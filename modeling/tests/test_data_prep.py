from __future__ import annotations

import math
import unittest

import pandas as pd

from modeling.final_domestic_forecast import (
    build_feature_row,
    build_rolling_examples,
    canonical_movie_url,
    christmas_date,
    frame_from_inference_payload,
    find_similar_movie_comps,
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

    def test_build_feature_row_derives_comp_signals(self) -> None:
        history = pd.DataFrame(
            [
                {
                    "date": "Apr 4",
                    "dow": "Friday",
                    "daily_gross": "$100",
                    "pct_yesterday": "-",
                    "pct_last_week": "-",
                    "theatres": "100",
                    "movie_name": "Weekend Example",
                    "movie_url": "example://weekend",
                    "distributor": "Test Studio",
                    "daily_gross_value": 100.0,
                    "pct_yesterday_value": None,
                    "pct_last_week_value": None,
                    "theatres_value": 100.0,
                    "observation_span_days": 1.0,
                    "reported_days_in_release": 0.0,
                    "observed_date": pd.Timestamp("2025-04-04"),
                },
                {
                    "date": "Apr 5",
                    "dow": "Saturday",
                    "daily_gross": "$120",
                    "pct_yesterday": "+20%",
                    "pct_last_week": "-",
                    "theatres": "100",
                    "movie_name": "Weekend Example",
                    "movie_url": "example://weekend",
                    "distributor": "Test Studio",
                    "daily_gross_value": 120.0,
                    "pct_yesterday_value": 0.2,
                    "pct_last_week_value": None,
                    "theatres_value": 100.0,
                    "observation_span_days": 1.0,
                    "reported_days_in_release": 0.0,
                    "observed_date": pd.Timestamp("2025-04-05"),
                },
                {
                    "date": "Apr 6",
                    "dow": "Sunday",
                    "daily_gross": "$90",
                    "pct_yesterday": "-25%",
                    "pct_last_week": "-",
                    "theatres": "100",
                    "movie_name": "Weekend Example",
                    "movie_url": "example://weekend",
                    "distributor": "Test Studio",
                    "daily_gross_value": 90.0,
                    "pct_yesterday_value": -0.25,
                    "pct_last_week_value": None,
                    "theatres_value": 100.0,
                    "observation_span_days": 1.0,
                    "reported_days_in_release": 0.0,
                    "observed_date": pd.Timestamp("2025-04-06"),
                },
                {
                    "date": "Apr 7",
                    "dow": "Monday",
                    "daily_gross": "$30",
                    "pct_yesterday": "-66.7%",
                    "pct_last_week": "-",
                    "theatres": "100",
                    "movie_name": "Weekend Example",
                    "movie_url": "example://weekend",
                    "distributor": "Test Studio",
                    "daily_gross_value": 30.0,
                    "pct_yesterday_value": -0.667,
                    "pct_last_week_value": None,
                    "theatres_value": 100.0,
                    "observation_span_days": 1.0,
                    "reported_days_in_release": 0.0,
                    "observed_date": pd.Timestamp("2025-04-07"),
                },
            ]
        )

        feature_row = build_feature_row(history, 2025)

        self.assertEqual(feature_row["opening_weekend_total"], 310.0)
        self.assertAlmostEqual(feature_row["fri_to_sat_ratio"], 1.2)
        self.assertAlmostEqual(feature_row["sat_to_sun_ratio"], 0.75)
        self.assertAlmostEqual(feature_row["sun_to_monday_ratio"], 1 / 3)
        self.assertAlmostEqual(feature_row["weekday_avg_so_far"], 30.0)
        self.assertAlmostEqual(feature_row["weekday_hold_ratio"], 30.0 / (310.0 / 3.0))
        self.assertAlmostEqual(feature_row["weekend_to_weekend_ratio"], 1.0)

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

    def test_inference_payload_uses_metadata_lookup_when_fields_missing(self) -> None:
        payload = {
            "movie_name": "Zootopia 2",
            "distributor": "Walt Disney Studios Motion Pictures",
            "movie_url": "https://www.boxofficemojo.com/release/rl2303754241/?ref_=bo_yld_table_5",
            "reference_year": 2025,
            "daily_rows": [
                {
                    "date": "Nov 26",
                    "dow": "Wednesday",
                    "daily_gross": "$38,497,734",
                    "pct_yesterday": "-",
                    "pct_last_week": "-",
                    "theatres": "4,000",
                }
            ],
        }

        frame = frame_from_inference_payload(payload)

        self.assertEqual(float(frame.iloc[0]["is_animation"]), 1.0)
        self.assertEqual(float(frame.iloc[0]["is_family"]), 1.0)
        self.assertEqual(float(frame.iloc[0]["is_franchise"]), 1.0)
        self.assertEqual(str(frame.iloc[0]["genre_primary"]), "Animation")
        self.assertEqual(str(frame.iloc[0]["genre_secondary"]), "Adventure")
        self.assertEqual(str(frame.iloc[0]["mpaa_rating"]), "PG")
        self.assertEqual(float(frame.iloc[0]["runtime_minutes"]), 102.0)
        self.assertEqual(float(frame.iloc[0]["sequel_number"]), 2.0)

    def test_find_similar_movie_comps_prefers_closest_profile(self) -> None:
        query = {
            "observed_day": 7,
            "opening_day_gross": 400_000.0,
            "opening_weekend_total": 1_000_000.0,
            "current_theatres": 500.0,
            "current_gross_per_theatre": 500.0,
            "fri_to_sat_ratio": 1.1,
            "sat_to_sun_ratio": 0.8,
            "sun_to_monday_ratio": 0.35,
            "weekday_hold_ratio": 0.45,
            "weekend_to_weekend_ratio": 1.0,
            "is_summer_release": 0,
            "is_thanksgiving_window": 0,
            "is_christmas_corridor": 1,
            "is_animation": 0.0,
            "is_family": 0.0,
            "genre_primary": "Thriller",
            "genre_secondary": "Drama",
            "distributor": "Lionsgate",
        }
        reference = pd.DataFrame(
            [
                {
                    "movie_name": "Closest",
                    "movie_url": "movie://closest",
                    "observed_day": 7,
                    "day_bucket": "4-7",
                    "opening_day_gross": 390_000.0,
                    "opening_weekend_total": 1_050_000.0,
                    "current_cumulative_domestic": 1_250_000.0,
                    "current_theatres": 520.0,
                    "current_gross_per_theatre": 510.0,
                    "fri_to_sat_ratio": 1.08,
                    "sat_to_sun_ratio": 0.82,
                    "sun_to_monday_ratio": 0.36,
                    "weekday_hold_ratio": 0.43,
                    "weekend_to_weekend_ratio": 1.0,
                    "release_month": 12,
                    "is_thanksgiving_window": 0,
                    "is_christmas_corridor": 1,
                    "is_summer_release": 0,
                    "is_animation": 0.0,
                    "is_family": 0.0,
                    "genre_primary": "Thriller",
                    "genre_secondary": "Drama",
                    "distributor": "Lionsgate",
                    "final_domestic_gross": 2_500_000.0,
                },
                {
                    "movie_name": "Wrong Bucket",
                    "movie_url": "movie://wrong-bucket",
                    "observed_day": 7,
                    "day_bucket": "4-7",
                    "opening_day_gross": 410_000.0,
                    "opening_weekend_total": 1_020_000.0,
                    "current_cumulative_domestic": 1_300_000.0,
                    "current_theatres": 530.0,
                    "current_gross_per_theatre": 505.0,
                    "fri_to_sat_ratio": 1.12,
                    "sat_to_sun_ratio": 0.81,
                    "sun_to_monday_ratio": 0.34,
                    "weekday_hold_ratio": 0.47,
                    "weekend_to_weekend_ratio": 1.0,
                    "release_month": 12,
                    "is_thanksgiving_window": 0,
                    "is_christmas_corridor": 1,
                    "is_summer_release": 0,
                    "is_animation": 0.0,
                    "is_family": 0.0,
                    "genre_primary": "Thriller",
                    "genre_secondary": "Drama",
                    "distributor": "A24",
                    "final_domestic_gross": 2_600_000.0,
                },
                {
                    "movie_name": "Less Close",
                    "movie_url": "movie://less-close",
                    "observed_day": 7,
                    "day_bucket": "4-7",
                    "opening_day_gross": 900_000.0,
                    "opening_weekend_total": 4_500_000.0,
                    "current_cumulative_domestic": 1_900_000.0,
                    "current_theatres": 1300.0,
                    "current_gross_per_theatre": 280.0,
                    "fri_to_sat_ratio": 0.82,
                    "sat_to_sun_ratio": 0.58,
                    "sun_to_monday_ratio": 0.12,
                    "weekday_hold_ratio": 0.18,
                    "weekend_to_weekend_ratio": 1.0,
                    "release_month": 12,
                    "is_thanksgiving_window": 0,
                    "is_christmas_corridor": 1,
                    "is_summer_release": 0,
                    "is_animation": 0.0,
                    "is_family": 0.0,
                    "genre_primary": "Thriller",
                    "genre_secondary": "Drama",
                    "distributor": "Lionsgate",
                    "final_domestic_gross": 2_700_000.0,
                },
            ]
        )

        weighted_multiplier, low_multiplier, high_multiplier, similar_movies = find_similar_movie_comps(
            query,
            reference,
            "movie://query",
            top_k=2,
        )

        self.assertIsNotNone(weighted_multiplier)
        self.assertIsNotNone(low_multiplier)
        self.assertIsNotNone(high_multiplier)
        self.assertEqual(similar_movies[0]["movie_name"], "Closest")
        self.assertEqual(len(similar_movies), 2)
        self.assertTrue(all(movie["distributor_bucket"] == "MAJOR" for movie in similar_movies))
        self.assertNotIn("Wrong Bucket", [movie["movie_name"] for movie in similar_movies])
        self.assertGreater(similar_movies[0]["similarity_score"], similar_movies[1]["similarity_score"])
        self.assertLessEqual(low_multiplier, weighted_multiplier)
        self.assertGreaterEqual(high_multiplier, weighted_multiplier)

    def test_find_similar_movie_comps_excludes_same_movie_after_url_canonicalization(self) -> None:
        query = {
            "observed_day": 7,
            "opening_weekend_total": 60_000_000.0,
            "current_theatres": 4000.0,
            "current_gross_per_theatre": 5000.0,
            "fri_to_sat_ratio": 0.95,
            "sat_to_sun_ratio": 0.7,
            "sun_to_monday_ratio": 0.2,
            "weekday_hold_ratio": 0.35,
            "weekend_to_weekend_ratio": 1.0,
            "is_summer_release": 0,
            "is_thanksgiving_window": 1,
            "is_christmas_corridor": 0,
            "distributor": "Walt Disney Studios Motion Pictures",
        }
        reference = pd.DataFrame(
            [
                {
                    "movie_name": "Same Movie",
                    "movie_url": "https://www.boxofficemojo.com/release/rl2303754241",
                    "observed_day": 7,
                    "day_bucket": "4-7",
                    "opening_weekend_total": 60_000_000.0,
                    "current_cumulative_domestic": 170_000_000.0,
                    "current_theatres": 4000.0,
                    "current_gross_per_theatre": 5000.0,
                    "fri_to_sat_ratio": 0.95,
                    "sat_to_sun_ratio": 0.7,
                    "sun_to_monday_ratio": 0.2,
                    "weekday_hold_ratio": 0.35,
                    "weekend_to_weekend_ratio": 1.0,
                    "is_thanksgiving_window": 1,
                    "is_christmas_corridor": 0,
                    "is_summer_release": 0,
                    "distributor": "Walt Disney Studios Motion Pictures",
                    "final_domestic_gross": 430_000_000.0,
                },
                {
                    "movie_name": "Other Movie",
                    "movie_url": "movie://other",
                    "observed_day": 7,
                    "day_bucket": "4-7",
                    "opening_weekend_total": 58_000_000.0,
                    "current_cumulative_domestic": 160_000_000.0,
                    "current_theatres": 3950.0,
                    "current_gross_per_theatre": 4900.0,
                    "fri_to_sat_ratio": 0.96,
                    "sat_to_sun_ratio": 0.71,
                    "sun_to_monday_ratio": 0.19,
                    "weekday_hold_ratio": 0.34,
                    "weekend_to_weekend_ratio": 1.0,
                    "is_thanksgiving_window": 1,
                    "is_christmas_corridor": 0,
                    "is_summer_release": 0,
                    "distributor": "Walt Disney Studios Motion Pictures",
                    "final_domestic_gross": 390_000_000.0,
                },
            ]
        )

        _, _, _, similar_movies = find_similar_movie_comps(
            query,
            reference,
            "https://www.boxofficemojo.com/release/rl2303754241/?ref_=bo_yld_table_5",
            top_k=2,
        )

        self.assertEqual([movie["movie_name"] for movie in similar_movies], ["Other Movie"])


if __name__ == "__main__":
    unittest.main()
