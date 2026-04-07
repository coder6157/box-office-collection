from __future__ import annotations

import json
import math
import re
import shutil
from dataclasses import dataclass
from datetime import date, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urlsplit, urlunsplit

import pandas as pd
from catboost import CatBoostRegressor, Pool

ROOT_DIR = Path(__file__).resolve().parents[1]
PUBLIC_DIR = ROOT_DIR / "src/mastra" / "public"
ARTIFACTS_DIR = ROOT_DIR / "modeling" / "artifacts"
LATEST_ARTIFACT_DIR = ARTIFACTS_DIR / "latest"
MODEL_PREFIX = "final-domestic-forecast"
DEFAULT_EVALUATION_THRESHOLDS = (100_000.0, 1_000_000.0, 10_000_000.0)

DAY_BUCKETS = [
    (1, 3, "1-3"),
    (4, 7, "4-7"),
    (8, 14, "8-14"),
    (15, 28, "15-28"),
    (29, math.inf, "29+"),
]

CATEGORICAL_FEATURES = [
    "distributor",
    "release_dow",
    "current_dow",
    "genre_primary",
    "genre_secondary",
    "mpaa_rating",
]

NUMERIC_FEATURES = [
    "dataset_year",
    "observed_day",
    "week_index",
    "days_since_release",
    "observation_span_days",
    "reported_days_in_release",
    "release_date_ordinal",
    "release_week_of_year",
    "release_day_of_year",
    "release_month",
    "release_day_of_month",
    "days_to_thanksgiving",
    "is_thanksgiving_window",
    "is_christmas_corridor",
    "days_to_christmas",
    "days_to_new_year",
    "is_summer_release",
    "is_major_holiday_window",
    "school_break_proxy",
    "current_month",
    "current_day_of_month",
    "current_is_weekend",
    "release_is_weekend",
    "current_cumulative_domestic",
    "current_daily_gross",
    "opening_day_gross",
    "average_daily_gross",
    "recent_3_day_avg",
    "recent_7_day_avg",
    "recent_3_over_prev_3",
    "recent_7_over_prev_7",
    "current_vs_opening_day",
    "current_vs_prev_day",
    "max_daily_gross_so_far",
    "min_daily_gross_so_far",
    "std_daily_gross_so_far",
    "weekend_share_so_far",
    "weekend_days_so_far",
    "weekday_days_so_far",
    "current_theatres",
    "average_theatres_so_far",
    "current_gross_per_theatre",
    "cumulative_gross_per_theatre",
    "theatre_change_from_prev_day",
    "theatre_change_from_7_days",
    "pct_yesterday_current",
    "pct_last_week_current",
    "pct_yesterday_mean_3",
    "pct_last_week_mean_3",
    "days_with_last_week_signal",
    "is_animation",
    "is_family",
    "is_franchise",
    "runtime_minutes",
    "sequel_number",
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TRAINING_TARGET = "target_log_multiplier"

MOVIES_CSV_BY_YEAR = {
    2025: PUBLIC_DIR / "box_office_2025_movies.csv",
    2026: PUBLIC_DIR / "box_office_2026_movies.csv",
}

DAILY_CSV_BY_YEAR = {
    2025: PUBLIC_DIR / "box_office_2025_movie_daily.csv",
    2026: PUBLIC_DIR / "box_office_2026_movie_daily.csv",
}

MOVIE_METADATA_CSV = ROOT_DIR / "modeling" / "movie_metadata.csv"

MONTH_TO_NUMBER = {
    "Jan": 1,
    "Feb": 2,
    "Mar": 3,
    "Apr": 4,
    "May": 5,
    "Jun": 6,
    "Jul": 7,
    "Aug": 8,
    "Sep": 9,
    "Oct": 10,
    "Nov": 11,
    "Dec": 12,
}

COMP_NUMERIC_DISTANCE_FEATURES: tuple[tuple[str, float, str], ...] = (
    ("opening_weekend_total", 1.5, "log"),
    ("current_theatres", 1.0, "log"),
    ("current_gross_per_theatre", 0.9, "log"),
    ("fri_to_sat_ratio", 0.8, "linear"),
    ("sat_to_sun_ratio", 0.8, "linear"),
    ("sun_to_monday_ratio", 1.0, "linear"),
    ("weekday_hold_ratio", 0.9, "linear"),
    ("weekend_to_weekend_ratio", 1.1, "linear"),
)

COMP_TOP_K = 5


@dataclass(frozen=True)
class ForecastResult:
    predicted_final_domestic: float
    predicted_remaining_gross: float
    current_cumulative_domestic: float
    observed_day: int
    model_version: str
    comp_forecast_final_domestic: float | None = None
    comp_low_forecast_final_domestic: float | None = None
    comp_high_forecast_final_domestic: float | None = None
    comp_weighted_multiplier: float | None = None
    similar_movies: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "predicted_final_domestic": round(self.predicted_final_domestic, 2),
            "predicted_remaining_gross": round(self.predicted_remaining_gross, 2),
            "current_cumulative_domestic": round(self.current_cumulative_domestic, 2),
            "observed_day": self.observed_day,
            "model_version": self.model_version,
        }
        if self.comp_forecast_final_domestic is not None:
            payload["comp_forecast_final_domestic"] = round(self.comp_forecast_final_domestic, 2)
        if self.comp_low_forecast_final_domestic is not None:
            payload["comp_low_forecast_final_domestic"] = round(self.comp_low_forecast_final_domestic, 2)
        if self.comp_high_forecast_final_domestic is not None:
            payload["comp_high_forecast_final_domestic"] = round(self.comp_high_forecast_final_domestic, 2)
        if self.comp_weighted_multiplier is not None:
            payload["comp_weighted_multiplier"] = round(self.comp_weighted_multiplier, 4)
        payload["similar_movies"] = [
            {
                **movie,
                "similarity_score": round(float(movie["similarity_score"]), 4),
                "candidate_cumulative_domestic": round(float(movie["candidate_cumulative_domestic"]), 2),
                "candidate_final_domestic": round(float(movie["candidate_final_domestic"]), 2),
                "candidate_multiplier": round(float(movie["candidate_multiplier"]), 4),
                "weight": round(float(movie["weight"]), 4),
            }
            for movie in self.similar_movies
        ]
        return payload


def parse_currency(value: Any) -> float:
    if value is None:
        return 0.0
    text = str(value).strip()
    if not text or text == "-":
        return 0.0
    cleaned = re.sub(r"[^0-9.\-]", "", text)
    return float(cleaned) if cleaned else 0.0


def canonical_movie_url(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    split = urlsplit(text)
    return urlunsplit((split.scheme, split.netloc, split.path.rstrip("/"), "", ""))


def parse_percent(value: Any) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text == "-":
        return None
    cleaned = re.sub(r"[^0-9.\-+]", "", text.replace("%", ""))
    return float(cleaned) / 100.0


def parse_theatres(value: Any) -> float:
    if value is None:
        return 0.0
    text = str(value).strip()
    if not text or text == "-":
        return 0.0
    cleaned = re.sub(r"[^0-9.\-]", "", text)
    return float(cleaned) if cleaned else 0.0


def normalize_date_label(value: str) -> str:
    without_html = re.sub(r"<br\s*/?>.*$", "", value, flags=re.IGNORECASE)
    return " ".join(without_html.split())


def parse_date_window_parts(value: str) -> tuple[int, int, int, int]:
    normalized = normalize_date_label(str(value))
    single = re.match(r"^(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+(\d{1,2})$", normalized)
    if single:
        month = MONTH_TO_NUMBER[single.group(1)]
        day_of_month = int(single.group(2))
        return month, day_of_month, month, day_of_month

    same_month_range = re.match(
        r"^(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+(\d{1,2})-(\d{1,2})$",
        normalized,
    )
    if same_month_range:
        month = MONTH_TO_NUMBER[same_month_range.group(1)]
        start_day = int(same_month_range.group(2))
        end_day = int(same_month_range.group(3))
        return month, start_day, month, end_day

    cross_month_range = re.match(
        r"^(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+(\d{1,2})-(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+(\d{1,2})$",
        normalized,
    )
    if cross_month_range:
        start_month = MONTH_TO_NUMBER[cross_month_range.group(1)]
        start_day = int(cross_month_range.group(2))
        end_month = MONTH_TO_NUMBER[cross_month_range.group(3)]
        end_day = int(cross_month_range.group(4))
        return start_month, start_day, end_month, end_day

    raise ValueError(f"Unsupported date label: {value}")


def estimate_span_days(value: str, reference_year: int) -> int:
    special_span = re.search(r"(\d+)-Day", str(value), flags=re.IGNORECASE)
    if special_span:
        return int(special_span.group(1))

    start_month, start_day, end_month, end_day = parse_date_window_parts(value)
    start_date = date(reference_year, start_month, start_day)
    end_year = reference_year + 1 if (end_month, end_day) < (start_month, start_day) else reference_year
    end_date = date(end_year, end_month, end_day)
    return max((end_date - start_date).days + 1, 1)


def parse_partial_dates(values: Iterable[str], reference_year: int) -> list[date]:
    parsed_dates: list[date] = []
    current_year = reference_year
    previous_month_day: tuple[int, int] | None = None

    for raw_value in values:
        month, day_of_month, _, _ = parse_date_window_parts(str(raw_value))
        month_day = (month, day_of_month)
        if previous_month_day and month_day < previous_month_day:
            current_year += 1
        parsed_dates.append(date(current_year, month, day_of_month))
        previous_month_day = month_day

    return parsed_dates


def safe_ratio(numerator: float, denominator: float, default: float = 0.0) -> float:
    if denominator == 0:
        return default
    return numerator / denominator


def safe_mean(series: pd.Series) -> float:
    value = series.dropna().mean()
    return float(value) if pd.notna(value) else 0.0


def weekend_totals(history: pd.DataFrame) -> list[float]:
    totals: list[float] = []
    running_total = 0.0
    active = False
    for _, row in history.sort_values("observed_date").iterrows():
        dow = str(row["dow"])
        if dow in {"Friday", "Saturday", "Sunday"}:
            running_total += float(row["daily_gross_value"])
            active = True
            if dow == "Sunday":
                totals.append(running_total)
                running_total = 0.0
                active = False
        elif active:
            totals.append(running_total)
            running_total = 0.0
            active = False
    if active:
        totals.append(running_total)
    return totals


def first_gross_for_dow(history: pd.DataFrame, dow: str) -> float | None:
    matches = history[history["dow"] == dow]
    if matches.empty:
        return None
    return float(matches.iloc[0]["daily_gross_value"])


def is_weekend(dow: str) -> int:
    return int(dow in {"Friday", "Saturday", "Sunday"})


def bucket_for_day(observed_day: int) -> str:
    for lower, upper, label in DAY_BUCKETS:
        if lower <= observed_day <= upper:
            return label
    return DAY_BUCKETS[-1][2]


def empty_metadata_frame() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "movie_url",
            "is_animation",
            "is_family",
            "is_franchise",
            "genre_primary",
            "genre_secondary",
            "mpaa_rating",
            "runtime_minutes",
            "sequel_number",
        ]
    )


def nth_weekday_of_month(year: int, month: int, weekday: int, occurrence: int) -> date:
    current = date(year, month, 1)
    while current.weekday() != weekday:
        current = date.fromordinal(current.toordinal() + 1)

    current_ordinal = current.toordinal() + (occurrence - 1) * 7
    return date.fromordinal(current_ordinal)


def thanksgiving_date(year: int) -> date:
    return nth_weekday_of_month(year, 11, 3, 4)


def christmas_date(year: int) -> date:
    return date(year, 12, 25)


def new_year_date(year: int) -> date:
    return date(year + 1, 1, 1)


def days_between(target: date, anchor: date) -> int:
    return (target - anchor).days


def is_thanksgiving_window(release_date: date) -> int:
    return int(-7 <= days_between(thanksgiving_date(release_date.year), release_date) <= 7)


def is_christmas_corridor(release_date: date) -> int:
    return int(-14 <= days_between(christmas_date(release_date.year), release_date) <= 10)


def is_summer_release(release_date: date) -> int:
    return int(release_date.month in {5, 6, 7})


def is_major_holiday_window(release_date: date) -> int:
    return int(
        is_thanksgiving_window(release_date)
        or is_christmas_corridor(release_date)
        or is_summer_release(release_date)
    )


def school_break_proxy(release_date: date) -> int:
    summer_break = date(release_date.year, 5, 20) <= release_date <= date(release_date.year, 8, 31)
    winter_break = date(release_date.year, 12, 15) <= release_date <= date(release_date.year + 1, 1, 7)
    thanksgiving_break = is_thanksgiving_window(release_date) == 1
    return int(summer_break or winter_break or thanksgiving_break)


def broad_genre_bucket(primary: Any, secondary: Any) -> str:
    text = f"{primary or ''} {secondary or ''}".strip().lower()
    if not text or "unknown" in text:
        return "UNKNOWN"
    if "animation" in text:
        return "ANIMATION"
    if "horror" in text or "thriller" in text:
        return "HORROR_THRILLER"
    if "science fiction" in text or "sci" in text or "fantasy" in text:
        return "SCI_FI_FANTASY"
    if "action" in text or "adventure" in text:
        return "ACTION_ADVENTURE"
    if "comedy" in text:
        return "COMEDY"
    if "drama" in text or "biography" in text or "musical" in text:
        return "DRAMA_PRESTIGE"
    return "OTHER"


def family_adult_bucket(row: pd.Series | dict[str, Any]) -> str:
    is_family = float(row.get("is_family", 0.0))
    is_animation = float(row.get("is_animation", 0.0))
    return "FAMILY" if (is_family >= 0.5 or is_animation >= 0.5) else "ADULT"


def release_corridor_bucket(row: pd.Series | dict[str, Any]) -> str:
    if int(row.get("is_thanksgiving_window", 0)) == 1:
        return "THANKSGIVING"
    if int(row.get("is_christmas_corridor", 0)) == 1:
        return "CHRISTMAS"
    if int(row.get("is_summer_release", 0)) == 1:
        return "SUMMER"
    return "STANDARD"


def opening_scale_band(row: pd.Series | dict[str, Any]) -> str:
    opening_scale = float(row.get("opening_weekend_total", 0.0) or row.get("opening_day_gross", 0.0))
    if opening_scale < 1_000_000:
        return "MICRO"
    if opening_scale < 10_000_000:
        return "PLATFORM"
    if opening_scale < 25_000_000:
        return "MID"
    if opening_scale < 50_000_000:
        return "WIDE"
    return "EVENT"


def distributor_bucket(distributor: Any) -> str:
    text = str(distributor or "").strip().lower()
    if not text or text == "unknown":
        return "UNKNOWN"
    major_tokens = [
        "disney",
        "universal",
        "warner",
        "paramount",
        "sony",
        "amazon mgm",
        "20th century",
        "lionsgate",
    ]
    specialty_tokens = [
        "a24",
        "neon",
        "searchlight",
        "focus",
        "sony pictures classics",
        "bleecker",
    ]
    if any(token in text for token in major_tokens):
        return "MAJOR"
    if any(token in text for token in specialty_tokens):
        return "SPECIALTY"
    return "INDEPENDENT"


def theatre_band(value: Any) -> str:
    theatres = float(value or 0.0)
    if theatres < 500:
        return "LIMITED"
    if theatres < 2000:
        return "PLATFORM"
    if theatres < 3500:
        return "WIDE"
    return "SATURATION"


def load_master_frame(csv_path: Path, dataset_year: int) -> pd.DataFrame:
    frame = pd.read_csv(csv_path)
    frame["movie_url"] = frame["movie_url"].map(canonical_movie_url)
    frame["dataset_year"] = dataset_year
    frame["final_domestic_gross"] = frame["domestic_gross"].map(parse_currency)
    frame["distributor"] = frame["distributor"].fillna("UNKNOWN").replace("", "UNKNOWN")
    return frame[
        [
            "movie_url",
            "movie_name",
            "distributor",
            "final_domestic_gross",
            "dataset_year",
        ]
    ].copy()


def load_metadata_frame(csv_path: Path = MOVIE_METADATA_CSV) -> pd.DataFrame:
    if not csv_path.exists():
        return empty_metadata_frame()

    frame = pd.read_csv(csv_path)
    if frame.empty:
        return empty_metadata_frame()

    required_columns = set(empty_metadata_frame().columns)
    missing_columns = required_columns - set(frame.columns)
    if missing_columns:
        raise ValueError(f"movie metadata CSV missing columns: {', '.join(sorted(missing_columns))}")

    frame = frame[list(empty_metadata_frame().columns)].copy()
    frame["movie_url"] = frame["movie_url"].map(canonical_movie_url)
    frame = frame.drop_duplicates(subset=["movie_url"], keep="first").reset_index(drop=True)
    for numeric_column in ["is_animation", "is_family", "is_franchise", "runtime_minutes", "sequel_number"]:
        frame[numeric_column] = frame[numeric_column].fillna(0).astype(float)
    for categorical_column in ["genre_primary", "genre_secondary", "mpaa_rating"]:
        frame[categorical_column] = frame[categorical_column].fillna("UNKNOWN").replace("", "UNKNOWN")
    return frame


def load_daily_frame(csv_path: Path, dataset_year: int) -> pd.DataFrame:
    frame = pd.read_csv(csv_path)
    frame["movie_url"] = frame["movie_url"].map(canonical_movie_url)
    frame["dataset_year"] = dataset_year
    frame["distributor"] = frame["distributor"].fillna("UNKNOWN").replace("", "UNKNOWN")

    def normalize_row(row: pd.Series) -> pd.Series:
        is_aggregate = "-" in str(row["date"]) or str(row["dow"]).strip().isdigit()
        row = row.copy()
        row["observation_span_days"] = estimate_span_days(str(row["date"]), dataset_year)
        row["reported_days_in_release"] = parse_theatres(row["dow"]) if str(row["dow"]).strip().isdigit() else 0.0
        row["observation_kind"] = "AGGREGATE" if is_aggregate else "DAILY"
        if is_aggregate:
            row["daily_gross_value"] = parse_currency(row["theatres"])
            row["pct_yesterday_value"] = None
            row["pct_last_week_value"] = parse_percent(row["daily_gross"])
            row["theatres_value"] = parse_theatres(row["pct_yesterday"])
            row["dow"] = "AGGREGATE"
        else:
            row["daily_gross_value"] = parse_currency(row["daily_gross"])
            row["pct_yesterday_value"] = parse_percent(row["pct_yesterday"])
            row["pct_last_week_value"] = parse_percent(row["pct_last_week"])
            row["theatres_value"] = parse_theatres(row["theatres"])
        return row

    frame = frame.apply(normalize_row, axis=1)

    groups: list[pd.DataFrame] = []
    for _, group in frame.groupby("movie_url", sort=False):
        prepared = group.copy()
        prepared["observed_date"] = pd.to_datetime(
            parse_partial_dates(prepared["date"].astype(str).tolist(), dataset_year)
        )
        prepared = prepared.sort_values(["observed_date", "movie_url"]).reset_index(drop=True)
        prepared["day_index"] = range(1, len(prepared) + 1)
        groups.append(prepared)

    result = pd.concat(groups, ignore_index=True)
    return result


def build_feature_row(history_frame: pd.DataFrame, dataset_year: int) -> dict[str, Any]:
    if history_frame.empty:
        raise ValueError("History frame cannot be empty")

    history = history_frame.sort_values("observed_date").reset_index(drop=True)
    current_row = history.iloc[-1]
    first_row = history.iloc[0]
    release_date = first_row["observed_date"].date()

    grosses = history["daily_gross_value"].astype(float)
    theatres = history["theatres_value"].astype(float)
    pct_yesterday = history["pct_yesterday_value"].astype(float)
    pct_last_week = history["pct_last_week_value"].astype(float)
    weekend_mask = history["dow"].map(is_weekend).astype(bool)

    observed_day = int(len(history))
    current_cumulative = float(grosses.sum())
    current_gross = float(grosses.iloc[-1])
    opening_day_gross = float(grosses.iloc[0])
    previous_day_gross = float(grosses.iloc[-2]) if observed_day >= 2 else opening_day_gross
    friday_gross = first_gross_for_dow(history, "Friday")
    saturday_gross = first_gross_for_dow(history, "Saturday")
    sunday_gross = first_gross_for_dow(history, "Sunday")
    monday_gross = first_gross_for_dow(history, "Monday")
    opening_weekend = history[history["dow"].isin(["Friday", "Saturday", "Sunday"])].head(3)
    opening_weekend_total = float(opening_weekend["daily_gross_value"].sum()) if not opening_weekend.empty else 0.0
    weekday_grosses = grosses[~weekend_mask]
    weekday_avg = safe_mean(weekday_grosses) if not weekday_grosses.empty else current_gross
    weekend_history_totals = weekend_totals(history)
    opening_weekend_avg = safe_ratio(opening_weekend_total, float(len(opening_weekend)), current_gross)
    weekday_hold_ratio = safe_ratio(weekday_avg, opening_weekend_avg, 1.0)
    weekend_to_weekend_ratio = (
        safe_ratio(weekend_history_totals[-1], weekend_history_totals[0], 1.0)
        if weekend_history_totals
        else 1.0
    )

    recent_3 = grosses.tail(min(3, observed_day))
    recent_7 = grosses.tail(min(7, observed_day))
    previous_3 = grosses.iloc[-6:-3] if observed_day >= 6 else recent_3
    previous_7 = grosses.iloc[-14:-7] if observed_day >= 14 else recent_7

    current_theatres = float(theatres.iloc[-1]) if not theatres.empty else 0.0
    previous_theatres = float(theatres.iloc[-2]) if observed_day >= 2 else current_theatres
    theatres_7_days_ago = float(theatres.iloc[-8]) if observed_day >= 8 else current_theatres

    feature_row = {
        "dataset_year": dataset_year,
        "observed_day": observed_day,
        "week_index": math.ceil(observed_day / 7),
        "days_since_release": observed_day - 1,
        "observation_span_days": float(current_row["observation_span_days"]),
        "reported_days_in_release": float(current_row["reported_days_in_release"]),
        "release_date_ordinal": float(release_date.toordinal()),
        "release_week_of_year": int(release_date.isocalendar().week),
        "release_day_of_year": int(release_date.timetuple().tm_yday),
        "release_month": int(first_row["observed_date"].month),
        "release_day_of_month": int(first_row["observed_date"].day),
        "days_to_thanksgiving": float(days_between(thanksgiving_date(release_date.year), release_date)),
        "is_thanksgiving_window": is_thanksgiving_window(release_date),
        "is_christmas_corridor": is_christmas_corridor(release_date),
        "days_to_christmas": float(days_between(christmas_date(release_date.year), release_date)),
        "days_to_new_year": float(days_between(new_year_date(release_date.year), release_date)),
        "is_summer_release": is_summer_release(release_date),
        "is_major_holiday_window": is_major_holiday_window(release_date),
        "school_break_proxy": school_break_proxy(release_date),
        "current_month": int(current_row["observed_date"].month),
        "current_day_of_month": int(current_row["observed_date"].day),
        "current_is_weekend": max(is_weekend(str(current_row["dow"])), int(float(current_row["observation_span_days"]) > 1)),
        "release_is_weekend": max(is_weekend(str(first_row["dow"])), int(float(first_row["observation_span_days"]) > 1)),
        "current_cumulative_domestic": current_cumulative,
        "current_daily_gross": current_gross,
        "opening_day_gross": opening_day_gross,
        "average_daily_gross": current_cumulative / observed_day,
        "recent_3_day_avg": float(recent_3.mean()),
        "recent_7_day_avg": float(recent_7.mean()),
        "recent_3_over_prev_3": safe_ratio(float(recent_3.mean()), float(previous_3.mean()), 1.0),
        "recent_7_over_prev_7": safe_ratio(float(recent_7.mean()), float(previous_7.mean()), 1.0),
        "current_vs_opening_day": safe_ratio(current_gross, opening_day_gross, 1.0),
        "current_vs_prev_day": safe_ratio(current_gross, previous_day_gross, 1.0),
        "opening_weekend_total": opening_weekend_total,
        "fri_to_sat_ratio": safe_ratio(saturday_gross or opening_day_gross, friday_gross or opening_day_gross, 1.0),
        "sat_to_sun_ratio": safe_ratio(sunday_gross or current_gross, saturday_gross or current_gross, 1.0),
        "sun_to_monday_ratio": safe_ratio(monday_gross or current_gross, sunday_gross or current_gross, 1.0),
        "weekday_avg_so_far": weekday_avg,
        "weekday_hold_ratio": weekday_hold_ratio,
        "weekend_to_weekend_ratio": weekend_to_weekend_ratio,
        "weekend_to_weekday_ratio": safe_ratio(opening_weekend_avg, weekday_avg, 1.0),
        "max_daily_gross_so_far": float(grosses.max()),
        "min_daily_gross_so_far": float(grosses.min()),
        "std_daily_gross_so_far": float(grosses.std(ddof=0)) if observed_day > 1 else 0.0,
        "weekend_share_so_far": safe_ratio(float(grosses[weekend_mask].sum()), current_cumulative, 0.0),
        "weekend_days_so_far": int(weekend_mask.sum()),
        "weekday_days_so_far": observed_day - int(weekend_mask.sum()),
        "current_theatres": current_theatres,
        "average_theatres_so_far": float(theatres.mean()) if not theatres.empty else 0.0,
        "current_gross_per_theatre": safe_ratio(current_gross, current_theatres, 0.0),
        "cumulative_gross_per_theatre": safe_ratio(current_cumulative, current_theatres, 0.0),
        "theatre_change_from_prev_day": current_theatres - previous_theatres,
        "theatre_change_from_7_days": current_theatres - theatres_7_days_ago,
        "pct_yesterday_current": float(current_row["pct_yesterday_value"])
        if pd.notna(current_row["pct_yesterday_value"])
        else 0.0,
        "pct_last_week_current": float(current_row["pct_last_week_value"])
        if pd.notna(current_row["pct_last_week_value"])
        else 0.0,
        "pct_yesterday_mean_3": safe_mean(pct_yesterday.tail(min(3, observed_day))),
        "pct_last_week_mean_3": safe_mean(pct_last_week.tail(min(3, observed_day))),
        "days_with_last_week_signal": int(pct_last_week.notna().sum()),
        "is_animation": float(current_row.get("is_animation", 0.0)),
        "is_family": float(current_row.get("is_family", 0.0)),
        "is_franchise": float(current_row.get("is_franchise", 0.0)),
        "runtime_minutes": float(current_row.get("runtime_minutes", 0.0)),
        "sequel_number": float(current_row.get("sequel_number", 0.0)),
        "distributor": str(current_row["distributor"] or "UNKNOWN"),
        "release_dow": str(first_row["dow"] or "UNKNOWN"),
        "current_dow": str(current_row["dow"] or "UNKNOWN"),
        "genre_primary": str(current_row.get("genre_primary", "UNKNOWN") or "UNKNOWN"),
        "genre_secondary": str(current_row.get("genre_secondary", "UNKNOWN") or "UNKNOWN"),
        "mpaa_rating": str(current_row.get("mpaa_rating", "UNKNOWN") or "UNKNOWN"),
    }
    return feature_row


def build_rolling_examples(master_frame: pd.DataFrame, daily_frame: pd.DataFrame, dataset_year: int) -> pd.DataFrame:
    joined = daily_frame.merge(
        master_frame[
            [
                "movie_url",
                "movie_name",
                "distributor",
                "final_domestic_gross",
                "is_animation",
                "is_family",
                "is_franchise",
                "genre_primary",
                "genre_secondary",
                "mpaa_rating",
                "runtime_minutes",
                "sequel_number",
            ]
        ],
        on="movie_url",
        how="inner",
        suffixes=("", "_master"),
    )
    rows: list[dict[str, Any]] = []

    for movie_url, group in joined.groupby("movie_url", sort=False):
        history = group.sort_values("observed_date").reset_index(drop=True)
        final_domestic = float(history["final_domestic_gross"].iloc[0])
        first_observed_date = pd.Timestamp(history["observed_date"].iloc[0])
        distributor = str(history["distributor_master"].iloc[0] or history["distributor"].iloc[0] or "UNKNOWN")

        if final_domestic <= 0:
            continue

        history = history.copy()
        history["distributor"] = distributor
        for column in [
            "is_animation",
            "is_family",
            "is_franchise",
            "genre_primary",
            "genre_secondary",
            "mpaa_rating",
            "runtime_minutes",
            "sequel_number",
        ]:
            master_column = f"{column}_master"
            if master_column in history.columns:
                history[column] = history[master_column]

        for end_index in range(1, len(history) + 1):
            partial_history = history.iloc[:end_index].copy()
            feature_row = build_feature_row(partial_history, dataset_year)
            effective_final_domestic = max(final_domestic, feature_row["current_cumulative_domestic"])
            feature_row.update(
                {
                    "movie_url": movie_url,
                    "movie_name": str(history["movie_name"].iloc[0]),
                    "first_observed_date": first_observed_date.isoformat(),
                    "observed_date": pd.Timestamp(partial_history["observed_date"].iloc[-1]).isoformat(),
                    "final_domestic_gross": final_domestic,
                    TRAINING_TARGET: math.log(
                        safe_ratio(
                            effective_final_domestic,
                            feature_row["current_cumulative_domestic"],
                            1.0,
                        )
                    ),
                    "day_bucket": bucket_for_day(int(feature_row["observed_day"])),
                }
            )
            rows.append(feature_row)

    rolling_frame = pd.DataFrame(rows)
    if rolling_frame.empty:
        raise ValueError(f"No rolling examples were built for {dataset_year}")
    return rolling_frame


def build_training_frames() -> dict[int, pd.DataFrame]:
    frames: dict[int, pd.DataFrame] = {}
    metadata_frame = load_metadata_frame()
    for dataset_year in (2025, 2026):
        master_frame = load_master_frame(MOVIES_CSV_BY_YEAR[dataset_year], dataset_year).merge(
            metadata_frame,
            on="movie_url",
            how="left",
        )
        for numeric_column in ["is_animation", "is_family", "is_franchise", "runtime_minutes", "sequel_number"]:
            master_frame[numeric_column] = master_frame[numeric_column].fillna(0.0)
        for categorical_column in ["genre_primary", "genre_secondary", "mpaa_rating"]:
            master_frame[categorical_column] = master_frame[categorical_column].fillna("UNKNOWN").replace("", "UNKNOWN")
        daily_frame = load_daily_frame(DAILY_CSV_BY_YEAR[dataset_year], dataset_year)
        frames[dataset_year] = build_rolling_examples(master_frame, daily_frame, dataset_year)
    return frames


@lru_cache(maxsize=1)
def load_comp_reference_frame() -> pd.DataFrame:
    metadata_frame = load_metadata_frame()
    master_frame = load_master_frame(MOVIES_CSV_BY_YEAR[2025], 2025).merge(
        metadata_frame,
        on="movie_url",
        how="left",
    )
    for numeric_column in ["is_animation", "is_family", "is_franchise", "runtime_minutes", "sequel_number"]:
        master_frame[numeric_column] = master_frame[numeric_column].fillna(0.0)
    for categorical_column in ["genre_primary", "genre_secondary", "mpaa_rating"]:
        master_frame[categorical_column] = master_frame[categorical_column].fillna("UNKNOWN").replace("", "UNKNOWN")
    daily_frame = load_daily_frame(DAILY_CSV_BY_YEAR[2025], 2025)
    return build_rolling_examples(master_frame, daily_frame, 2025)


@lru_cache(maxsize=1)
def load_metadata_lookup() -> dict[str, dict[str, Any]]:
    frame = load_metadata_frame()
    if frame.empty:
        return {}
    return {
        str(row["movie_url"]): row.to_dict()
        for _, row in frame.iterrows()
    }


def split_movies_chronologically(rolling_frame: pd.DataFrame) -> tuple[set[str], set[str]]:
    first_seen = (
        rolling_frame.groupby("movie_url", as_index=False)
        .agg(first_observed_date=("first_observed_date", "first"))
        .sort_values(["first_observed_date", "movie_url"])
        .reset_index(drop=True)
    )
    if len(first_seen) < 2:
        raise ValueError("Need at least two movies to create train/validation splits")

    train_count = max(1, min(len(first_seen) - 1, int(math.floor(len(first_seen) * 0.8))))
    train_urls = set(first_seen.iloc[:train_count]["movie_url"])
    validation_urls = set(first_seen.iloc[train_count:]["movie_url"])
    return train_urls, validation_urls


def mean_absolute_percentage_error(actual: pd.Series, predicted: pd.Series) -> float:
    valid = actual > 0
    if not valid.any():
        return 0.0
    return float(((actual[valid] - predicted[valid]).abs() / actual[valid]).mean())


def filter_predictions_by_min_final_domestic(
    predictions: pd.DataFrame,
    min_final_domestic: float,
) -> pd.DataFrame:
    if min_final_domestic <= 0:
        return predictions.copy()
    return predictions[predictions["final_domestic_gross"] >= float(min_final_domestic)].copy()


def numeric_distance(left: float, right: float, mode: str) -> float:
    if mode == "log":
        return abs(math.log1p(max(left, 0.0)) - math.log1p(max(right, 0.0)))
    return abs(left - right)


def categorical_penalty(left: Any, right: Any, penalty: float) -> float:
    left_text = str(left or "").strip()
    right_text = str(right or "").strip()
    if not left_text or not right_text or "UNKNOWN" in {left_text, right_text}:
        return 0.0
    return 0.0 if left_text == right_text else penalty


def stage_one_comp_filter(
    query_row: dict[str, Any],
    reference_frame: pd.DataFrame,
    query_movie_url: str,
    top_k: int,
) -> pd.DataFrame:
    canonical_query_movie_url = canonical_movie_url(query_movie_url)
    candidate_frame = reference_frame[
        (reference_frame["movie_url"] != canonical_query_movie_url)
        & (reference_frame["day_bucket"] == bucket_for_day(int(query_row["observed_day"])))
    ].copy()

    if candidate_frame.empty:
        return candidate_frame

    query_corridor_bucket = release_corridor_bucket(query_row)
    query_scale_band = opening_scale_band(query_row)
    query_distributor_bucket = distributor_bucket(query_row.get("distributor"))
    query_theatre_band = theatre_band(query_row.get("current_theatres", 0.0))

    candidate_frame["corridor_bucket"] = candidate_frame.apply(release_corridor_bucket, axis=1)
    candidate_frame["scale_band"] = candidate_frame.apply(opening_scale_band, axis=1)
    candidate_frame["distributor_bucket"] = candidate_frame["distributor"].map(distributor_bucket)
    candidate_frame["theatre_band"] = candidate_frame["current_theatres"].map(theatre_band)

    strict_filtered = candidate_frame[
        (candidate_frame["corridor_bucket"] == query_corridor_bucket)
        & (candidate_frame["scale_band"] == query_scale_band)
        & (candidate_frame["distributor_bucket"] == query_distributor_bucket)
        & (candidate_frame["theatre_band"] == query_theatre_band)
    ].copy()

    if len(strict_filtered) >= top_k:
        return strict_filtered

    relaxed_filtered = candidate_frame[
        (candidate_frame["corridor_bucket"] == query_corridor_bucket)
        & (candidate_frame["scale_band"] == query_scale_band)
        & (candidate_frame["theatre_band"] == query_theatre_band)
    ].copy()

    if len(relaxed_filtered) >= top_k:
        return relaxed_filtered

    broad_filtered = candidate_frame[
        (candidate_frame["corridor_bucket"] == query_corridor_bucket)
        & (candidate_frame["scale_band"] == query_scale_band)
    ].copy()
    if len(broad_filtered) >= top_k:
        return broad_filtered

    if not relaxed_filtered.empty:
        return relaxed_filtered
    if not broad_filtered.empty:
        return broad_filtered
    return candidate_frame[candidate_frame["scale_band"] == query_scale_band].copy()


def similarity_distance(query_row: dict[str, Any], candidate_row: pd.Series) -> float:
    distance = 0.0
    for column, weight, mode in COMP_NUMERIC_DISTANCE_FEATURES:
        distance += weight * numeric_distance(float(query_row.get(column, 0.0)), float(candidate_row[column]), mode)
    distance += 0.2 * abs(int(query_row.get("observed_day", 0)) - int(candidate_row["observed_day"]))
    return distance


def build_comp_reasons(query_row: dict[str, Any], candidate_row: pd.Series) -> list[str]:
    reasons: list[str] = []

    if release_corridor_bucket(candidate_row) == release_corridor_bucket(query_row):
        reasons.append("same release corridor")
    if opening_scale_band(candidate_row) == opening_scale_band(query_row):
        reasons.append("same opening scale band")
    if distributor_bucket(candidate_row.get("distributor")) == distributor_bucket(query_row.get("distributor")):
        reasons.append("same distributor band")
    if theatre_band(candidate_row.get("current_theatres")) == theatre_band(query_row.get("current_theatres")):
        reasons.append("same theatre band")

    opening_gap = numeric_distance(
        float(query_row.get("opening_weekend_total", 0.0)),
        float(candidate_row.get("opening_weekend_total", 0.0)),
        "log",
    )
    if opening_gap < 0.2:
        reasons.append("opening weekend close")

    theatre_gap = numeric_distance(
        float(query_row.get("current_theatres", 0.0)),
        float(candidate_row.get("current_theatres", 0.0)),
        "log",
    )
    if theatre_gap < 0.2:
        reasons.append("screen count close")

    gpt_gap = numeric_distance(
        float(query_row.get("current_gross_per_theatre", 0.0)),
        float(candidate_row.get("current_gross_per_theatre", 0.0)),
        "log",
    )
    if gpt_gap < 0.25:
        reasons.append("gross per theatre close")

    weekend_shape_close = (
        abs(float(query_row.get("fri_to_sat_ratio", 1.0)) - float(candidate_row.get("fri_to_sat_ratio", 1.0))) < 0.15
        and abs(float(query_row.get("sat_to_sun_ratio", 1.0)) - float(candidate_row.get("sat_to_sun_ratio", 1.0))) < 0.15
    )
    if weekend_shape_close:
        reasons.append("similar weekend shape")

    if abs(float(query_row.get("sun_to_monday_ratio", 1.0)) - float(candidate_row.get("sun_to_monday_ratio", 1.0))) < 0.15:
        reasons.append("similar Sunday-to-Monday hold")

    if abs(float(query_row.get("weekday_hold_ratio", 1.0)) - float(candidate_row.get("weekday_hold_ratio", 1.0))) < 0.15:
        reasons.append("similar weekday hold")

    if abs(float(query_row.get("weekend_to_weekend_ratio", 1.0)) - float(candidate_row.get("weekend_to_weekend_ratio", 1.0))) < 0.2:
        reasons.append("similar weekend-to-weekend hold")

    return reasons


def find_similar_movie_comps(
    query_feature_row: dict[str, Any],
    reference_frame: pd.DataFrame,
    query_movie_url: str,
    top_k: int = COMP_TOP_K,
) -> tuple[float | None, float | None, float | None, tuple[dict[str, Any], ...]]:
    candidate_frame = stage_one_comp_filter(query_feature_row, reference_frame, query_movie_url, top_k)
    if candidate_frame.empty:
        return None, None, None, ()

    candidate_frame["similarity_distance"] = candidate_frame.apply(
        lambda row: similarity_distance(query_feature_row, row),
        axis=1,
    )
    candidate_frame["similarity_score"] = candidate_frame["similarity_distance"].map(lambda value: math.exp(-value))
    candidate_frame["candidate_multiplier"] = candidate_frame["final_domestic_gross"] / candidate_frame["current_cumulative_domestic"].clip(lower=1.0)
    top_candidates = candidate_frame.sort_values(
        ["similarity_distance", "movie_name", "observed_day"],
        ascending=[True, True, True],
    ).drop_duplicates(subset=["movie_url"], keep="first").head(top_k)

    total_score = float(top_candidates["similarity_score"].sum())
    if total_score <= 0:
        return None, None, None, ()

    similar_movies: list[dict[str, Any]] = []
    weighted_multiplier = 0.0
    for _, candidate in top_candidates.iterrows():
        weight = float(candidate["similarity_score"]) / total_score
        multiplier = float(candidate["candidate_multiplier"])
        weighted_multiplier += multiplier * weight
        similar_movies.append(
            {
                "movie_name": str(candidate["movie_name"]),
                "movie_url": str(candidate["movie_url"]),
                "observed_day": int(candidate["observed_day"]),
                "similarity_score": float(candidate["similarity_score"]),
                "candidate_cumulative_domestic": float(candidate["current_cumulative_domestic"]),
                "candidate_final_domestic": float(candidate["final_domestic_gross"]),
                "candidate_multiplier": multiplier,
                "weight": weight,
                "corridor_bucket": str(candidate.get("corridor_bucket", "UNKNOWN")),
                "scale_band": str(candidate.get("scale_band", "UNKNOWN")),
                "distributor_bucket": str(candidate.get("distributor_bucket", "UNKNOWN")),
                "theatre_band": str(candidate.get("theatre_band", "UNKNOWN")),
                "why_similar": build_comp_reasons(query_feature_row, candidate),
            }
        )

    low_multiplier = float(top_candidates["candidate_multiplier"].min()) if not top_candidates.empty else None
    high_multiplier = float(top_candidates["candidate_multiplier"].max()) if not top_candidates.empty else None

    return weighted_multiplier, low_multiplier, high_multiplier, tuple(similar_movies)


def apply_model(model: CatBoostRegressor, rolling_frame: pd.DataFrame) -> pd.DataFrame:
    predictions = rolling_frame.copy()
    pool = Pool(predictions[FEATURE_COLUMNS], cat_features=CATEGORICAL_FEATURES)
    predicted_log_multiplier = model.predict(pool)
    predictions["predicted_log_multiplier"] = predicted_log_multiplier
    predictions["predicted_final_domestic"] = (
        predictions["current_cumulative_domestic"] * predictions["predicted_log_multiplier"].map(math.exp)
    )
    predictions["predicted_final_domestic"] = predictions[
        ["current_cumulative_domestic", "predicted_final_domestic"]
    ].max(axis=1)
    predictions["predicted_remaining_gross"] = (
        predictions["predicted_final_domestic"] - predictions["current_cumulative_domestic"]
    ).clip(lower=0.0)
    predictions["ape"] = (
        (predictions["final_domestic_gross"] - predictions["predicted_final_domestic"]).abs()
        / predictions["final_domestic_gross"]
    )
    return predictions


def summarize_predictions(predictions: pd.DataFrame) -> dict[str, Any]:
    bucket_rows = []
    for _, _, label in DAY_BUCKETS:
        bucket_frame = predictions[predictions["day_bucket"] == label]
        if bucket_frame.empty:
            continue
        bucket_rows.append(
            {
                "bucket": label,
                "examples": int(len(bucket_frame)),
                "movies": int(bucket_frame["movie_url"].nunique()),
                "mape": mean_absolute_percentage_error(
                    bucket_frame["final_domestic_gross"],
                    bucket_frame["predicted_final_domestic"],
                ),
            }
        )

    return {
        "examples": int(len(predictions)),
        "movies": int(predictions["movie_url"].nunique()),
        "overall_mape": mean_absolute_percentage_error(
            predictions["final_domestic_gross"],
            predictions["predicted_final_domestic"],
        ),
        "day_bucket_metrics": bucket_rows,
    }


def summarize_predictions_with_thresholds(
    predictions: pd.DataFrame,
    evaluation_thresholds: Iterable[float] = DEFAULT_EVALUATION_THRESHOLDS,
) -> dict[str, Any]:
    summary = summarize_predictions(predictions)
    filtered_summaries = []
    for threshold in evaluation_thresholds:
        filtered_frame = filter_predictions_by_min_final_domestic(predictions, threshold)
        filtered_summary = summarize_predictions(filtered_frame)
        filtered_summary["min_final_domestic"] = float(threshold)
        filtered_summaries.append(filtered_summary)
    summary["filtered_metrics"] = filtered_summaries
    return summary


def save_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def save_artifact_bundle(
    model: CatBoostRegressor,
    metadata: dict[str, Any],
    validation_predictions: pd.DataFrame,
    holdout_predictions: pd.DataFrame,
    artifact_dir: Path,
) -> None:
    artifact_dir.mkdir(parents=True, exist_ok=True)
    model.save_model(artifact_dir / "model.cbm")
    save_json(artifact_dir / "metadata.json", metadata)
    validation_predictions.to_csv(artifact_dir / "validation_predictions.csv", index=False)
    holdout_predictions.to_csv(artifact_dir / "holdout_predictions.csv", index=False)


def train_model(
    min_final_domestic_train: float = 0.0,
    evaluation_thresholds: Iterable[float] = DEFAULT_EVALUATION_THRESHOLDS,
) -> dict[str, Any]:
    rolling_frames = build_training_frames()
    train_urls, validation_urls = split_movies_chronologically(rolling_frames[2025])

    train_frame = rolling_frames[2025][rolling_frames[2025]["movie_url"].isin(train_urls)].reset_index(drop=True)
    validation_frame = rolling_frames[2025][
        rolling_frames[2025]["movie_url"].isin(validation_urls)
    ].reset_index(drop=True)
    holdout_frame = rolling_frames[2026].reset_index(drop=True)

    if min_final_domestic_train > 0:
        train_frame = filter_predictions_by_min_final_domestic(train_frame, min_final_domestic_train)

    if train_frame.empty:
        raise ValueError("Training frame is empty after applying min_final_domestic_train filter")

    model = CatBoostRegressor(
        loss_function="RMSE",
        eval_metric="RMSE",
        iterations=400,
        depth=6,
        learning_rate=0.05,
        random_seed=42,
        l2_leaf_reg=5.0,
        allow_writing_files=False,
        verbose=False,
    )

    train_pool = Pool(train_frame[FEATURE_COLUMNS], label=train_frame[TRAINING_TARGET], cat_features=CATEGORICAL_FEATURES)
    validation_pool = Pool(
        validation_frame[FEATURE_COLUMNS],
        label=validation_frame[TRAINING_TARGET],
        cat_features=CATEGORICAL_FEATURES,
    )
    model.fit(train_pool, eval_set=validation_pool, use_best_model=True, verbose=False)

    validation_predictions = apply_model(model, validation_frame)
    holdout_predictions = apply_model(model, holdout_frame)

    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    model_version = f"{MODEL_PREFIX}-{timestamp}"
    version_dir = ARTIFACTS_DIR / model_version

    metrics = {
        "validation": summarize_predictions_with_thresholds(validation_predictions, evaluation_thresholds),
        "holdout_2026": summarize_predictions_with_thresholds(holdout_predictions, evaluation_thresholds),
    }

    metadata = {
        "model_version": model_version,
        "created_at": datetime.now().isoformat(),
        "feature_columns": FEATURE_COLUMNS,
        "categorical_features": CATEGORICAL_FEATURES,
        "normalization": {
            "currency": "strip non-numeric characters and parse as float dollars",
            "percent": "convert percent strings like +4% to decimal floats",
            "theatres": "strip commas and parse as float screen count",
            "dates": "strip HTML suffixes and infer rollover year when month/day resets",
        },
        "training": {
            "train_movies": len(train_urls),
            "validation_movies": len(validation_urls),
            "train_examples": int(len(train_frame)),
            "validation_examples": int(len(validation_frame)),
            "holdout_examples": int(len(holdout_frame)),
            "split_strategy": "2025 movies sorted by first_observed_date, earliest 80 percent for train and latest 20 percent for validation",
            "target": "log(final_domestic_gross / current_cumulative_domestic)",
            "min_final_domestic_train": float(min_final_domestic_train),
            "evaluation_thresholds": [float(threshold) for threshold in evaluation_thresholds],
        },
        "metrics": metrics,
    }

    save_artifact_bundle(model, metadata, validation_predictions, holdout_predictions, version_dir)

    if LATEST_ARTIFACT_DIR.exists():
        shutil.rmtree(LATEST_ARTIFACT_DIR)
    shutil.copytree(version_dir, LATEST_ARTIFACT_DIR)

    return {
        "artifact_dir": str(version_dir),
        "latest_artifact_dir": str(LATEST_ARTIFACT_DIR),
        "model_version": model_version,
        "metrics": metrics,
    }


def load_artifact(artifact_dir: Path) -> tuple[CatBoostRegressor, dict[str, Any]]:
    metadata = json.loads((artifact_dir / "metadata.json").read_text(encoding="utf-8"))
    model = CatBoostRegressor()
    model.load_model(artifact_dir / "model.cbm")
    return model, metadata


def frame_from_inference_payload(payload: dict[str, Any]) -> pd.DataFrame:
    daily_rows = payload.get("daily_rows")
    if not isinstance(daily_rows, list) or not daily_rows:
        raise ValueError("Payload must include a non-empty daily_rows array")

    reference_year = int(payload.get("reference_year", datetime.now().year))
    canonical_url = canonical_movie_url(payload.get("movie_url", "UNKNOWN"))
    metadata_row = load_metadata_lookup().get(canonical_url, {})
    frame = pd.DataFrame(daily_rows)
    required_columns = {
        "date",
        "dow",
        "daily_gross",
        "pct_yesterday",
        "pct_last_week",
        "theatres",
    }
    missing_columns = required_columns - set(frame.columns)
    if missing_columns:
        raise ValueError(f"daily_rows missing columns: {', '.join(sorted(missing_columns))}")

    frame["movie_name"] = payload.get("movie_name", "UNKNOWN")
    frame["movie_url"] = canonical_url
    frame["distributor"] = payload.get("distributor", "UNKNOWN")
    frame["is_animation"] = float(payload.get("is_animation", metadata_row.get("is_animation", 0.0)))
    frame["is_family"] = float(payload.get("is_family", metadata_row.get("is_family", 0.0)))
    frame["is_franchise"] = float(payload.get("is_franchise", metadata_row.get("is_franchise", 0.0)))
    frame["runtime_minutes"] = float(payload.get("runtime_minutes", metadata_row.get("runtime_minutes", 0.0)))
    frame["sequel_number"] = float(payload.get("sequel_number", metadata_row.get("sequel_number", 0.0)))
    frame["genre_primary"] = payload.get("genre_primary", metadata_row.get("genre_primary", "UNKNOWN")) or "UNKNOWN"
    frame["genre_secondary"] = payload.get("genre_secondary", metadata_row.get("genre_secondary", "UNKNOWN")) or "UNKNOWN"
    frame["mpaa_rating"] = payload.get("mpaa_rating", metadata_row.get("mpaa_rating", "UNKNOWN")) or "UNKNOWN"

    def normalize_row(row: pd.Series) -> pd.Series:
        is_aggregate = "-" in str(row["date"]) or str(row["dow"]).strip().isdigit()
        row = row.copy()
        row["observation_span_days"] = estimate_span_days(str(row["date"]), reference_year)
        row["reported_days_in_release"] = parse_theatres(row["dow"]) if str(row["dow"]).strip().isdigit() else 0.0
        row["observation_kind"] = "AGGREGATE" if is_aggregate else "DAILY"
        if is_aggregate:
            row["daily_gross_value"] = parse_currency(row["theatres"])
            row["pct_yesterday_value"] = None
            row["pct_last_week_value"] = parse_percent(row["daily_gross"])
            row["theatres_value"] = parse_theatres(row["pct_yesterday"])
            row["dow"] = "AGGREGATE"
        else:
            row["daily_gross_value"] = parse_currency(row["daily_gross"])
            row["pct_yesterday_value"] = parse_percent(row["pct_yesterday"])
            row["pct_last_week_value"] = parse_percent(row["pct_last_week"])
            row["theatres_value"] = parse_theatres(row["theatres"])
        return row

    frame = frame.apply(normalize_row, axis=1)
    frame["observed_date"] = pd.to_datetime(parse_partial_dates(frame["date"].astype(str).tolist(), reference_year))
    frame = frame.sort_values("observed_date").reset_index(drop=True)
    return frame


def predict_from_payload(payload: dict[str, Any], artifact_dir: Path = LATEST_ARTIFACT_DIR) -> ForecastResult:
    model, metadata = load_artifact(artifact_dir)
    inference_frame = frame_from_inference_payload(payload)
    dataset_year = int(payload.get("reference_year", datetime.now().year))
    feature_row = build_feature_row(inference_frame, dataset_year)
    feature_frame = pd.DataFrame([[feature_row[column] for column in metadata["feature_columns"]]], columns=metadata["feature_columns"])
    pool = Pool(feature_frame, cat_features=metadata["categorical_features"])
    predicted_log_multiplier = float(model.predict(pool)[0])
    current_cumulative = float(feature_row["current_cumulative_domestic"])
    predicted_final = max(current_cumulative, current_cumulative * math.exp(predicted_log_multiplier))
    predicted_remaining = max(predicted_final - current_cumulative, 0.0)
    comp_weighted_multiplier, comp_low_multiplier, comp_high_multiplier, similar_movies = find_similar_movie_comps(
        feature_row,
        load_comp_reference_frame(),
        canonical_movie_url(payload.get("movie_url", "")),
    )
    comp_forecast_final = None
    comp_low_forecast_final = None
    comp_high_forecast_final = None
    if comp_weighted_multiplier is not None:
        comp_forecast_final = max(current_cumulative, current_cumulative * comp_weighted_multiplier)
    if comp_low_multiplier is not None:
        comp_low_forecast_final = max(current_cumulative, current_cumulative * comp_low_multiplier)
    if comp_high_multiplier is not None:
        comp_high_forecast_final = max(current_cumulative, current_cumulative * comp_high_multiplier)
    return ForecastResult(
        predicted_final_domestic=predicted_final,
        predicted_remaining_gross=predicted_remaining,
        current_cumulative_domestic=current_cumulative,
        observed_day=int(feature_row["observed_day"]),
        model_version=str(metadata["model_version"]),
        comp_forecast_final_domestic=comp_forecast_final,
        comp_low_forecast_final_domestic=comp_low_forecast_final,
        comp_high_forecast_final_domestic=comp_high_forecast_final,
        comp_weighted_multiplier=comp_weighted_multiplier,
        similar_movies=similar_movies,
    )
