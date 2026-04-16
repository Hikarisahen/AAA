from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import requests

matplotlib.use("Agg")
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
REQUEST_TIMEOUT = 15
DAILY_FIELDS = [
    "weather_code",
    "temperature_2m_max",
    "temperature_2m_min",
    "apparent_temperature_max",
    "apparent_temperature_min",
    "precipitation_probability_max",
    "precipitation_sum",
    "wind_speed_10m_max",
]

WEATHER_CODE_MAP = {
    0: "晴朗",
    1: "大部晴朗",
    2: "局部多云",
    3: "阴天",
    45: "雾",
    48: "冻雾",
    51: "小毛毛雨",
    53: "毛毛雨",
    55: "强毛毛雨",
    56: "冻毛毛雨",
    57: "强冻毛毛雨",
    61: "小雨",
    63: "中雨",
    65: "大雨",
    66: "冻雨",
    67: "强冻雨",
    71: "小雪",
    73: "中雪",
    75: "大雪",
    77: "雪粒",
    80: "阵雨",
    81: "强阵雨",
    82: "暴雨阵雨",
    85: "阵雪",
    86: "强阵雪",
    95: "雷暴",
    96: "雷暴伴小冰雹",
    99: "强雷暴伴冰雹",
}


class WeatherServiceError(RuntimeError):
    """Raised when upstream weather services fail."""


@dataclass(slots=True)
class LocationOption:
    name: str
    country: str
    admin1: str
    latitude: float
    longitude: float
    timezone: str

    @property
    def display_name(self) -> str:
        bits = [self.name]
        if self.admin1:
            bits.append(self.admin1)
        if self.country:
            bits.append(self.country)
        return ", ".join(bits)


@dataclass(slots=True)
class ForecastResult:
    location: LocationOption
    days: int
    daily_df: pd.DataFrame
    display_df: pd.DataFrame
    overview: dict[str, Any]
    brief_summary: str
    summary_payload: str


def search_locations(city_query: str) -> list[LocationOption]:
    query = city_query.strip()
    if not query:
        return []

    try:
        response = requests.get(
            GEOCODING_URL,
            params={
                "name": query,
                "count": 8,
                "language": "zh",
                "format": "json",
            },
            timeout=REQUEST_TIMEOUT,
        )
        response.raise_for_status()
    except requests.RequestException as exc:
        raise WeatherServiceError("地点搜索失败，请检查网络或稍后重试。") from exc

    results = response.json().get("results") or []
    locations: list[LocationOption] = []
    for item in results:
        locations.append(
            LocationOption(
                name=item.get("name", ""),
                country=item.get("country", ""),
                admin1=item.get("admin1", ""),
                latitude=float(item["latitude"]),
                longitude=float(item["longitude"]),
                timezone=item.get("timezone") or "auto",
            )
        )
    return locations


def get_daily_forecast(
    latitude: float,
    longitude: float,
    timezone: str,
    days: int,
    location: LocationOption | None = None,
) -> ForecastResult:
    try:
        response = requests.get(
            FORECAST_URL,
            params={
                "latitude": latitude,
                "longitude": longitude,
                "timezone": timezone,
                "forecast_days": days,
                "daily": ",".join(DAILY_FIELDS),
            },
            timeout=REQUEST_TIMEOUT,
        )
        response.raise_for_status()
    except requests.RequestException as exc:
        raise WeatherServiceError("天气查询失败，请稍后重试。") from exc

    daily = response.json().get("daily")
    if not daily:
        raise WeatherServiceError("天气接口返回异常，未获取到日级预报。")

    daily_df = pd.DataFrame(daily)
    if daily_df.empty:
        raise WeatherServiceError("天气接口返回为空，无法生成预报。")

    daily_df["date"] = pd.to_datetime(daily_df["time"])
    daily_df["weather_desc"] = daily_df["weather_code"].map(WEATHER_CODE_MAP).fillna("未知天气")

    numeric_columns = [
        "temperature_2m_max",
        "temperature_2m_min",
        "apparent_temperature_max",
        "apparent_temperature_min",
        "precipitation_probability_max",
        "precipitation_sum",
        "wind_speed_10m_max",
    ]
    daily_df[numeric_columns] = daily_df[numeric_columns].apply(pd.to_numeric, errors="coerce")

    overview = _build_overview(daily_df)
    location_info = location or LocationOption(
        name="当前地点",
        country="",
        admin1="",
        latitude=latitude,
        longitude=longitude,
        timezone=timezone,
    )
    summary_payload = _build_summary_payload(location_info, daily_df, overview)
    display_df = _build_display_df(daily_df)
    brief_summary = (
        f"{location_info.display_name} 未来 {days} 天预计最高温 {overview['max_high_c']}°C，"
        f"最低温 {overview['min_low_c']}°C，最高降水概率 {overview['max_precip_probability']}%，"
        f"最大风速 {overview['max_wind_speed']} km/h。"
    )

    return ForecastResult(
        location=location_info,
        days=days,
        daily_df=daily_df,
        display_df=display_df,
        overview=overview,
        brief_summary=brief_summary,
        summary_payload=summary_payload,
    )


def render_weather_chart(location_name: str, daily_df: pd.DataFrame, output_dir: str = "outputs") -> Path:
    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    chart_path = target_dir / f"{slugify(location_name)}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
    labels = daily_df["date"].dt.strftime("%m-%d")

    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "sans-serif"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax_temp = plt.subplots(figsize=(11, 5.5), dpi=160)
    ax_rain = ax_temp.twinx()

    ax_temp.plot(
        labels,
        daily_df["temperature_2m_max"],
        color="#ff6b35",
        linewidth=2.5,
        marker="o",
        label="最高温",
    )
    ax_temp.plot(
        labels,
        daily_df["temperature_2m_min"],
        color="#247ba0",
        linewidth=2.5,
        marker="o",
        label="最低温",
    )
    ax_rain.bar(
        labels,
        daily_df["precipitation_probability_max"],
        alpha=0.22,
        color="#1d4ed8",
        width=0.55,
        label="降水概率",
    )

    ax_temp.set_title(f"{location_name} 多日天气变化", fontsize=15, pad=14)
    ax_temp.set_xlabel("日期")
    ax_temp.set_ylabel("温度 (°C)")
    ax_rain.set_ylabel("降水概率 (%)")
    ax_rain.set_ylim(0, 100)

    lines_1, labels_1 = ax_temp.get_legend_handles_labels()
    lines_2, labels_2 = ax_rain.get_legend_handles_labels()
    ax_temp.legend(lines_1 + lines_2, labels_1 + labels_2, loc="upper left", frameon=False)

    for axis in (ax_temp, ax_rain):
        axis.spines["top"].set_visible(False)

    fig.tight_layout()
    fig.savefig(chart_path, bbox_inches="tight")
    plt.close(fig)
    return chart_path.resolve()


def slugify(value: str) -> str:
    text = value.strip().lower()
    characters: list[str] = []
    for char in text:
        if char.isascii() and (char.isalnum() or char in {"-", "_"}):
            characters.append(char)
        elif "\u4e00" <= char <= "\u9fff":
            characters.append(char)
        else:
            characters.append("_")
    slug = re.sub(r"_+", "_", "".join(characters)).strip("_")
    return slug or "city"


def _build_overview(daily_df: pd.DataFrame) -> dict[str, Any]:
    weather_counts = daily_df["weather_desc"].value_counts()
    top_weather = weather_counts.index[0] if not weather_counts.empty else "未知天气"
    return {
        "avg_high_c": round(float(daily_df["temperature_2m_max"].mean()), 1),
        "avg_low_c": round(float(daily_df["temperature_2m_min"].mean()), 1),
        "max_high_c": round(float(daily_df["temperature_2m_max"].max()), 1),
        "min_low_c": round(float(daily_df["temperature_2m_min"].min()), 1),
        "max_precip_probability": int(daily_df["precipitation_probability_max"].fillna(0).max()),
        "total_precipitation_mm": round(float(daily_df["precipitation_sum"].fillna(0).sum()), 1),
        "max_wind_speed": round(float(daily_df["wind_speed_10m_max"].fillna(0).max()), 1),
        "dominant_weather": top_weather,
    }


def _build_display_df(daily_df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "日期": daily_df["date"].dt.strftime("%Y-%m-%d"),
            "天气": daily_df["weather_desc"],
            "最高温(°C)": daily_df["temperature_2m_max"].round(1),
            "最低温(°C)": daily_df["temperature_2m_min"].round(1),
            "体感最高(°C)": daily_df["apparent_temperature_max"].round(1),
            "体感最低(°C)": daily_df["apparent_temperature_min"].round(1),
            "降水概率(%)": daily_df["precipitation_probability_max"].fillna(0).astype(int),
            "降水量(mm)": daily_df["precipitation_sum"].fillna(0).round(1),
            "最大风速(km/h)": daily_df["wind_speed_10m_max"].fillna(0).round(1),
        }
    )


def _build_summary_payload(
    location: LocationOption,
    daily_df: pd.DataFrame,
    overview: dict[str, Any],
) -> str:
    payload = {
        "location": {
            "name": location.name,
            "country": location.country,
            "admin1": location.admin1,
            "timezone": location.timezone,
        },
        "overview": overview,
        "daily": [
            {
                "date": row["date"].strftime("%Y-%m-%d"),
                "weather": row["weather_desc"],
                "high_c": round(float(row["temperature_2m_max"]), 1),
                "low_c": round(float(row["temperature_2m_min"]), 1),
                "feels_like_high_c": round(float(row["apparent_temperature_max"]), 1),
                "feels_like_low_c": round(float(row["apparent_temperature_min"]), 1),
                "precipitation_probability": int(row["precipitation_probability_max"] or 0),
                "precipitation_mm": round(float(row["precipitation_sum"] or 0), 1),
                "wind_speed_kmh": round(float(row["wind_speed_10m_max"] or 0), 1),
            }
            for _, row in daily_df.iterrows()
        ],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)
