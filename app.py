from __future__ import annotations

from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from outfit_service import (
    AdviceResult,
    ChatResult,
    compose_weather_reply,
    generate_general_reply,
    generate_outfit_advice,
    IntentResult,
    llm_ready,
    parse_user_intent,
    stream_general_reply,
    stream_weather_reply,
)
from weather_service import (
    ForecastResult,
    LocationOption,
    WeatherServiceError,
    get_daily_forecast,
    render_weather_chart,
    search_locations,
)

load_dotenv(override=False)

st.set_page_config(
    page_title="智能天气穿搭助手",
    page_icon="🌦️",
    layout="wide",
)
CHINESE_CITY_HINTS = [
    "北京",
    "上海",
    "广州",
    "深圳",
    "杭州",
    "南京",
    "苏州",
    "成都",
    "重庆",
    "武汉",
    "西安",
    "长沙",
    "郑州",
    "天津",
    "青岛",
    "宁波",
    "厦门",
    "福州",
    "合肥",
    "昆明",
    "大连",
    "沈阳",
    "长春",
    "哈尔滨",
    "济南",
    "无锡",
]
CITY_STOPWORDS = {
    "今天",
    "明天",
    "后天",
    "未来",
    "现在",
    "最近",
    "天气",
    "气温",
    "温度",
    "穿搭",
    "穿什么",
    "怎么穿",
    "下雨",
    "会不会",
    "适合",
    "帮我",
    "看看",
    "查询",
    "查一下",
    "查查",
    "推荐",
    "通勤",
    "出门",
    "上班",
    "上学",
    "旅游",
}
WELCOME_MESSAGE = (
    "我是你的天气穿搭助手。你可以直接像聊天一样问我：\n\n"
    "- `上海明天适合穿什么？`\n"
    "- `帮我看看杭州未来 5 天的天气，并给通勤穿搭建议`\n"
    "- `北京这周会下雨吗？顺便给我一个出门建议`\n\n"
    "如果你只是想闲聊，我也可以正常回复。"
)


def ensure_state() -> None:
    if "messages" not in st.session_state:
        st.session_state["messages"] = [{"role": "assistant", "content": WELCOME_MESSAGE, "kind": "text"}]
    st.session_state.setdefault("last_location", None)


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        :root {
            --bg: #eef3f4;
            --bg-soft: #f8fbfb;
            --ink: #0d1d1a;
            --muted: #5c726d;
            --accent: #176f64;
            --accent-soft: rgba(23, 111, 100, 0.1);
            --surface: rgba(255, 255, 255, 0.84);
            --surface-strong: #ffffff;
            --border: rgba(13, 29, 26, 0.08);
            --shadow: 0 18px 48px rgba(13, 29, 26, 0.08);
        }
        @keyframes drift {
            0% { transform: translateY(0px); }
            50% { transform: translateY(-6px); }
            100% { transform: translateY(0px); }
        }
        @keyframes fadeLift {
            0% { opacity: 0; transform: translateY(18px); }
            100% { opacity: 1; transform: translateY(0); }
        }
        .stApp {
            background: radial-gradient(circle at top left, rgba(23, 111, 100, 0.08), transparent 28%),
                        linear-gradient(180deg, var(--bg-soft) 0%, var(--bg) 100%);
            color: var(--ink);
        }
        .main .block-container {
            max-width: 1180px;
            padding-top: 1.25rem;
            padding-bottom: 4rem;
        }
        p, li, label, .stMarkdown, .stCaption {
            color: var(--ink);
        }
        .hero-shell {
            padding: 2rem 2rem 1.9rem;
            border-radius: 36px;
            background: linear-gradient(135deg, rgba(255,255,255,0.95), rgba(244, 250, 249, 0.88));
            border: 1px solid var(--border);
            box-shadow: var(--shadow);
            margin-bottom: 1.2rem;
            animation: fadeLift .7s cubic-bezier(.2,.8,.2,1);
        }
        .hero-grid {
            display: grid;
            grid-template-columns: minmax(0, 1.18fr) minmax(280px, 0.82fr);
            gap: 1.4rem;
            align-items: center;
        }
        .hero-tag {
            display: inline-block;
            padding: 0.36rem 0.78rem;
            border-radius: 999px;
            font-size: 0.78rem;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            background: var(--accent-soft);
            color: var(--accent);
            font-weight: 800;
            margin-bottom: 0.85rem;
            border: 1px solid rgba(23, 111, 100, 0.08);
        }
        .hero-title {
            font-size: clamp(2.6rem, 4vw, 4.25rem);
            line-height: 0.96;
            font-weight: 800;
            color: var(--ink);
            margin: 0 0 0.75rem;
            letter-spacing: -0.06em;
            max-width: 9ch;
        }
        .hero-copy {
            max-width: 42rem;
            font-size: 1.02rem;
            line-height: 1.72;
            color: var(--muted);
            margin: 0;
        }
        .hero-foot {
            display: flex;
            gap: 1.15rem;
            flex-wrap: wrap;
            margin-top: 1.2rem;
            color: var(--muted);
            font-size: 0.86rem;
        }
        .hero-foot span {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
        }
        .hero-foot span::before {
            content: "";
            width: 0.44rem;
            height: 0.44rem;
            border-radius: 999px;
            background: linear-gradient(180deg, #30b7a3, var(--accent));
        }
        .hero-visual {
            min-height: 290px;
            display: grid;
            place-items: center;
        }
        .orbital-shell {
            width: min(100%, 330px);
            aspect-ratio: 1;
            border-radius: 50%;
            background: radial-gradient(circle at 35% 30%, rgba(255,255,255,1), rgba(239, 249, 246, 0.88) 55%, rgba(23, 111, 100, 0.1) 100%);
            border: 1px solid rgba(23, 111, 100, 0.1);
            box-shadow: 0 18px 44px rgba(13, 29, 26, 0.1);
            animation: drift 6s ease-in-out infinite;
        }
        .orbital-core {
            position: absolute;
            inset: 26%;
            border-radius: 50%;
            display: grid;
            place-items: center;
            text-align: center;
            background: rgba(255, 255, 255, 0.95);
            border: 1px solid rgba(23, 111, 100, 0.08);
        }
        .orbital-core strong {
            display: block;
            font-size: 1.65rem;
            letter-spacing: -0.05em;
            color: var(--ink);
        }
        .orbital-core span {
            font-size: 0.78rem;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: var(--muted);
        }
        .orbital-chip {
            position: absolute;
            padding: 0.48rem 0.72rem;
            border-radius: 999px;
            background: rgba(255,255,255,0.94);
            border: 1px solid rgba(23, 111, 100, 0.08);
            box-shadow: 0 8px 22px rgba(13, 29, 26, 0.08);
            color: var(--ink);
            font-size: 0.82rem;
            animation: fadeLift .8s cubic-bezier(.2,.8,.2,1);
        }
        .orbital-chip.top {
            top: 6%;
            right: 4%;
            animation-delay: .12s;
        }
        .orbital-chip.left {
            left: -2%;
            bottom: 22%;
            animation-delay: .2s;
        }
        .orbital-chip.bottom {
            right: 10%;
            bottom: 2%;
            animation-delay: .28s;
        }
        .metric-strip {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.9rem;
            margin: 0.9rem 0 0.95rem;
        }
        .metric-tile {
            padding: 1rem 1.05rem;
            border-radius: 20px;
            background: var(--surface-strong);
            border: 1px solid var(--border);
            box-shadow: 0 10px 32px rgba(12, 39, 36, 0.05);
            transition: transform .24s ease, box-shadow .24s ease, border-color .24s ease;
        }
        .metric-tile:hover {
            transform: translateY(-3px);
            border-color: rgba(19, 122, 108, 0.18);
            box-shadow: 0 16px 36px rgba(12, 39, 36, 0.08);
        }
        .metric-label {
            font-size: 0.82rem;
            color: var(--muted);
            margin-bottom: 0.22rem;
        }
        .metric-value {
            font-size: 1.46rem;
            font-weight: 800;
            color: var(--ink);
            letter-spacing: -0.04em;
        }
        .path-box {
            padding: 0.95rem 1rem;
            border-radius: 18px;
            background: rgba(255,255,255,0.96);
            border: 1px solid var(--border);
            color: var(--muted);
            word-break: break-all;
            box-shadow: 0 10px 28px rgba(12, 39, 36, 0.05);
        }
        .sample-box {
            padding: 1rem 1rem;
            border-radius: 16px;
            background: rgba(255,255,255,0.74);
            border: 1px solid var(--border);
            color: var(--muted);
            margin-bottom: 0.8rem;
            transition: transform .24s ease, border-color .24s ease, background .24s ease;
        }
        .sample-box:hover {
            transform: translateY(-2px);
            background: rgba(255,255,255,0.9);
            border-color: rgba(19, 122, 108, 0.18);
        }
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, rgba(251,255,254,0.95), rgba(241,248,247,0.98));
            border-right: 1px solid rgba(14, 29, 27, 0.06);
        }
        section[data-testid="stSidebar"] .block-container {
            padding-top: 1.3rem;
        }
        div[data-testid="stChatMessage"] {
            background: rgba(255,255,255,0.86);
            border: 1px solid var(--border);
            border-radius: 24px;
            padding: 0.35rem 0.5rem;
            margin-bottom: 0.65rem;
            box-shadow: 0 12px 34px rgba(12, 39, 36, 0.04);
            animation: fadeLift .45s cubic-bezier(.2,.8,.2,1);
        }
        div[data-testid="stChatMessage"]:hover {
            border-color: rgba(19, 122, 108, 0.12);
        }
        div[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p {
            line-height: 1.75;
        }
        div[data-testid="stChatInput"] {
            background: rgba(255,255,255,0.98);
            border: 1px solid rgba(14, 29, 27, 0.08);
            border-radius: 22px;
            box-shadow: 0 18px 40px rgba(12, 39, 36, 0.08);
        }
        div[data-testid="stChatInput"] textarea {
            font-size: 1rem !important;
        }
        div[data-testid="stChatInput"] > div {
            border: none !important;
        }
        .stButton button {
            border-radius: 999px;
            border: 1px solid rgba(14, 29, 27, 0.08);
            background: linear-gradient(180deg, #0f2a27, #122f2b);
            color: white;
            font-weight: 700;
            transition: transform .22s ease, box-shadow .22s ease, background .22s ease;
            box-shadow: 0 14px 32px rgba(10, 28, 26, 0.16);
        }
        .stButton button:hover {
            transform: translateY(-2px);
            box-shadow: 0 18px 36px rgba(10, 28, 26, 0.18);
            border-color: rgba(19, 122, 108, 0.2);
            background: linear-gradient(180deg, #12332f, #153a35);
        }
        .stButton button:focus:not(:active) {
            border-color: rgba(19, 122, 108, 0.2);
            color: white;
        }
        .stExpander {
            border: 1px solid var(--border) !important;
            border-radius: 18px !important;
            background: rgba(255,255,255,0.62) !important;
            overflow: hidden;
            box-shadow: 0 10px 28px rgba(12, 39, 36, 0.04);
        }
        .stDataFrame, div[data-testid="stImage"] img {
            border-radius: 18px !important;
        }
        div[data-testid="stImage"] img {
            box-shadow: 0 18px 42px rgba(12, 39, 36, 0.08);
            animation: fadeLift .55s cubic-bezier(.2,.8,.2,1);
        }
        [data-testid="stCaptionContainer"] p {
            color: var(--muted);
        }
        h1, h2, h3 {
            letter-spacing: -0.04em;
        }
        @media (max-width: 900px) {
            .hero-grid {
                grid-template-columns: 1fr;
            }
            .metric-strip {
                grid-template-columns: 1fr 1fr;
            }
            .hero-title {
                font-size: 2.3rem;
                max-width: 12ch;
            }
            .hero-shell {
                padding: 1.5rem 1.2rem 1.4rem;
                border-radius: 28px;
            }
            .hero-visual {
                min-height: 220px;
            }
        }
        @media (prefers-reduced-motion: reduce) {
            *, *::before, *::after {
                animation: none !important;
                transition: none !important;
                scroll-behavior: auto !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header() -> None:
    st.markdown(
        """
        <section class="hero-shell">
            <div class="hero-grid">
                <div>
                    <div class="hero-tag">Conversational Weather Copilot</div>
                    <h1 class="hero-title">对话式智能天气穿搭助手</h1>
                    <p class="hero-copy">
                        直接描述你的城市、时间和场景。我会先理解你的真实需求，再调用天气 API 查询预报，
                        最后用 LLM 给出更自然的天气判断、穿搭建议和聊天回复。
                    </p>
                    <div class="hero-foot">
                        <span>Weather API backed</span>
                        <span>LLM-driven styling</span>
                        <span>Local PNG export</span>
                    </div>
                </div>
                <div class="hero-visual">
                    <div class="orbital-shell">
                        <div class="orbital-core">
                            <div>
                                <strong>Chat First</strong>
                                <span>weather / outfit / flow</span>
                            </div>
                        </div>
                        <div class="orbital-chip top">多日天气</div>
                        <div class="orbital-chip left">场景穿搭</div>
                        <div class="orbital-chip bottom">丝滑对话</div>
                    </div>
                </div>
            </div>
        </section>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar() -> None:
    outputs_dir = Path("outputs").resolve()
    outputs_dir.mkdir(parents=True, exist_ok=True)

    with st.sidebar:
        st.subheader("助手状态")
        st.caption(f"LLM 对话：{'已启用' if llm_ready() else '未配置，走规则兜底'}")
        last_location: LocationOption | None = st.session_state.get("last_location")
        st.caption(f"最近地点：{last_location.display_name if last_location else '暂无'}")

        if st.button("清空对话", use_container_width=True):
            st.session_state["messages"] = [{"role": "assistant", "content": WELCOME_MESSAGE, "kind": "text"}]
            st.session_state["last_location"] = None
            st.rerun()

        st.markdown("### 示例提问")
        st.markdown(
            """
            <div class="sample-box">
                上海明天要下雨吗？我上班该怎么穿？
            </div>
            <div class="sample-box">
                帮我看看杭州未来 5 天天气，并给我出差穿搭建议
            </div>
            <div class="sample-box">
                我周末要去北京，气温大概怎么样？
            </div>
            """,
            unsafe_allow_html=True,
        )

        recent_exports = sorted(outputs_dir.glob("*.png"), key=lambda item: item.stat().st_mtime, reverse=True)[:5]
        st.markdown("### 最近导图")
        if recent_exports:
            for path in recent_exports:
                st.caption(path.name)
        else:
            st.caption("暂无导出的天气图")


def append_message(role: str, content: str, **extra: object) -> None:
    message = {"role": role, "content": content, **extra}
    st.session_state["messages"].append(message)


def choose_best_location(query: str, locations: list[LocationOption]) -> LocationOption:
    normalized = query.strip().lower()

    def score(location: LocationOption) -> tuple[int, int, int]:
        exact_name = int(location.name.strip().lower() == normalized)
        starts_name = int(location.name.strip().lower().startswith(normalized))
        prefer_china = int(location.country.lower() in {"china", "中国"})
        return exact_name, starts_name, prefer_china

    ranked = sorted(locations, key=score, reverse=True)
    return ranked[0]


def sanitize_location_query(value: str) -> str:
    cleaned = value.strip()
    junk_tokens = [
        "today",
        "tomorrow",
        "day after tomorrow",
        "this week",
        "weather",
        "forecast",
        "outfit",
        "wear",
        "今天",
        "明天",
        "后天",
        "这周",
        "天气",
        "穿搭",
        "穿什么",
    ]
    lowered = cleaned.lower()
    for token in junk_tokens:
        lowered = lowered.replace(token, " ")
    cleaned = " ".join(lowered.split()).strip(" ，。！？,.")
    return cleaned.title() if cleaned.isascii() else cleaned


def extract_city_candidates(message: str) -> list[str]:
    candidates: list[str] = []

    for city in CHINESE_CITY_HINTS:
        if city in message:
            candidates.append(city)

    seen: set[str] = set()
    cleaned: list[str] = []
    for item in candidates:
        candidate = item.strip()
        if not candidate or candidate in CITY_STOPWORDS:
            continue
        normalized = candidate.lower()
        if normalized in seen:
            continue
        seen.add(normalized)
        cleaned.append(candidate)
    return cleaned[:6]


def resolve_location(intent: IntentResult, user_message: str) -> tuple[LocationOption | None, str | None]:
    location_note = None
    candidate_queries: list[str] = []

    if intent.city:
        candidate_queries.append(sanitize_location_query(intent.city))
    candidate_queries.extend(extract_city_candidates(user_message))

    for candidate in candidate_queries:
        candidate = sanitize_location_query(candidate)
        if not candidate:
            continue
        locations = search_locations(candidate)
        if not locations:
            continue
        chosen = choose_best_location(candidate, locations)
        if len(locations) > 1:
            location_note = f"我按最匹配的地点为你处理：{chosen.display_name}。"
        return chosen, location_note

    last_location: LocationOption | None = st.session_state.get("last_location")
    if last_location and intent.use_last_location:
        location_note = f"这次没有识别到新的城市，我沿用了上一次的地点：{last_location.display_name}。"
        return last_location, location_note

    return None, None


def focus_to_index(focus: str) -> int | None:
    mapping = {
        "today": 0,
        "tomorrow": 1,
        "day_after_tomorrow": 2,
    }
    return mapping.get(focus)


def build_focus_summary(result: ForecastResult, focus_index: int | None) -> str | None:
    if focus_index is None or focus_index >= len(result.daily_df):
        return None

    row = result.daily_df.iloc[focus_index]
    return (
        f"{row['date'].strftime('%Y-%m-%d')} 预计 {row['weather_desc']}，"
        f"最高温 {row['temperature_2m_max']:.1f}°C，最低温 {row['temperature_2m_min']:.1f}°C，"
        f"降水概率 {int(row['precipitation_probability_max'] or 0)}%，"
        f"最大风速 {float(row['wind_speed_10m_max'] or 0):.1f} km/h。"
    )


def render_weather_details(result: ForecastResult, advice_source: str, chart_path: str) -> None:
    overview = result.overview
    st.markdown(
        f"""
        <div class="metric-strip">
            <div class="metric-tile">
                <div class="metric-label">平均最高温</div>
                <div class="metric-value">{overview['avg_high_c']}°C</div>
            </div>
            <div class="metric-tile">
                <div class="metric-label">平均最低温</div>
                <div class="metric-value">{overview['avg_low_c']}°C</div>
            </div>
            <div class="metric-tile">
                <div class="metric-label">最高降水概率</div>
                <div class="metric-value">{overview['max_precip_probability']}%</div>
            </div>
            <div class="metric-tile">
                <div class="metric-label">主导天气</div>
                <div class="metric-value">{overview['dominant_weather']}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption(f"建议来源：{'LLM 生成' if advice_source == 'llm' else '规则兜底'}")
    with st.expander("查看多日天气明细", expanded=False):
        st.dataframe(result.display_df, use_container_width=True, hide_index=True)
    st.image(chart_path, use_column_width=True)
    st.markdown(
        f'<div class="path-box">天气变化图已保存到本地：{chart_path}</div>',
        unsafe_allow_html=True,
    )


def render_messages() -> None:
    for message in st.session_state["messages"]:
        avatar = "🌦️" if message["role"] == "assistant" else "🧑"
        with st.chat_message(message["role"], avatar=avatar):
            st.markdown(message["content"])
            if message.get("kind") == "weather":
                render_weather_details(
                    message["forecast_result"],
                    message["advice_source"],
                    message["chart_path"],
                )


def build_chat_history() -> list[dict[str, str]]:
    history: list[dict[str, str]] = []
    for message in st.session_state["messages"][-8:]:
        history.append({"role": message["role"], "content": message["content"]})
    return history


def stream_text_to_placeholder(placeholder, chunks) -> str:
    content = ""
    for chunk in chunks:
        if not chunk:
            continue
        content += chunk
        placeholder.markdown(content + "▌")
    placeholder.markdown(content)
    return content


def handle_weather_message(
    user_message: str,
    intent: IntentResult,
    history: list[dict[str, str]],
    status_placeholder,
    content_placeholder,
) -> tuple[str, dict[str, object]] | None:
    try:
        status_placeholder.caption("正在查询天气数据...")
        location, location_note = resolve_location(intent, user_message)
        if not location:
            message = "我可以查天气和给穿搭建议，但这条消息里没有识别到明确城市。你直接告诉我城市名，例如：`杭州未来 3 天怎么穿？`"
            content_placeholder.markdown(message)
            status_placeholder.empty()
            return message, {"kind": "text"}

        forecast_result = get_daily_forecast(
            latitude=location.latitude,
            longitude=location.longitude,
            timezone=location.timezone,
            days=intent.days,
            location=location,
        )
        status_placeholder.caption("正在生成穿搭建议...")
        advice_result = generate_outfit_advice(
            location.display_name,
            forecast_result.summary_payload,
            user_message=user_message,
            scene=intent.scene,
            history=history,
        )
        chart_path = render_weather_chart(location.name, forecast_result.daily_df)
        focus_index = focus_to_index(intent.focus)
        focus_summary = build_focus_summary(forecast_result, focus_index)

        status_placeholder.caption("正在整理回复...")
        content = stream_text_to_placeholder(
            content_placeholder,
            stream_weather_reply(
                user_message=user_message,
                location_name=location.display_name,
                brief_summary=forecast_result.brief_summary,
                focus_summary=focus_summary,
                advice_content=advice_result.content,
                chart_path=str(chart_path),
                scene=intent.scene,
                location_note=location_note,
                history=history,
            )
        )
        status_placeholder.empty()
        st.session_state["last_location"] = location
        payload = {
            "kind": "weather",
            "forecast_result": forecast_result,
            "advice_source": advice_result.source,
            "chart_path": str(chart_path),
            "intent_reasoning": intent.reasoning,
        }
        return content, payload
    except WeatherServiceError as exc:
        message = f"这次天气查询失败了：{exc}"
        content_placeholder.markdown(message)
        status_placeholder.empty()
        return message, {"kind": "text"}
    except Exception as exc:
        message = f"处理这条天气请求时出现异常：{exc}"
        content_placeholder.markdown(message)
        status_placeholder.empty()
        return message, {"kind": "text"}


def handle_general_message(user_message: str, history: list[dict[str, str]], status_placeholder, content_placeholder) -> str:
    status_placeholder.caption("正在生成回复...")
    content = stream_text_to_placeholder(content_placeholder, stream_general_reply(user_message, history))
    status_placeholder.empty()
    return content


def main() -> None:
    ensure_state()
    inject_styles()
    render_header()
    render_sidebar()
    render_messages()

    if prompt := st.chat_input("直接问我天气、穿搭，或者普通聊天也可以"):
        append_message("user", prompt, kind="text")
        history = build_chat_history()
        with st.chat_message("assistant", avatar="🌦️"):
            status_placeholder = st.empty()
            content_placeholder = st.empty()
            status_placeholder.caption("正在理解你的需求...")
            last_location: LocationOption | None = st.session_state.get("last_location")
            intent = parse_user_intent(
                user_message=prompt,
                history=history,
                last_location_name=last_location.display_name if last_location else None,
            )
            if intent.intent == "weather":
                result = handle_weather_message(
                    prompt,
                    intent,
                    history,
                    status_placeholder,
                    content_placeholder,
                )
                if result is not None:
                    content, payload = result
                    append_message("assistant", content, **payload)
                    if payload.get("kind") == "weather":
                        render_weather_details(
                            payload["forecast_result"],
                            payload["advice_source"],
                            payload["chart_path"],
                        )
            else:
                content = handle_general_message(prompt, history, status_placeholder, content_placeholder)
                append_message("assistant", content, kind="text")
        st.rerun()


if __name__ == "__main__":
    main()
