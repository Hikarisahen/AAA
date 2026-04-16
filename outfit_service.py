from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Iterator

from dotenv import load_dotenv
from openai import OpenAI


@dataclass(slots=True)
class AdviceResult:
    content: str
    source: str


@dataclass(slots=True)
class ChatResult:
    content: str
    source: str


@dataclass(slots=True)
class IntentResult:
    intent: str
    city: str | None
    days: int
    focus: str
    scene: str | None
    use_last_location: bool
    reasoning: str


def llm_ready() -> bool:
    load_dotenv(override=False)
    base_url = os.getenv("OPENAI_BASE_URL", "").strip()
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    model = os.getenv("OPENAI_MODEL", "").strip()
    return bool(base_url and api_key and model)


def parse_user_intent(
    user_message: str,
    history: list[dict[str, str]] | None = None,
    last_location_name: str | None = None,
) -> IntentResult:
    fallback_result = _fallback_parse_user_intent(user_message, last_location_name)

    if not llm_ready():
        return fallback_result

    try:
        messages = _build_intent_messages(user_message, history or [], last_location_name)
        completion = _chat_completion(
            purpose="intent_parse",
            temperature=0.1,
            messages=messages,
        )
        raw_content = completion.choices[0].message.content if completion.choices else ""
        payload = _extract_json_object(raw_content)
        if not isinstance(payload, dict):
            raise ValueError("intent payload is not json")

        intent = str(payload.get("intent", "chat")).strip().lower()
        city = payload.get("city")
        city_text = str(city).strip() if city not in {None, "", "null", "None"} else None
        days = _normalize_days(payload.get("days", 5))
        focus = str(payload.get("focus", "none")).strip().lower()
        if focus not in {"today", "tomorrow", "day_after_tomorrow", "week", "none"}:
            focus = "none"
        scene = payload.get("scene")
        scene_text = str(scene).strip() if scene not in {None, "", "null", "None"} else None
        use_last_location = bool(payload.get("use_last_location", False))
        reasoning = str(payload.get("reasoning", "")).strip() or "模型完成了意图识别。"

        if intent not in {"weather", "chat"}:
            intent = "chat"

        return IntentResult(
            intent=intent,
            city=city_text,
            days=days,
            focus=focus,
            scene=scene_text,
            use_last_location=use_last_location,
            reasoning=reasoning,
        )
    except Exception:
        return fallback_result


def generate_outfit_advice(
    location_name: str,
    forecast_summary: str,
    user_message: str = "",
    scene: str | None = None,
    history: list[dict[str, str]] | None = None,
) -> AdviceResult:
    fallback_content = _generate_fallback_advice(location_name, forecast_summary, scene=scene)

    if not llm_ready():
        return AdviceResult(content=fallback_content, source="fallback_rules")

    try:
        messages = _build_outfit_messages(
            location_name=location_name,
            forecast_summary=forecast_summary,
            user_message=user_message,
            scene=scene,
            history=history or [],
        )
        completion = _chat_completion(
            purpose="outfit_advice",
            temperature=0.4,
            messages=messages,
        )
        content = completion.choices[0].message.content if completion.choices else ""
        if not content or not content.strip():
            raise ValueError("LLM returned empty content")
        return AdviceResult(content=content.strip(), source="llm")
    except Exception:
        return AdviceResult(content=fallback_content, source="fallback_rules")


def compose_weather_reply(
    user_message: str,
    location_name: str,
    brief_summary: str,
    focus_summary: str | None,
    advice_content: str,
    chart_path: str,
    scene: str | None = None,
    location_note: str | None = None,
    history: list[dict[str, str]] | None = None,
) -> ChatResult:
    fallback_content = _build_fallback_weather_reply(
        location_name=location_name,
        brief_summary=brief_summary,
        focus_summary=focus_summary,
        advice_content=advice_content,
        chart_path=chart_path,
        location_note=location_note,
        scene=scene,
    )

    if not llm_ready():
        return ChatResult(content=fallback_content, source="fallback_rules")

    try:
        messages = _build_weather_reply_messages(
            user_message=user_message,
            location_name=location_name,
            brief_summary=brief_summary,
            focus_summary=focus_summary,
            advice_content=advice_content,
            chart_path=chart_path,
            scene=scene,
            location_note=location_note,
            history=history or [],
        )
        completion = _chat_completion(
            purpose="weather_reply",
            temperature=0.6,
            messages=messages,
        )
        content = completion.choices[0].message.content if completion.choices else ""
        if not content or not content.strip():
            raise ValueError("LLM returned empty weather content")
        return ChatResult(content=content.strip(), source="llm")
    except Exception:
        return ChatResult(content=fallback_content, source="fallback_rules")


def generate_general_reply(user_message: str, history: list[dict[str, str]]) -> ChatResult:
    fallback_content = _fallback_general_reply(user_message)

    if not llm_ready():
        return ChatResult(content=fallback_content, source="fallback_rules")

    try:
        messages = _build_general_chat_messages(history)
        completion = _chat_completion(
            purpose="general_chat",
            temperature=0.7,
            messages=messages,
        )
        content = completion.choices[0].message.content if completion.choices else ""
        if not content or not content.strip():
            raise ValueError("LLM returned empty chat content")
        return ChatResult(content=content.strip(), source="llm")
    except Exception:
        return ChatResult(content=fallback_content, source="fallback_rules")


def stream_general_reply(user_message: str, history: list[dict[str, str]]) -> Iterator[str]:
    fallback_content = _fallback_general_reply(user_message)
    messages = _build_general_chat_messages(history)
    return _stream_text_response(
        purpose="general_chat",
        temperature=0.7,
        messages=messages,
        fallback_content=fallback_content,
    )


def stream_weather_reply(
    user_message: str,
    location_name: str,
    brief_summary: str,
    focus_summary: str | None,
    advice_content: str,
    chart_path: str,
    scene: str | None = None,
    location_note: str | None = None,
    history: list[dict[str, str]] | None = None,
) -> Iterator[str]:
    fallback_content = _build_fallback_weather_reply(
        location_name=location_name,
        brief_summary=brief_summary,
        focus_summary=focus_summary,
        advice_content=advice_content,
        chart_path=chart_path,
        location_note=location_note,
        scene=scene,
    )
    messages = _build_weather_reply_messages(
        user_message=user_message,
        location_name=location_name,
        brief_summary=brief_summary,
        focus_summary=focus_summary,
        advice_content=advice_content,
        chart_path=chart_path,
        scene=scene,
        location_note=location_note,
        history=history or [],
    )
    return _stream_text_response(
        purpose="weather_reply",
        temperature=0.6,
        messages=messages,
        fallback_content=fallback_content,
    )


def _build_fallback_weather_reply(
    location_name: str,
    brief_summary: str,
    focus_summary: str | None,
    advice_content: str,
    chart_path: str,
    location_note: str | None,
    scene: str | None,
) -> str:
    parts: list[str] = []
    if location_note:
        parts.append(location_note)
    if focus_summary:
        parts.append(f"先看你这次更关心的时段：{focus_summary}")
    parts.append(f"{location_name} 的整体天气情况是：{brief_summary}")
    if scene:
        parts.append(f"我会按“{scene}”这个场景来给你搭配建议。")
    parts.append(f"结合天气，我给你的穿搭建议如下：\n\n{advice_content}")
    parts.append(f"天气变化图已经保存到本地：`{chart_path}`")
    return "\n\n".join(parts)


def _fallback_general_reply(user_message: str) -> str:
    normalized = user_message.strip().lower()

    if any(token in normalized for token in ["你好", "hello", "hi", "嗨"]):
        return "你好，我在。你可以直接问我天气、穿搭，或者就当普通助手和我聊天。"
    if any(token in normalized for token in ["谢谢", "thanks", "thank you"]):
        return "不客气。如果你接下来想查天气、安排出行或搭配衣服，直接告诉我城市和时间就行。"
    if any(token in normalized for token in ["你是谁", "你能做什么", "help", "怎么用"]):
        return (
            "我现在支持两类对话：一类是普通聊天，另一类是天气+穿搭助手模式。"
            "例如你可以问“杭州明天要不要带伞”或“北京未来 5 天怎么穿”。"
        )
    return "可以继续聊。若你想切到天气模式，直接告诉我城市、时间和场景，例如“上海明天上班穿什么”。"


def _generate_fallback_advice(location_name: str, forecast_summary: str, scene: str | None = None) -> str:
    payload = _safe_load_summary(forecast_summary)
    overview = payload.get("overview", {})

    avg_high = float(overview.get("avg_high_c", 22))
    min_low = float(overview.get("min_low_c", 16))
    max_rain = int(overview.get("max_precip_probability", 0))
    max_wind = float(overview.get("max_wind_speed", 0))
    dominant_weather = overview.get("dominant_weather", "天气多变")
    temp_range = avg_high - min_low

    tops = "短袖、透气衬衫为主"
    bottoms = "轻薄长裤或基础休闲裤"
    outerwear = "可不额外带外套"
    shoes = "透气运动鞋或轻便休闲鞋"
    rain_gear = "可不必专门准备雨具"
    caution_parts = [f"未来几天以{dominant_weather}为主"]

    if avg_high >= 30:
        tops = "以速干短袖、轻薄衬衫为主，尽量选择透气面料"
        bottoms = "短裤或轻薄长裤都可以，优先透气和活动方便"
        outerwear = "室外通常不需要外套，室内空调强时备一件薄防晒外套"
        shoes = "透气跑鞋、网面运动鞋更合适"
        caution_parts.append("中午外出注意防晒和补水")
    elif avg_high >= 22:
        tops = "短袖、薄衬衫或轻针织都合适"
        bottoms = "休闲长裤、牛仔裤或长裙都比较稳妥"
        outerwear = "早晚可备一件薄外套，室内外切换更从容"
    elif avg_high >= 14:
        tops = "长袖打底或卫衣更稳妥"
        bottoms = "长裤优先，注意面料保暖性"
        outerwear = "建议带一件轻薄夹克、针织开衫或风衣"
        shoes = "包裹性更好的运动鞋或休闲鞋"
    else:
        tops = "保暖打底和针织层叠更合适"
        bottoms = "保暖长裤优先，怕冷可以增加秋裤或打底裤"
        outerwear = "建议穿厚外套、大衣或羽绒类单品"
        shoes = "保暖、防风的鞋子更稳妥"
        caution_parts.append("早晚温差和体感偏冷，注意防寒")

    if temp_range >= 10:
        outerwear = outerwear.replace("可不", "建议别").replace("不需要", "准备一件备用更稳")
        caution_parts.append("昼夜温差较大，建议分层穿搭")

    if max_rain >= 60:
        rain_gear = "建议随身带折叠伞，包里可备防泼水外层"
        shoes = "优先防滑鞋底的运动鞋，尽量避免容易进水的鞋款"
        caution_parts.append("降水概率较高，通勤尽量考虑防水和防滑")
    elif max_rain >= 30:
        rain_gear = "备一把轻便雨伞更稳妥"

    if max_wind >= 35:
        caution_parts.append("风力偏大，外套尽量选择防风款")

    scene_prefix = f"这次我按“{scene}”场景来给建议。" if scene else ""
    caution = "；".join(caution_parts) + "。"
    return (
        f"## 总体建议\n"
        f"{scene_prefix}\n"
        f"{location_name} 未来几天气温在 {min_low:.1f}°C 到 {avg_high:.1f}°C 区间波动，"
        f"建议以舒适、分层、可应对天气变化的穿搭为主。\n\n"
        f"## 上装\n{tops}。\n\n"
        f"## 下装\n{bottoms}。\n\n"
        f"## 外套\n{outerwear}。\n\n"
        f"## 鞋子\n{shoes}。\n\n"
        f"## 雨具\n{rain_gear}。\n\n"
        f"## 注意事项\n{caution}"
    )


def _safe_load_summary(forecast_summary: str) -> dict[str, Any]:
    try:
        payload = json.loads(forecast_summary)
        if isinstance(payload, dict):
            return payload
    except json.JSONDecodeError:
        pass
    return {}


def _build_client() -> OpenAI:
    load_dotenv(override=False)
    return OpenAI(
        base_url=os.getenv("OPENAI_BASE_URL", "").strip(),
        api_key=os.getenv("OPENAI_API_KEY", "").strip(),
        timeout=20.0,
        max_retries=1,
    )


def _get_model() -> str:
    load_dotenv(override=False)
    return os.getenv("OPENAI_MODEL", "").strip()


def _chat_completion(purpose: str, temperature: float, messages: list[dict[str, str]], stream: bool = False):
    _log_llm_request(purpose=purpose, temperature=temperature, messages=messages, stream=stream)
    return _build_client().chat.completions.create(
        model=_get_model(),
        temperature=temperature,
        messages=messages,
        stream=stream,
    )


def _log_llm_request(
    purpose: str,
    temperature: float,
    messages: list[dict[str, str]],
    stream: bool = False,
) -> None:
    load_dotenv(override=False)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    base_url = os.getenv("OPENAI_BASE_URL", "").strip() or "(empty)"
    model = _get_model() or "(empty)"
    print(
        f"[LLM] {timestamp} purpose={purpose} model={model} temperature={temperature} "
        f"stream={stream} base_url={base_url}"
    )
    print(f"[LLM] messages={len(messages)}")
    for index, message in enumerate(messages, start=1):
        role = message.get("role", "unknown")
        content = str(message.get("content", ""))
        compact = re.sub(r"\s+", " ", content).strip()
        snippet = compact[:240] + ("..." if len(compact) > 240 else "")
        print(f"[LLM] {index}. role={role} content={snippet}")


def _stream_text_response(
    purpose: str,
    temperature: float,
    messages: list[dict[str, str]],
    fallback_content: str,
) -> Iterator[str]:
    if not llm_ready():
        yield fallback_content
        return

    try:
        stream = _chat_completion(
            purpose=purpose,
            temperature=temperature,
            messages=messages,
            stream=True,
        )
        has_output = False
        for chunk in stream:
            if not getattr(chunk, "choices", None):
                continue
            delta = getattr(chunk.choices[0], "delta", None)
            piece = getattr(delta, "content", None) if delta else None
            if piece:
                has_output = True
                yield piece
        if not has_output:
            raise ValueError("LLM returned empty stream")
    except Exception:
        yield fallback_content


def _history_to_text(history: list[dict[str, str]]) -> str:
    if not history:
        return "无"
    return "\n".join(f"{item['role']}: {item['content']}" for item in history[-8:])


def _build_intent_messages(
    user_message: str,
    history: list[dict[str, str]],
    last_location_name: str | None,
) -> list[dict[str, str]]:
    history_text = _history_to_text(history)
    return [
        {
            "role": "system",
            "content": (
                "你是一个中文对话助手的意图解析器。"
                "你的任务是判断用户是在闲聊，还是在询问天气/穿搭。"
                "你必须只输出 JSON，不要输出任何解释。"
            ),
        },
        {
            "role": "user",
            "content": (
                "请根据下面对话解析结构化意图，输出 JSON，字段必须完整：\n"
                '{'
                '"intent":"weather 或 chat",'
                '"city":"城市名或 null",'
                '"days":"1-7 的整数，默认 5",'
                '"focus":"today|tomorrow|day_after_tomorrow|week|none",'
                '"scene":"用户场景或 null，例如 通勤/出差/约会/旅游/上学/日常",'
                '"use_last_location":"true 或 false",'
                '"reasoning":"一句简短中文说明"'
                "}\n\n"
                f"最近地点：{last_location_name or '无'}\n"
                f"最近对话：\n{history_text}\n\n"
                f"当前用户消息：{user_message}"
            ),
        },
    ]


def _build_outfit_messages(
    location_name: str,
    forecast_summary: str,
    user_message: str,
    scene: str | None,
    history: list[dict[str, str]],
) -> list[dict[str, str]]:
    history_text = _history_to_text(history)
    return [
        {
            "role": "system",
            "content": (
                "你是一个中文天气穿搭助手。"
                "你只能根据给定天气数据给出简洁、可执行的建议，"
                "不要编造额外天气信息。"
            ),
        },
        {
            "role": "user",
            "content": (
                f"请根据 {location_name} 的多日天气信息给出穿搭建议。\n"
                f"用户原始需求：{user_message or '未提供'}\n"
                f"用户场景：{scene or '日常'}\n"
                f"最近对话：\n{history_text}\n\n"
                "输出必须严格使用以下小标题，并保持每段 1-2 句，内容要贴合用户场景：\n"
                "## 总体建议\n"
                "## 上装\n"
                "## 下装\n"
                "## 外套\n"
                "## 鞋子\n"
                "## 雨具\n"
                "## 注意事项\n\n"
                f"天气数据如下：\n{forecast_summary}"
            ),
        },
    ]


def _build_weather_reply_messages(
    user_message: str,
    location_name: str,
    brief_summary: str,
    focus_summary: str | None,
    advice_content: str,
    chart_path: str,
    scene: str | None,
    location_note: str | None,
    history: list[dict[str, str]],
) -> list[dict[str, str]]:
    history_text = _history_to_text(history)
    return [
        {
            "role": "system",
            "content": (
                "你是一个中文对话式天气与穿搭助手。"
                "请自然地回应用户，不要编造天气事实。"
                "回答要简洁、有帮助、可执行。"
            ),
        },
        {
            "role": "user",
            "content": (
                f"用户问题：{user_message}\n\n"
                f"地点：{location_name}\n"
                f"多日天气摘要：{brief_summary}\n"
                f"重点日期摘要：{focus_summary or '无特定单日重点'}\n"
                f"用户场景：{scene or '日常'}\n"
                f"穿搭建议：\n{advice_content}\n"
                f"图表保存路径：{chart_path}\n"
                f"地点说明：{location_note or '无'}\n\n"
                f"最近对话：\n{history_text}\n\n"
                "请直接生成最终回复。要求：\n"
                "1. 先回答用户最关心的天气判断。\n"
                "2. 再结合用户场景给出穿搭建议，语言自然，不要重复粘贴原始结构。\n"
                "3. 结尾提醒图表已保存到本地。\n"
                "4. 使用中文，必要时可用 3-5 个短段落。"
            ),
        },
    ]


def _build_general_chat_messages(history: list[dict[str, str]]) -> list[dict[str, str]]:
    messages = [
        {
            "role": "system",
            "content": (
                "你是一个中文智能助手，主打天气和穿搭，但也可以正常闲聊。"
                "回答要自然、友好、简洁。"
                "如果用户没有问天气，不要强行把话题扯到天气。"
            ),
        }
    ]
    for item in history[-8:]:
        if item["role"] in {"user", "assistant"}:
            messages.append({"role": item["role"], "content": item["content"]})
    return messages


def _extract_json_object(text: str | None) -> dict[str, Any]:
    if not text:
        raise ValueError("empty json text")
    stripped = text.strip()
    try:
        payload = json.loads(stripped)
        if isinstance(payload, dict):
            return payload
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", stripped, flags=re.S)
    if not match:
        raise ValueError("no json object found")
    payload = json.loads(match.group(0))
    if not isinstance(payload, dict):
        raise ValueError("json payload is not object")
    return payload


def _normalize_days(value: Any) -> int:
    try:
        days = int(value)
    except (TypeError, ValueError):
        days = 5
    return max(1, min(days, 7))


def _fallback_parse_user_intent(user_message: str, last_location_name: str | None = None) -> IntentResult:
    normalized = user_message.lower()
    intent = "weather" if any(
        token in normalized
        for token in [
            "天气",
            "气温",
            "温度",
            "下雨",
            "降雨",
            "降水",
            "穿搭",
            "穿什么",
            "怎么穿",
            "forecast",
            "weather",
            "outfit",
            "wear",
            "temperature",
            "rain",
            "umbrella",
        ]
    ) else "chat"

    days = 5
    explicit = re.search(r"(\d+)\s*[天日]", user_message)
    if explicit:
        days = _normalize_days(explicit.group(1))
    elif "一周" in user_message or "七天" in user_message or "7天" in normalized:
        days = 7
    elif "三天" in user_message or "3天" in normalized:
        days = 3

    focus = "none"
    if "今天" in user_message or "today" in normalized:
        focus = "today"
    elif "明天" in user_message or "tomorrow" in normalized:
        focus = "tomorrow"
    elif "后天" in user_message or "day after tomorrow" in normalized:
        focus = "day_after_tomorrow"
    elif "这周" in user_message or "一周" in user_message or "this week" in normalized:
        focus = "week"

    scene = None
    for token in ["通勤", "上班", "上学", "出差", "旅游", "约会", "运动", "跑步", "日常"]:
        if token in user_message:
            scene = token
            break
    if scene is None:
        for token in ["commute", "work", "school", "travel", "date", "sport", "running", "daily"]:
            if token in normalized:
                scene = token
                break

    city = None
    english_stopwords = {
        "what",
        "how",
        "should",
        "wear",
        "weather",
        "tomorrow",
        "today",
        "forecast",
        "temperature",
        "rain",
        "umbrella",
        "i",
    }
    patterns = [
        r"([\u4e00-\u9fff]{2,10})(?:未来\d*[天日]|未来|这周|今天|明天|后天|天气|气温|温度|穿搭|穿什么|下雨|降雨)",
        r"\b(?:in|at|for)\s+([A-Za-z][A-Za-z\s-]{1,24})\b",
        r"\b([A-Z][a-z]+(?:[\s-][A-Z][a-z]+){0,2})\b",
    ]
    for pattern in patterns:
        matched = re.findall(pattern, user_message, flags=re.IGNORECASE)
        if matched:
            for item in matched:
                candidate = re.sub(r"\s+", " ", item).strip(" ，。！？,.")
                if not candidate:
                    continue
                if candidate.lower() in english_stopwords:
                    continue
                city = candidate
                break
        if city:
            break

    use_last_location = bool(last_location_name and not city and intent == "weather")
    return IntentResult(
        intent=intent,
        city=city,
        days=days,
        focus=focus,
        scene=scene,
        use_last_location=use_last_location,
        reasoning="使用规则完成了基础意图识别。",
    )
