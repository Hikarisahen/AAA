# 智能天气穿搭助手技术栈

## 概览

这个项目当前是一个基于 `Python + Streamlit` 的本地对话式 MVP。
核心思路是：

- `LLM` 负责意图识别、普通聊天、天气回复组织、穿搭建议生成
- `Open-Meteo API` 负责真实天气与地理编码数据
- `Matplotlib` 负责天气变化图导出
- `Streamlit` 负责本地 Web 交互界面

## 运行时与应用框架

- 语言：`Python 3.12`
- 应用框架：`Streamlit`
- 运行方式：本地启动单页 Web App

启动命令示例：

```powershell
D:\anaconda3\python.exe -m streamlit run app.py
```

## LLM 相关技术

- LLM SDK：`openai` Python SDK
- 接口形式：`OpenAI-compatible API`
- 配置方式：`.env`

当前使用的环境变量：

- `OPENAI_BASE_URL`
- `OPENAI_API_KEY`
- `OPENAI_MODEL`

LLM 在项目中的职责：

- 解析用户消息意图
- 判断是普通聊天还是天气/穿搭请求
- 生成穿搭建议
- 基于天气结果生成最终自然语言回复
- 支持普通闲聊

## 天气数据能力

- 地理编码 API：`Open-Meteo Geocoding API`
- 天气预报 API：`Open-Meteo Forecast API`
- 查询粒度：`日级 forecast`

当前使用的核心天气字段：

- `weather_code`
- `temperature_2m_max`
- `temperature_2m_min`
- `apparent_temperature_max`
- `apparent_temperature_min`
- `precipitation_probability_max`
- `precipitation_sum`
- `wind_speed_10m_max`

## 数据处理与可视化

- HTTP 请求：`requests`
- 表格数据处理：`pandas`
- 图表绘制与本地导出：`matplotlib`

图表输出形式：

- 文件格式：`PNG`
- 默认目录：`outputs/`

## 配置与环境管理

- 环境变量加载：`python-dotenv`
- 依赖管理文件：`requirements.txt`

## 当前项目结构

- `app.py`
  - Streamlit 页面与对话入口
- `outfit_service.py`
  - LLM 调用、意图识别、聊天与穿搭生成
- `weather_service.py`
  - 天气 API 调用、天气数据整理、图表导出
- `.env` / `.env.example`
  - LLM 配置
- `outputs/`
  - 导出的天气图

## 交互形态

- 产品形态：`本地 Web App`
- 使用方式：`对话式智能助手`
- 支持能力：
  - 普通聊天
  - 天气查询
  - 穿搭推荐
  - 多日天气分析
  - 本地图表导出
