import io
import json
import re
import sys
import traceback

import pandas as pd
import plotly.express as px
import requests
import streamlit as st
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

# ─── API KEY ────────────────────────────────
GROQ_API_KEY = "your_groq_api_key_here"  # get from https://groq.com and paste here
# ────────────────────────────────────────────

st.set_page_config(page_title="SmartAnalyst", page_icon="📊", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

:root {
    --bg: #0f1117;
    --surface: #1a1d27;
    --surface2: #21263a;
    --border: #2a2f45;
    --accent: #5b8af0;
    --accent2: #7c6af5;
    --green: #34d399;
    --amber: #fbbf24;
    --text: #e8eaf0;
    --muted: #6b7280;
    --muted2: #9ca3af;
}

* { box-sizing: border-box; }

html, body, [data-testid="stAppViewContainer"] {
    background: var(--bg) !important;
    color: var(--text) !important;
    font-family: 'Inter', sans-serif;
}

[data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"] * { color: var(--text) !important; }

/* hide streamlit default chrome */
#MainMenu, footer, header { visibility: hidden; }
[data-testid="stToolbar"] { display: none; }

/* top header bar */
.top-bar {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 8px 0 20px 0;
    border-bottom: 1px solid var(--border);
    margin-bottom: 20px;
}
.logo-icon {
    width: 38px; height: 38px;
    background: linear-gradient(135deg, #5b8af0, #7c6af5);
    border-radius: 10px;
    display: flex; align-items: center; justify-content: center;
    font-size: 1.1rem;
}
.logo-text {
    font-size: 1.2rem; font-weight: 700;
    color: var(--text);
    letter-spacing: -0.3px;
}
.logo-sub {
    font-size: 0.72rem;
    color: var(--muted);
    margin-top: 1px;
}

/* chat messages */
.chat-area {
    display: flex;
    flex-direction: column;
    gap: 16px;
    padding: 8px 0;
    min-height: 300px;
}
.msg-row-user { display: flex; justify-content: flex-end; }
.msg-row-ai   { display: flex; justify-content: flex-start; align-items: flex-start; gap: 10px; }

.ai-avatar {
    width: 32px; height: 32px; flex-shrink: 0;
    background: linear-gradient(135deg, #5b8af0, #7c6af5);
    border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font-size: 0.85rem; margin-top: 2px;
}

.bubble-user {
    background: linear-gradient(135deg, #5b8af0, #7c6af5);
    color: #fff;
    border-radius: 18px 18px 4px 18px;
    padding: 12px 16px;
    max-width: 70%;
    font-size: 0.9rem;
    line-height: 1.6;
}
.bubble-ai {
    background: var(--surface);
    border: 1px solid var(--border);
    color: var(--text);
    border-radius: 4px 18px 18px 18px;
    padding: 14px 18px;
    max-width: 80%;
    font-size: 0.9rem;
    line-height: 1.7;
}

/* empty state */
.empty-state {
    text-align: center;
    padding: 60px 20px;
    color: var(--muted);
}
.empty-icon { font-size: 2.5rem; margin-bottom: 12px; }
.empty-title { font-size: 1.1rem; font-weight: 600; color: var(--muted2); margin-bottom: 6px; }
.empty-sub { font-size: 0.82rem; line-height: 1.7; }

/* sample chips */
.chips-row {
    display: flex; flex-wrap: wrap; gap: 8px;
    margin: 16px 0 8px 0;
}
.chip {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 20px;
    padding: 6px 14px;
    font-size: 0.78rem;
    color: var(--muted2);
    cursor: pointer;
    transition: all 0.15s;
    white-space: nowrap;
}
.chip:hover { border-color: var(--accent); color: var(--accent); }

/* input area */
.input-wrap {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 4px 4px 4px 16px;
    display: flex;
    align-items: center;
    gap: 8px;
    margin-top: 12px;
    transition: border-color 0.2s;
}
.input-wrap:focus-within { border-color: var(--accent); }

/* streamlit input override */
.stTextInput > div > div > input {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    color: var(--text) !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 0.92rem !important;
    padding: 10px 0 !important;
}
.stTextInput > div { border: none !important; background: transparent !important; }

/* send button */
/* primary send button only */
.stFormSubmitButton > button {
    background: linear-gradient(135deg, #5b8af0, #7c6af5) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-family: 'Inter', sans-serif !important;
    font-weight: 600 !important;
    font-size: 0.85rem !important;
    padding: 10px 20px !important;
    white-space: nowrap;
}
.stFormSubmitButton > button:hover { opacity: 0.88 !important; }

/* sidebar clear button */
section[data-testid="stSidebar"] .stButton > button {
    background: #21263a !important;
    color: #9ca3af !important;
    border: 1px solid #2a2f45 !important;
    border-radius: 8px !important;
    font-size: 0.82rem !important;
    padding: 8px 16px !important;
    font-weight: 500 !important;
    width: 100%;
}
section[data-testid="stSidebar"] .stButton > button:hover {
    border-color: #f87171 !important;
    color: #f87171 !important;
    opacity: 1 !important;
}

/* chip buttons in main area */
.main .stButton > button, [data-testid="stVerticalBlock"] .stButton > button {
    background: #1a1d27 !important;
    color: #9ca3af !important;
    border: 1px solid #2a2f45 !important;
    border-radius: 20px !important;
    font-size: 0.75rem !important;
    padding: 6px 14px !important;
    font-weight: 400 !important;
    width: 100%;
}
.main .stButton > button:hover, [data-testid="stVerticalBlock"] .stButton > button:hover {
    border-color: #5b8af0 !important;
    color: #5b8af0 !important;
    opacity: 1 !important;
}

/* sidebar nav */
.nav-item {
    display: flex; align-items: center; gap: 10px;
    padding: 10px 12px; border-radius: 8px;
    font-size: 0.88rem; color: var(--muted2);
    cursor: pointer; margin-bottom: 4px;
    transition: all 0.15s;
}
.nav-item:hover, .nav-item.active {
    background: var(--surface2);
    color: var(--text);
}

/* kpi cards */
.kpi-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 20px; }
.kpi-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px;
}
.kpi-v { font-family: 'JetBrains Mono', monospace; font-size: 1.4rem; font-weight: 600; color: var(--accent); }
.kpi-l { font-size: 0.72rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.8px; margin-top: 4px; }

/* tool badge */
.tool-used {
    display: inline-flex; align-items: center; gap: 6px;
    background: var(--surface2); border: 1px solid var(--border);
    border-radius: 6px; padding: 4px 10px;
    font-size: 0.7rem; color: var(--muted2);
    font-family: 'JetBrains Mono', monospace;
    margin-bottom: 8px;
}

hr { border-color: var(--border) !important; }
.stTabs [data-baseweb="tab"] { color: var(--muted) !important; }
.stTabs [aria-selected="true"] { color: var(--accent) !important; }
.stSelectbox > div > div {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    color: var(--text) !important;
}
div[data-testid="stDataFrame"] { border: 1px solid var(--border) !important; border-radius: 10px; }
</style>
""", unsafe_allow_html=True)

COLORS = ["#5b8af0", "#7c6af5", "#34d399", "#fbbf24", "#f87171"]

SAMPLES = [
    "Which product has the highest rating?",
    "Show me products under $20",
    "What is the weather in Chennai today?",
    "Should I carry an umbrella in Mumbai?",
    "Compare average prices by category",
    "Is it too hot to go outside in Delhi?",
]


# ══════════════════════════════════════════════
#  LLM
# ══════════════════════════════════════════════
@st.cache_resource
def get_llm():
    return ChatGroq(
        groq_api_key=GROQ_API_KEY,
        model_name="llama-3.3-70b-versatile",
        temperature=0.2,
    )


# ══════════════════════════════════════════════
#  DATA FETCHERS
# ══════════════════════════════════════════════
@st.cache_data(ttl=300, show_spinner=False)
def fetch_products() -> pd.DataFrame:
    r = requests.get("https://fakestoreapi.com/products", timeout=12)
    r.raise_for_status()
    return pd.DataFrame([{
        "id": p["id"], "title": p["title"],
        "price": p["price"], "category": p["category"],
        "rating": p["rating"]["rate"], "reviews": p["rating"]["count"],
    } for p in r.json()])


def fetch_weather(city: str) -> dict:
    url = f"https://wttr.in/{city.strip()}?format=j1"
    r = requests.get(url, timeout=12)
    r.raise_for_status()
    d = r.json()
    cur  = d["current_condition"][0]
    area = d["nearest_area"][0]
    return {
        "city":           area["areaName"][0]["value"],
        "country":        area["country"][0]["value"],
        "temperature_c":  float(cur["temp_C"]),
        "feels_like_c":   float(cur["FeelsLikeC"]),
        "humidity_pct":   float(cur["humidity"]),
        "wind_speed_kmh": float(cur["windspeedKmph"]),
        "condition":      cur["weatherDesc"][0]["value"],
        "visibility_km":  float(cur["visibility"]),
        "pressure_mb":    float(cur["pressure"]),
        "uv_index":       float(cur["uvIndex"]),
        "precip_mm":      float(cur["precipMM"]),
    }


# ══════════════════════════════════════════════
#  CODE EXECUTOR
# ══════════════════════════════════════════════
def run_code(code: str, ns: dict) -> str:
    old = sys.stdout; sys.stdout = io.StringIO()
    try:
        exec(code, ns)  # noqa: S102
        out = sys.stdout.getvalue().strip()
        return out or str(ns.get("result", ""))
    except Exception:
        return f"[code error] {traceback.format_exc()}"
    finally:
        sys.stdout = old


# ══════════════════════════════════════════════
#  TOOL FUNCTIONS
# ══════════════════════════════════════════════
@tool
def fakestore_tool(query: str) -> str:
    """Use for ANY question about products, prices, categories, ratings, reviews, or shopping."""
    try:
        df = fetch_products()
    except Exception as e:
        return f"Error fetching products: {e}"

    llm = get_llm()
    code = llm.invoke(
        f"""You have a pandas DataFrame `df`:
columns: id(int), title(str), price(float), category(str), rating(float), reviews(int)
categories: "electronics", "jewelery", "men's clothing", "women's clothing"

Query: {query}

Write pandas code. Rules:
- df already loaded, don't import anything
- store answer in `result` and print(result)
- for dataframes: result = df[...].to_string(); print(result)
- Output ONLY raw python, no markdown, no backticks"""
    ).content.strip()
    code = re.sub(r"^```python\n?|^```\n?|```$", "", code, flags=re.MULTILINE).strip()

    st.session_state["last_tool"] = "store"
    st.session_state["last_df"]   = df
    st.session_state["last_code"] = code
    return run_code(code, {"df": df.copy(), "pd": pd, "result": None})


@tool
def weather_tool(query: str) -> str:
    """Use for ANY question about weather, temperature, rain, humidity, wind, or any city's climate conditions."""
    llm = get_llm()

    # extract cities
    resp = llm.invoke(
        f"Extract city names from this query as a JSON array. "
        f"Query: {query} "
        f"Return ONLY valid JSON array like [\"Chennai\"]. If none, return [\"London\"]"
    ).content.strip()
    try:
        cities = json.loads(resp)
        if not isinstance(cities, list): cities = ["London"]
    except Exception:
        cities = ["London"]

    results = []
    for city in cities[:3]:
        try:
            results.append(fetch_weather(city))
        except Exception as e:
            return f"Could not get weather for {city}: {e}"

    if not results:
        return "No weather data available."

    weather = results[0] if len(results) == 1 else results
    st.session_state["last_tool"]    = "weather"
    st.session_state["last_weather"] = weather

    # LLM interprets weather for the query
    code = llm.invoke(
        f"""Weather data is in variable `weather` (already defined):
{json.dumps(weather, indent=2)}

Query: {query}

Write Python to answer this naturally. Consider:
- If asking about umbrella/rain: check condition and precip_mm
- If asking about going outside: consider temp, uv_index, humidity
- Always give a friendly, helpful answer
- Store answer string in `result` and print(result)
- Do NOT import anything. weather is already defined.
Output ONLY raw python, no markdown, no backticks."""
    ).content.strip()
    code = re.sub(r"^```python\n?|^```\n?|```$", "", code, flags=re.MULTILINE).strip()
    st.session_state["last_code"] = code
    return run_code(code, {"weather": weather, "json": json, "result": None})


# ══════════════════════════════════════════════
#  AGENT — tool-calling loop with memory
# ══════════════════════════════════════════════
def run_agent(user_query: str) -> str:
    llm = get_llm()
    tools_list = [fakestore_tool, weather_tool]
    tools_map  = {t.name: t for t in tools_list}
    llm_bound  = llm.bind_tools(tools_list)

    # Build message history for continuity
    messages = [{
        "role": "system",
        "content": (
            "You are SmartAnalyst, a friendly and intelligent data assistant. "
            "You have two tools:\n"
            "- fakestore_tool: for product, price, rating, category, shopping questions\n"
            "- weather_tool: for weather, temperature, rain, umbrella, outdoor activity, city climate questions\n\n"
            "ALWAYS use the correct tool to get real live data. "
            "Give friendly, clear, concise answers. "
            "For practical questions like 'should I carry umbrella' — give a direct yes/no recommendation with reason."
        )
    }]

    # Add conversation history for context
    for turn in st.session_state.get("chat_history", [])[-6:]:
        messages.append({"role": "user",      "content": turn["q"]})
        messages.append({"role": "assistant",  "content": turn["a"]})

    messages.append({"role": "user", "content": user_query})

    # Agentic loop
    for _ in range(5):
        response = llm_bound.invoke(messages)

        if not getattr(response, "tool_calls", None):
            return response.content

        messages.append(response)
        for tc in response.tool_calls:
            name  = tc["name"]
            args  = tc["args"]
            inp   = args.get("query", user_query)
            result = tools_map[name].invoke(inp) if name in tools_map else f"Unknown tool: {name}"
            messages.append({
                "role": "tool",
                "content": str(result),
                "tool_call_id": tc["id"],
            })

    return llm.invoke(messages).content


# ══════════════════════════════════════════════
#  CHART GENERATOR
# ══════════════════════════════════════════════
def make_chart(query: str):
    tool  = st.session_state.get("last_tool")
    q     = query.lower()
    chart = None

    # Only make chart if query implies data comparison/visualization
    viz_words = ["chart","graph","plot","compare","comparison","vs","versus",
                 "show","visualize","distribution","trend","top","highest","lowest",
                 "average","avg","breakdown","ranking","by category"]
    wants_chart = any(w in q for w in viz_words)

    if not wants_chart:
        return None

    if tool == "store" and st.session_state.get("last_df") is not None:
        df = st.session_state["last_df"]
        if any(w in q for w in ["price","cost","expensive","cheap","under","above"]):
            fig = px.bar(df.groupby("category")["price"].mean().reset_index(),
                         x="category", y="price", color="category",
                         title="Average Price by Category",
                         color_discrete_sequence=COLORS, template="plotly_dark")
            fig.update_layout(showlegend=False)
            chart = fig
        elif any(w in q for w in ["rating","rated","top","best","review"]):
            fig = px.bar(df.sort_values("rating", ascending=False).head(10),
                         x="title", y="rating", color="category",
                         title="Top Products by Rating",
                         color_discrete_sequence=COLORS, template="plotly_dark")
            fig.update_xaxes(tickangle=-35, tickfont_size=9)
            chart = fig
        elif any(w in q for w in ["category","compare","vs","breakdown"]):
            fig = px.scatter(df, x="price", y="rating", color="category",
                             size="reviews", hover_name="title",
                             title="Price vs Rating by Category",
                             color_discrete_sequence=COLORS, template="plotly_dark")
            chart = fig
        elif any(w in q for w in ["distribution","histogram"]):
            fig = px.histogram(df, x="price", color="category",
                               title="Price Distribution",
                               color_discrete_sequence=COLORS, template="plotly_dark")
            chart = fig

    elif tool == "weather" and st.session_state.get("last_weather"):
        w = st.session_state["last_weather"]
        if isinstance(w, list) and len(w) > 1:
            wdf = pd.DataFrame(w)
            fig = px.bar(wdf, x="city",
                         y=["temperature_c", "humidity_pct", "wind_speed_kmh"],
                         barmode="group", title="Weather Comparison",
                         color_discrete_sequence=COLORS, template="plotly_dark")
            chart = fig
        elif isinstance(w, dict) and wants_chart:
            fig = px.bar(
                x=["Temp °C", "Feels Like", "Humidity %", "Wind km/h"],
                y=[w["temperature_c"], w["feels_like_c"], w["humidity_pct"], w["wind_speed_kmh"]],
                color=["Temp °C", "Feels Like", "Humidity %", "Wind km/h"],
                title=f"Weather Overview — {w.get('city','')}",
                color_discrete_sequence=COLORS, template="plotly_dark")
            fig.update_layout(showlegend=False)
            chart = fig

    if chart:
        chart.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="#e8eaf0", legend_bgcolor="rgba(0,0,0,0)",
            margin=dict(t=40, b=20, l=10, r=10),
        )
        chart.update_xaxes(gridcolor="#2a2f45", zerolinecolor="#2a2f45")
        chart.update_yaxes(gridcolor="#2a2f45", zerolinecolor="#2a2f45")

    return chart


# ══════════════════════════════════════════════
#  SIDEBAR
# ══════════════════════════════════════════════
def render_sidebar():
    with st.sidebar:
        st.markdown("""
        <div style="padding: 16px 0 8px 0;">
            <div style="display:flex;align-items:center;gap:10px;margin-bottom:4px;">
                <div style="width:34px;height:34px;background:linear-gradient(135deg,#5b8af0,#7c6af5);
                            border-radius:9px;display:flex;align-items:center;justify-content:center;font-size:1rem;">📊</div>
                <div>
                    <div style="font-weight:700;font-size:1rem;color:#e8eaf0;">SmartAnalyst</div>
                    <div style="font-size:0.68rem;color:#6b7280;">AI Data Assistant</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("---")

        page = st.radio("", ["💬  Chat", "📊  Explorer"],
                        label_visibility="collapsed")

        st.markdown("---")

        st.markdown("""
        <div style="font-size:0.72rem;color:#6b7280;line-height:2;">
            <div style="color:#9ca3af;font-weight:600;font-size:0.65rem;
                        letter-spacing:1px;margin-bottom:6px;">CAPABILITIES</div>
            🛒 &nbsp;Product analysis<br>
            🌤️ &nbsp;Live weather data<br>
            📈 &nbsp;Data visualizations<br>
            🤖 &nbsp;Natural language Q&A<br>
            💬 &nbsp;Conversation memory
        </div>
        """, unsafe_allow_html=True)

        st.markdown("---")

        if st.button("🗑️  Clear conversation"):
            st.session_state["chat_history"] = []
            for k in ["last_tool","last_df","last_weather","last_code","last_chart"]:
                st.session_state.pop(k, None)
            st.rerun()

    return page


# ══════════════════════════════════════════════
#  CHAT PAGE
# ══════════════════════════════════════════════
def page_chat():
    # Header
    st.markdown("""
    <div class="top-bar">
        <div class="logo-icon">📊</div>
        <div>
            <div class="logo-text">SmartAnalyst</div>
            <div class="logo-sub">Ask anything about products or weather</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    history = st.session_state.get("chat_history", [])

    # Chat messages
    if not history:
        st.markdown("""
        <div class="empty-state">
            <div class="empty-icon">💬</div>
            <div class="empty-title">What would you like to know?</div>
            <div class="empty-sub">
                Ask about product prices, ratings, weather conditions,<br>
                or anything else — I'll find the data and answer you.
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        for entry in history:
            # User
            st.markdown(f"""
            <div class="msg-row-user">
                <div class="bubble-user">{entry['q']}</div>
            </div>""", unsafe_allow_html=True)
            # AI
            st.markdown(f"""
            <div class="msg-row-ai">
                <div class="ai-avatar">🤖</div>
                <div>
                    <div class="bubble-ai">{entry['a'].replace(chr(10), '<br>')}</div>
                </div>
            </div>""", unsafe_allow_html=True)
            # Chart if stored
            if entry.get("chart"):
                st.plotly_chart(entry["chart"], use_container_width=True)

    # Sample chips — only when no history, clicking sends directly
    if not history:
        st.markdown("<div style='height:20px'></div>", unsafe_allow_html=True)
        st.markdown("<div style='font-size:0.75rem;color:#6b7280;margin-bottom:10px;'>Try asking:</div>", unsafe_allow_html=True)
        row1 = st.columns(3)
        row2 = st.columns(3)
        all_cols = row1 + row2
        for i, sample in enumerate(SAMPLES):
            with all_cols[i]:
                st.markdown(f"""
                <style>
                div[data-testid="stButton"] button[kind="secondary"]{{
                    background: #1a1d27 !important;
                    color: #9ca3af !important;
                    border: 1px solid #2a2f45 !important;
                    border-radius: 20px !important;
                    font-size: 0.75rem !important;
                    padding: 6px 14px !important;
                    font-weight: 400 !important;
                    width: 100%;
                }}
                div[data-testid="stButton"] button[kind="secondary"]:hover{{
                    border-color: #5b8af0 !important;
                    color: #5b8af0 !important;
                    background: #1a1d27 !important;
                    opacity: 1 !important;
                }}
                </style>
                """, unsafe_allow_html=True)
                if st.button(sample, key=f"chip_{i}", use_container_width=True):
                    st.session_state["run_query"] = sample

    st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)

    # Input box — Enter key works via form
    with st.form("chat_form", clear_on_submit=True):
        col_in, col_btn = st.columns([6, 1])
        with col_in:
            query = st.text_input(
                "", placeholder="Ask anything about products or weather…",
                label_visibility="collapsed",
                key="chat_input"
            )
        with col_btn:
            submitted = st.form_submit_button("Send ↵")

    # Handle chip click — run the query directly
    if "run_query" in st.session_state:
        query = st.session_state.pop("run_query")
        submitted = True

    if submitted and query.strip():
        if GROQ_API_KEY == "your_groq_api_key_here":
            st.error("⚠️ Add your GROQ_API_KEY at the top of app.py")
            return

        with st.spinner("Thinking…"):
            try:
                answer = run_agent(query.strip())
            except Exception as e:
                answer = f"Sorry, something went wrong: {e}"

            chart = make_chart(query.strip())

        st.session_state.setdefault("chat_history", []).append({
            "q": query.strip(),
            "a": answer,
            "chart": chart,
        })
        st.rerun()


# ══════════════════════════════════════════════
#  EXPLORER PAGE
# ══════════════════════════════════════════════
def page_explorer():
    st.markdown("""
    <div class="top-bar">
        <div class="logo-icon">📊</div>
        <div>
            <div class="logo-text">Data Explorer</div>
            <div class="logo-sub">Browse live data from both sources</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    tab1, tab2 = st.tabs(["🛒  Products", "🌤️  Weather"])

    with tab1:
        with st.spinner("Loading products…"):
            try:
                df = fetch_products()
            except Exception as e:
                st.error(f"Could not load products: {e}"); return

        c1, c2, c3, c4 = st.columns(4)
        def kpi(col, label, val):
            col.markdown(f'<div class="kpi-card"><div class="kpi-v">{val}</div><div class="kpi-l">{label}</div></div>',
                         unsafe_allow_html=True)
        kpi(c1, "Total Products",  len(df))
        kpi(c2, "Average Price",   f"${df['price'].mean():.2f}")
        kpi(c3, "Highest Price",   f"${df['price'].max():.2f}")
        kpi(c4, "Average Rating",  f"{df['rating'].mean():.1f} ⭐")

        st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

        cats = ["All"] + sorted(df["category"].unique().tolist())
        sel  = st.selectbox("Filter by category", cats)
        view = df if sel == "All" else df[df["category"] == sel]
        st.dataframe(view[["title","price","category","rating","reviews"]],
                     use_container_width=True, hide_index=True)

        def dc(fig):
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                               font_color="#e8eaf0", showlegend=False,
                               margin=dict(t=40,b=20,l=10,r=10))
            fig.update_xaxes(gridcolor="#2a2f45"); fig.update_yaxes(gridcolor="#2a2f45")
            return fig

        col_a, col_b = st.columns(2)
        with col_a:
            fig = px.bar(df.groupby("category")["price"].mean().reset_index(),
                         x="category", y="price", color="category",
                         title="Avg Price by Category",
                         color_discrete_sequence=COLORS, template="plotly_dark")
            st.plotly_chart(dc(fig), use_container_width=True)
        with col_b:
            fig = px.bar(df.groupby("category")["rating"].mean().reset_index(),
                         x="category", y="rating", color="category",
                         title="Avg Rating by Category",
                         color_discrete_sequence=COLORS[::-1], template="plotly_dark")
            st.plotly_chart(dc(fig), use_container_width=True)

        fig = px.scatter(df, x="price", y="rating", color="category",
                         size="reviews", hover_name="title",
                         title="Price vs Rating (bubble size = reviews)",
                         color_discrete_sequence=COLORS, template="plotly_dark")
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                           font_color="#e8eaf0", margin=dict(t=40,b=20,l=10,r=10))
        fig.update_xaxes(gridcolor="#2a2f45"); fig.update_yaxes(gridcolor="#2a2f45")
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        cities_in = st.text_input("Enter one or more cities (comma separated):",
                                   placeholder="Chennai, Mumbai, Delhi, London")
        if st.button("Get Weather"):
            cities = [c.strip() for c in cities_in.split(",") if c.strip()]
            if not cities:
                st.warning("Enter at least one city."); return
            rows = []
            for city in cities[:5]:
                with st.spinner(f"Fetching {city}…"):
                    try:
                        rows.append(fetch_weather(city))
                    except Exception as e:
                        st.error(f"{city}: {e}")
            if not rows: return

            wdf = pd.DataFrame(rows)
            st.dataframe(wdf, use_container_width=True, hide_index=True)

            def wc(fig):
                fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                                   font_color="#e8eaf0", showlegend=False,
                                   margin=dict(t=40,b=20,l=10,r=10))
                fig.update_xaxes(gridcolor="#2a2f45"); fig.update_yaxes(gridcolor="#2a2f45")
                return fig

            fig = px.bar(wdf, x="city", y="temperature_c", color="city",
                         title="Temperature (°C)", color_discrete_sequence=COLORS,
                         template="plotly_dark")
            st.plotly_chart(wc(fig), use_container_width=True)

            c1, c2 = st.columns(2)
            with c1:
                fig = px.bar(wdf, x="city", y="humidity_pct", color="city",
                             title="Humidity (%)", color_discrete_sequence=COLORS,
                             template="plotly_dark")
                st.plotly_chart(wc(fig), use_container_width=True)
            with c2:
                fig = px.bar(wdf, x="city", y="wind_speed_kmh", color="city",
                             title="Wind Speed (km/h)", color_discrete_sequence=COLORS,
                             template="plotly_dark")
                st.plotly_chart(wc(fig), use_container_width=True)


# ══════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════
def main():
    st.session_state.setdefault("chat_history", [])

    page = render_sidebar()

    if "Chat" in page:
        page_chat()
    else:
        page_explorer()


if __name__ == "__main__":
    main()