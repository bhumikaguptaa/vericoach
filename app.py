"""
app.py - the Streamlit interface. All agent logic lives in agent.py and tools.py.

Run with:  streamlit run app.py
"""

import os

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from agent import ask_agent
from tools import FINDINGS_FILE, build_variance_table, load_trial_balances, money

st.set_page_config(page_title="VeriCoach", page_icon="🔎", layout="wide")

STYLE = """
<style>
.stApp { background: linear-gradient(160deg, #fdf8f1 0%, #f3ebe0 100%); }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stBottom"] > div { background: #f3ebe0; }
[data-testid="stSidebar"] { background: #2e4a3f; }
[data-testid="stSidebar"] h3, [data-testid="stSidebar"] p,
[data-testid="stSidebar"] label { color: #fdf8f1; }
[data-testid="stSidebar"] button { background: #c1693c; border: none; }
[data-testid="stSidebar"] button p { color: white; font-weight: 600; }
[data-testid="stFileUploaderDropzone"] * { color: #2e4a3f; }
[data-testid="stFileUploaderDropzone"] button p { color: white; }
[data-testid="stChatMessage"] { background: white; border-radius: 14px; border: 1px solid #eadfce; }
.hero { display: flex; align-items: center; gap: 16px; border-bottom: 3px solid #c1693c;
        padding-bottom: 12px; margin-bottom: 16px; }
.hero h1 { margin: 0; padding: 0; color: #2e4a3f; }
.hero p { margin: 0; color: #6b5d4f; }
</style>
"""

LOGO = """<svg width="60" height="60" viewBox="0 0 64 64">
<circle cx="27" cy="27" r="20" fill="white" stroke="#2e4a3f" stroke-width="5"/>
<line x1="41" y1="41" x2="58" y2="58" stroke="#c1693c" stroke-width="7" stroke-linecap="round"/>
<rect x="17" y="27" width="5" height="10" fill="#c1693c"/>
<rect x="25" y="20" width="5" height="17" fill="#2e4a3f"/>
<rect x="33" y="24" width="5" height="13" fill="#c1693c"/>
</svg>"""

AVATARS = {"user": "🧑‍💼", "assistant": "🔎"}


def get_api_key():
    """Streamlit Cloud keeps the key in st.secrets; on a laptop it is in .env."""
    try:
        return st.secrets["OPENAI_API_KEY"]
    except (KeyError, FileNotFoundError):
        load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))
        return os.getenv("OPENAI_API_KEY")


def new_conversation():
    """Forget everything: the screen messages and the agent's memory."""
    st.session_state.chat = []      # what we show on screen
    st.session_state.history = []   # what we send to the model


def safe_markdown(text):
    # Streamlit treats text between two $ signs as a maths formula, which would
    # garble "$430,000 to $610,000". The backslash turns that off.
    st.markdown(text.replace("$", "\\$"))


def show_tool_calls(tool_calls):
    for call in tool_calls:
        with st.expander(f"🔧 Tool used: {call['name']}"):
            st.caption("Input")
            st.json(call["args"])
            st.caption("Output")
            st.text(call["result"])


st.markdown(STYLE, unsafe_allow_html=True)
st.markdown(f'<div class="hero">{LOGO}<div><h1>VeriCoach</h1>'
            '<p>Trusted trial balance variance analysis, with a coach for junior staff</p>'
            '</div></div>', unsafe_allow_html=True)

api_key = get_api_key()
if not api_key:
    st.error("No OpenAI API key found. Locally, put OPENAI_API_KEY in a .env file. "
             "On Streamlit Cloud, add it under App settings → Secrets.")
    st.stop()
os.environ["OPENAI_API_KEY"] = api_key   # LangChain reads the key from here

# Streamlit reruns this whole file on every click, so anything we want to keep
# between messages has to live in st.session_state.
if "history" not in st.session_state:
    new_conversation()

with st.sidebar:
    mode = st.radio("Mode", ["Reviewer", "Coach"],
                    captions=["Direct answers with status labels", "Guided practice for juniors"])

    st.markdown("### Trial balances")
    # New files mean the old answers are about old numbers, so we start over.
    prior_file = st.file_uploader("Prior period CSV (Account, Balance)", type="csv",
                                  on_change=new_conversation)
    current_file = st.file_uploader("Current period CSV (Account, Balance)", type="csv",
                                    on_change=new_conversation)
    st.caption("Sample data is used for any file you do not upload.")

    st.markdown("### Evidence status")
    st.markdown("🟢 Supported  \n🟡 Partially supported  \n🔴 Unexplained")

    st.button("New conversation", on_click=new_conversation, width="stretch")

try:
    prior, current = load_trial_balances(prior_file, current_file)
except Exception as error:
    st.error(f"Could not read the trial balance. {error}")
    st.stop()

with st.expander("📋 Variance overview"):
    table = build_variance_table(prior, current)
    # Turn numbers into text so negatives read -$22,000 and new accounts read n/a.
    for column in ["Prior", "Current", "$ Change"]:
        table[column] = table[column].map(money)
    table["% Change"] = table["% Change"].map(
        lambda percent: "n/a" if pd.isna(percent) else f"{percent:.1f}%")
    styled = table.style.apply(
        lambda row: ["background-color: #f6dccb" if "Material" in row["Flags"] else ""] * len(row),
        axis=1,
    )
    st.dataframe(styled, hide_index=True, width="stretch")
    st.caption("Highlighted rows changed by at least $25,000 and 10%. "
               "Revenue is a credit balance, so it is shown as a negative number.")

for item in st.session_state.chat:
    with st.chat_message(item["role"], avatar=AVATARS[item["role"]]):
        safe_markdown(item["content"])
        show_tool_calls(item.get("tool_calls", []))

question = st.chat_input("Ask about a variance, e.g. 'Why did rent expense increase?'")
if question:
    with st.chat_message("user", avatar=AVATARS["user"]):
        safe_markdown(question)
    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        try:
            with st.spinner("Checking the evidence..."):
                answer, tool_calls, history = ask_agent(
                    question, st.session_state.history, mode, prior, current)
        except Exception as error:
            # For example a wrong API key or no internet connection.
            print(f"---- ERROR: {error}")
            st.error("Something went wrong while contacting the model. "
                     "Check the API key and your connection, then try again.")
        else:
            safe_markdown(answer)
            show_tool_calls(tool_calls)
            # Saved only after success, so a failed question never corrupts memory.
            st.session_state.history = history
            st.session_state.chat.append({"role": "user", "content": question})
            st.session_state.chat.append({"role": "assistant", "content": answer,
                                          "tool_calls": tool_calls})

# Drawn last so it appears as soon as the first finding has been saved.
if os.path.exists(FINDINGS_FILE):
    with open(FINDINGS_FILE, "rb") as file:
        st.sidebar.download_button("⬇️ Download findings", file.read(),
                                   file_name="findings.csv", mime="text/csv", width="stretch")
