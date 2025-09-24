# streamlit_app.py
import streamlit as st
from langgraph.graph import StateGraph, START, END
from typing import TypedDict
from dotenv import load_dotenv
from firecrawl import FirecrawlApp
from langchain_google_genai import ChatGoogleGenerativeAI

# Load keys
load_dotenv()
llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash")
app = FirecrawlApp(api_key="fc-86c38c67c921438dad3d88ac843ad132")

# Define state
class MyFunc(TypedDict):
    URL: str
    website_data: str
    summarized_data: str
    user_feedback: str
    user_feedback_text: str

# Nodes
def fetch_website_data(url: MyFunc) -> MyFunc:
    response = app.scrape(url['URL'])
    url['website_data'] = response.markdown
    return url

def summarize_data(data: MyFunc) -> MyFunc:
    prompt = f"Summarize this in simple words:\n{data['website_data']}\n"
    response = llm.invoke(prompt)
    data['summarized_data'] = response.content
    return data

def collect_feedback(feedback: MyFunc) -> MyFunc:
    fb = feedback.get('user_feedback_text', '')
    improved_prompt = f"Improve this summary based on feedback: {fb}\nOriginal Summary: {feedback['summarized_data']}\n"
    response = llm.invoke(improved_prompt)
    feedback['summarized_data'] = response.content
    return feedback

def Post(state: MyFunc):
    return state['summarized_data'].strip()

# ---------------- Streamlit Frontend ---------------- #
st.set_page_config(page_title="AI Blog Summarizer", page_icon="📝", layout="centered")

# Black background
st.markdown(
    """
    <style>
        .stApp {
            background-color: black;
            color: white;
        }
        textarea, input, .stTextInput, .stTextArea, .stButton>button {
            background-color: #111 !important;
            color: white !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("📝 AI Blog Summarizer with Feedback Loop")

# Input URL
url = st.text_input("Enter a blog/article URL:")

if "state" not in st.session_state:
    st.session_state.state = {}

if url and st.button("Fetch & Summarize"):
    st.session_state.state = {"URL": url, "user_feedback": "", "user_feedback_text": ""}
    st.session_state.state = fetch_website_data(st.session_state.state)
    st.session_state.state = summarize_data(st.session_state.state)

# Show summary
if st.session_state.state.get("summarized_data"):
    st.subheader("📄 Summary:")
    st.write(st.session_state.state['summarized_data'])

    # Ask for feedback
    st.write("👉 Do you like this summary?")
    col1, col2 = st.columns(2)

    with col1:
        if st.button("✅ Yes, looks good"):
            final_post = Post(st.session_state.state)
            st.success("Posted Successfully!")
            st.write(final_post)

    with col2:
        if st.button("❌ No, improve it"):
            st.session_state.state['user_feedback'] = "NO"
            st.session_state.state['user_feedback_text'] = st.text_area("Enter your feedback for improvement:")
            if st.session_state.state['user_feedback_text']:
                st.session_state.state = collect_feedback(st.session_state.state)
                st.rerun()
