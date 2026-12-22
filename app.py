import streamlit as st
from dotenv import load_dotenv
import os
from pathlib import Path

from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI

# Load environment variables
env_path = Path(__file__).resolve().parent / ".env"
load_dotenv(dotenv_path=env_path, override=True)

# Streamlit configuration
st.set_page_config(
    page_title="Multi Model AI Chatbot",
    page_icon="🤖"
)

st.title("🤖 Multi-Model AI Chatbot")

# Select Model
model_name = st.selectbox(
    "Select AI Model",
    [
        "Llama (Groq)",
        "GPT (OpenAI)",
        "Gemini (Google)"
    ]
)

# Get API keys
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

# Initialize selected model
try:

    if model_name == "Llama (Groq)":

        if not GROQ_API_KEY:
            st.error("Groq API key not found in .env file!")
            st.stop()

        llm = ChatGroq(
            model="openai/gpt-oss-120b",
            temperature=0.7,
            api_key=GROQ_API_KEY
        )

    elif model_name == "GPT (OpenAI)":

        if not OPENAI_API_KEY:
            st.error("OpenAI API key not found in .env file!")
            st.stop()

        llm = ChatOpenAI(
            model="gpt-4.1-mini",
            temperature=0.7,
            api_key=OPENAI_API_KEY
        )

    else:

        if not GOOGLE_API_KEY:
            st.error("Google API key not found in .env file!")
            st.stop()

        llm = ChatGoogleGenerativeAI(
            model="gemini-3.1-flash-lite",
            temperature=0.7,
            google_api_key=GOOGLE_API_KEY
        )

except Exception as e:
    st.error(f"Model initialization error: {e}")
    st.stop()


# Chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])


# User input
user_input = st.chat_input("Ask anything...")

if user_input:

    st.session_state.messages.append({
        "role": "user",
        "content": user_input
    })

    with st.chat_message("user"):
        st.write(user_input)

    with st.chat_message("assistant"):

        try:

            response = llm.invoke(user_input)

            answer = response.content

            st.write(answer)

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer
            })

        except Exception as e:
            st.error(f"API Error: {e}")