import streamlit as st
import requests

# PAGE CONFIG
st.set_page_config(
    page_title="RAG Chatbot",
    page_icon="🤖",
    layout="wide",
)


# TITLE
st.title("🤖 RAG Chatbot")

st.markdown(
    "Ask questions from your ingested documents."
)

# USER INPUT
query = st.text_input(
    "Enter your question:"
)


# ASK BUTTON
if st.button("Ask"):

    if not query.strip():

        st.warning("Please enter a question.")

    else:

        with st.spinner("Thinking..."):

            try:

                response = requests.post(
                    "http://127.0.0.1:8000/ask",
                    json={
                        "question": query
                    },
                    timeout=300,
                )

                data = response.json()

                # ANSWER
                st.subheader("🤖 Answer")

                st.write(data["answer"])

                # SOURCES
                st.subheader("📚 Sources")

                st.code(data["sources"])

                # CONTEXT
                with st.expander(
                    "📄 Retrieved Context"
                ):

                    st.text(data["context"])

            except Exception as e:

                st.error(f"Error: {e}")