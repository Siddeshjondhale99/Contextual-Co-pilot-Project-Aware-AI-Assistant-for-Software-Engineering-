import streamlit as st
import google.generativeai as genai
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

# Gemini setup
genai.configure(api_key="AIzaSyDzJBKVMBuIgoqcmuYjeYTdgFfsbkMrkZ0")
model = genai.GenerativeModel("gemini-2.5-flash")

# Page config
st.set_page_config(page_title="Contextual Co-pilot", layout="centered")

# Header
st.title("🤖 Contextual Co-pilot")
st.caption("Project-aware AI assistant for developers")

st.divider()

# Input
question = st.text_input(
    "Ask a question about the project",
    placeholder="e.g. What bugs are known in this project?"
)

ask_btn = st.button("Ask AI")

if ask_btn and question:
    with st.spinner("Thinking..."):
        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

        db = FAISS.load_local(
            "project_memory",
            embeddings,
            allow_dangerous_deserialization=True
        )

        docs = db.similarity_search(question, k=3)
        context = "\n".join([doc.page_content for doc in docs])

        prompt = f"""
You are a senior developer assistant.
Answer ONLY using the context below.

Context:
{context}

Question:
{question}
"""

        response = model.generate_content(prompt)

    st.subheader("📌 Answer")
    st.write(response.text)

    st.subheader("📂 Context Used")
    for doc in docs:
        st.markdown("- " + doc.metadata.get("source", "project file"))
