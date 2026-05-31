import streamlit as st
from rag_pipeline import load_retriever, build_rag_chain

st.set_page_config(page_title="RAG Chatbot")

st.title("📄 RAG Chatbot with Ollama")

# Load once
@st.cache_resource
def get_chain():
    retriever = load_retriever()
    return build_rag_chain(retriever)

chain = get_chain()

query = st.text_input("Ask a question about your documents:")

if st.button("Submit"):
    if query:
        with st.spinner("Thinking..."):
            answer = chain.invoke(query)

        st.subheader("Answer")
        st.write(answer)