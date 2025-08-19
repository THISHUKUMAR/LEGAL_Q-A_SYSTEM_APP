import streamlit as st
from utils.rag_utils import load_and_split_document, save_to_vectorstore, load_vectorstore
# from langchain.chat_models import ChatGoogleGenerativeAI
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from langchain.chains import RetrievalQA
from dotenv import load_dotenv
import os

load_dotenv()
os.environ["GOOGLE_API_KEY"] = os.getenv("GOOGLE_API_KEY")

st.title("LexiAI – Legal Document Assistant with Gemini")

uploaded_file = st.file_uploader("Upload a legal PDF", type="pdf")
if uploaded_file:
    file_path = f"documents/{uploaded_file.name}"
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    st.success("Document uploaded. Processing...")
    splits = load_and_split_document(file_path)
    vectorstore = save_to_vectorstore(splits)
    st.success("Document indexed!")

    user_question = st.text_input("Ask a legal question from the document:")
    if user_question:
        retriever = vectorstore.as_retriever()
        llm = ChatGoogleGenerativeAI(model="gemini-pro", temperature=0.2)
        qa_chain = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)
        response = qa_chain.run(user_question)
        st.markdown("**Answer:**")
        st.write(response)
