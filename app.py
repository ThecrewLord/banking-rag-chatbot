import streamlit as st
from pypdf import PdfReader

from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_community.vectorstores import FAISS

from langchain_community.embeddings import HuggingFaceEmbeddings

import google.generativeai as genai

from langchain_google_genai import ChatGoogleGenerativeAI

from dotenv import load_dotenv
import os
from google import genai

load_dotenv()

st.set_page_config(page_title="Banking Support Chatbot")

st.header("🏦 GenAI Banking Support Chatbot")

def get_gemini_response(question, context):

    client = genai.Client(
        api_key="AIzaSyDeg7jh3kGsJfIaNDjM92miuY6dyqyMqMI"
    )

    prompt = f"""
    Answer the question using the provided context.

    Context:
    {context}

    Question:
    {question}

    Answer:
    """

    response = client.models.generate_content(
        model="gemini-2.0-flash",
        contents=prompt
    )

    return response.text

# Extract PDF Text
def get_pdf_text(pdf_docs):
    text = ""

    for pdf in pdf_docs:
        pdf_reader = PdfReader(pdf)

        for page in pdf_reader.pages:
            text += page.extract_text()

    return text

# Split Text into Chunks
def get_text_chunks(text):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = splitter.split_text(text)

    return chunks

# Create Vector Store
def get_vector_store(text_chunks):
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vector_store = FAISS.from_texts(text_chunks, embedding=embeddings)

    vector_store.save_local("faiss_index")

# Conversational Chain
def get_conversational_chain():

    model = ChatGoogleGenerativeAI(
        model="gemini-1.5-flash",
        temperature=0.3
    )

    chain = load_qa_chain(model, chain_type="stuff")

    return chain

# User Input
def user_input(user_question):

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    new_db = FAISS.load_local(
        "faiss_index",
        embeddings,
        allow_dangerous_deserialization=True
    )

    docs = new_db.similarity_search(user_question)

    context = "\n".join([doc.page_content for doc in docs])

    response = get_gemini_response(user_question, context)

    st.write("### Reply:")
    st.write(response)
# Sidebar
with st.sidebar:
    st.title("📂 Upload Banking PDFs")

    pdf_docs = st.file_uploader(
        "Upload PDF Files",
        accept_multiple_files=True
    )

    if st.button("Submit & Process"):

        with st.spinner("Processing..."):

            raw_text = get_pdf_text(pdf_docs)

            text_chunks = get_text_chunks(raw_text)

            get_vector_store(text_chunks)

            st.success("Done!")

# Chat Area
user_question = st.text_input(
    "Ask a question from uploaded documents"
)

if user_question:
    user_input(user_question)