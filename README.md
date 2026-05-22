# Banking Support Chatbot using RAG

## Features
- PDF Upload
- Semantic Search
- FAISS Vector Database
- Banking Document Retrieval
- Streamlit Chat Interface

## Tech Stack
- Python
- Streamlit
- LangChain
- FAISS
- Sentence Transformers

## How it Works
1. Upload Banking PDFs
2. Text is extracted and chunked
3. Embeddings are created
4. FAISS stores vectors
5. Relevant chunks are retrieved based on user query

## Run Locally

pip install -r requirements.txt

streamlit run app.py
