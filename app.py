
import streamlit as st
from PyPDF2 import PdfReader
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

# Streamlit UI
st.set_page_config(
    page_title="AI PDF RAG Chatbot",
    page_icon="📄"
)

st.title("📄 AI PDF RAG Chatbot")

st.write(
    "Upload PDF and ask questions."
)

# Embedding model
embedding_model = SentenceTransformer(
    'all-MiniLM-L6-v2'
)

# Upload PDF
uploaded_file = st.file_uploader(
    "Upload PDF",
    type="pdf"
)

if uploaded_file:

    # Read PDF
    pdf_reader = PdfReader(uploaded_file)

    text = ""

    for page in pdf_reader.pages:

        extracted = page.extract_text()

        if extracted:
            text += extracted

    # Chunking
    chunks = [
        text[i:i+300]
        for i in range(0, len(text), 300)
    ]

    # Create embeddings
    embeddings = embedding_model.encode(
        chunks
    )

    # Create FAISS vector DB
    dimension = embeddings.shape[1]

    index = faiss.IndexFlatL2(
        dimension
    )

    index.add(
        np.array(embeddings)
    )

    # User question
    question = st.text_input(
        "Ask question from PDF"
    )

    if question:

        # Convert question into embedding
        question_embedding = embedding_model.encode(
            [question]
        )

        # Similarity search
        D, I = index.search(
            np.array(question_embedding),
            k=3
        )

        # Retrieve relevant chunks
        relevant_chunks = ""

        for i in I[0]:
            relevant_chunks += chunks[i]
            relevant_chunks += "\n\n"

        # Display answer
        st.subheader("Relevant Answer")

        st.write(relevant_chunks) 