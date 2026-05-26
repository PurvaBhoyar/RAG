import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
import os
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(page_title="PDF QA Assistant (RAG)", layout="wide")

# Dark Tech Aesthetic CSS
st.markdown("""
    <style>
    /* Main background */
    .stApp {
        background-color: #0B0C10;
        color: #C5C6C7;
    }
    
    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #1F2833;
        border-right: 1px solid #66FCF1;
    }
    
    /* Text Inputs */
    .stTextInput>div>div>input {
        background-color: #0B0C10 !important;
        color: #66FCF1 !important;
        border: 1px solid #45A29E !important;
        border-radius: 5px;
    }
    
    /* File Uploader */
    .stFileUploader>section {
        background-color: #1F2833 !important;
        border: 2px dashed #45A29E !important;
        color: #C5C6C7 !important;
    }

    /* Headers */
    h1, h2, h3 {
        color: #66FCF1 !important;
        font-family: 'Courier New', Courier, monospace;
        text-transform: uppercase;
        letter-spacing: 2px;
        text-shadow: 0 0 10px #66FCF1;
    }

    /* Success and Info boxes */
    .stAlert {
        background-color: #1F2833 !important;
        color: #66FCF1 !important;
        border: 1px solid #66FCF1 !important;
    }

    /* Button styling */
    .stButton>button {
        background-color: #45A29E !important;
        color: #0B0C10 !important;
        font-weight: bold;
        border: none;
        box-shadow: 0 0 5px #45A29E;
    }
    
    .stButton>button:hover {
        background-color: #66FCF1 !important;
        box-shadow: 0 0 15px #66FCF1;
    }
    </style>
    """, unsafe_allow_html=True)

st.header("⚡ CYBER-RAG: PDF INTELLIGENCE")

with st.sidebar:
    st.title("Settings")
    google_api_key = st.text_input("Gemini API Key", type="password")
    if not google_api_key:
        st.warning("Please enter your Gemini API key to continue.")
        st.stop()

def process_pdf(uploaded_file):
    # Save uploaded file temporarily
    with open("temp.pdf", "wb") as f:
        f.write(uploaded_file.getbuffer())
    
    # Load and split PDF
    loader = PyPDFLoader("temp.pdf")
    documents = loader.load()
    
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_documents(documents)
    
    # Create embeddings and vector store
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vector_store = FAISS.from_documents(chunks, embeddings)
    
    # Clean up temp file
    os.remove("temp.pdf")
    
    return vector_store

uploaded_file = st.file_uploader("Upload a PDF file", type="pdf")

if uploaded_file:
    if "vector_store" not in st.session_state:
        with st.spinner("Processing PDF..."):
            st.session_state.vector_store = process_pdf(uploaded_file)
            st.success("PDF processed successfully!")

    query = st.text_input("Ask a question about your PDF:")

    if query:
        llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash", google_api_key=google_api_key)
        
        with st.spinner("Searching for answers..."):
            # Retrieve relevant chunks
            docs = st.session_state.vector_store.similarity_search(query, k=3)
            context = "\n\n".join([doc.page_content for doc in docs])
            
            # Generate response using LLM with context
            prompt = f"""Use the following pieces of context to answer the question at the end. 
            If you don't know the answer, just say that you don't know, don't try to make up an answer.

            Context: {context}

            Question: {query}
            Answer:"""
            
            response = llm.invoke(prompt)
            
            # Cleanly extract text content
            answer = response.content
            if isinstance(answer, list):
                answer = "".join([part.get("text", "") if isinstance(part, dict) else str(part) for part in answer])
            
            st.write("### Answer:")
            st.info(answer)
else:
    st.info("Upload a PDF file to start asking questions.")
