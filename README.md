# PDF Question Answering System (RAG)

This is a Retrieval-Augmented Generation (RAG) application that allows users to upload PDF documents and ask questions based on their content.

## Features
- **PDF Text Extraction**: Uses `pypdf` to extract text from uploaded files.
- **Semantic Chunking**: Splits text into meaningful chunks for better retrieval.
- **Local Embeddings**: Uses `sentence-transformers` (HuggingFace) for efficient, local vector generation.
- **Vector Database**: Utilizes `FAISS` for fast similarity search.
- **LLM Integration**: Uses OpenAI's GPT-3.5 to generate precise answers based on retrieved context.
- **Interactive UI**: Built with Streamlit for a seamless user experience.

## Setup Instructions

1. **Clone the repository**:
   ```bash
   git clone <your-repo-link>
   cd pdf-qa-rag
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application**:
   ```bash
   streamlit run app.py
   ```

4. **Usage**:
   - Enter your **OpenAI API Key** in the sidebar.
   - Upload a PDF file.
   - Type your question in the text input box and press Enter.

## Deployment

To deploy this application online:
1. **Streamlit Cloud**: Connect your GitHub repository to [Streamlit Cloud](https://share.streamlit.io/). It will automatically detect the `requirements.txt` and deploy the app.
2. **Hugging Face Spaces**: You can also host this on Hugging Face Spaces by choosing the Streamlit SDK.

## Technologies Used
- **Streamlit**: Web Interface
- **LangChain**: RAG Framework
- **FAISS**: Vector Store
- **HuggingFace Embeddings**: Local Semantic Representation
- **OpenAI**: Language Model
