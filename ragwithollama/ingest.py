from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
import os

# ── Configuration ─────────────────────
DATA_DIR = './data'
CHROMA_DIR = './chroma_db'
EMBED_MODEL = 'all-MiniLM-L6-v2'
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50


def load_documents(data_dir):
    if not os.path.exists(data_dir):
        print(f"Data directory '{data_dir}' does not exist. Creating it...")
        os.makedirs(data_dir)
        print("Add .pdf files to the ./data folder and run again.")
        exit(1)

    loader = DirectoryLoader(
        data_dir,
        glob='**/*.pdf',
        loader_cls=PyPDFLoader
    )
    return loader.load()


def split_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )
    return splitter.split_documents(documents)


def create_vector_store(chunks):
    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)

    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_DIR
    )

    # ❌ DO NOT call persist() anymore


if __name__ == "__main__":
    docs = load_documents(DATA_DIR)
    print(f"Loaded {len(docs)} pages from PDFs")

    if not docs:
        print("No PDF files found in ./data — add PDFs and try again.")
        exit(1)

    chunks = split_documents(docs)
    print(f"Created {len(chunks)} chunks")

    if not chunks:
        print("No chunks created — check your PDFs.")
        exit(1)

    create_vector_store(chunks)
    print("✅ Ingestion complete. Data stored in ./chroma_db")