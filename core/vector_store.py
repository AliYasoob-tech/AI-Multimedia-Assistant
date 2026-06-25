import os 
import torch
from langchain_chroma import Chroma 
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

CHROMA_DIR = "vector_db"
COLLECTION_NAME = "multimedia_transcripts" # Renamed to reflect broader scope
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# Exposed chunk parameters for easy tweaking later
CHUNK_SIZE = 1000 
CHUNK_OVERLAP = 100

def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    elif torch.backends.mps.is_available():
        return "mps"
    else:
        return "cpu"

def get_embeddings():
    device = get_device()
    print(f"Loading embeddings model on: {device.upper()}")
    
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": device}
    )

def build_vector_store(
    transcript: str, 
    source_id: str, 
    context_type: str = "general"
) -> Chroma:
    """
    Builds the vector store and tags chunks with a specific source_id 
    so they can be filtered later.
    """
    print(f"Chunking and embedding document: {source_id}...")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )
    chunks = splitter.split_text(transcript)

    # Attach rich metadata to prevent data bleeding between different files
    docs = [
        Document(
            page_content=chunk, 
            metadata={
                'chunk_index': i,
                'source_id': source_id,
                'context_type': context_type
            }
        )
        for i, chunk in enumerate(chunks)
    ]

    embeddings = get_embeddings()
    vector_store = Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=CHROMA_DIR
    )

    print(f"Successfully added {len(docs)} chunks to the database.")
    return vector_store

def load_vector_store() -> Chroma:
    embeddings = get_embeddings()
    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=CHROMA_DIR
    )
    return vector_store

def get_retriever(vector_store: Chroma, source_id: str, k: int = 4):
    """
    Returns a retriever that ONLY searches within the specified file (source_id).
    """
    return vector_store.as_retriever(
        search_type='similarity',
        search_kwargs={
            "k": k,
            "filter": {"source_id": source_id} # Crucial for multi-file apps
        }
    )