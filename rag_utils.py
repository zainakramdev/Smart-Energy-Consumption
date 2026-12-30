import os
import tempfile
from typing import List, Tuple, Optional
from pathlib import Path
import logging
import re
from collections import Counter
from math import sqrt

# Default values for when dependencies are not available
PROJECT_DATA_DIR = os.getenv("PROJECT_DATA_DIR", "./secpars_app/project_data")
CHROMA_DIR = os.getenv("CHROMA_DIR", "./secpars_app/chroma_db")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

# Try to import optional dependencies
try:
    from langchain_huggingface import HuggingFaceEmbeddings
    from langchain_chroma import Chroma
    from langchain.text_splitter import RecursiveCharacterTextSplitter
    LANGCHAIN_AVAILABLE = True
except ImportError:
    LANGCHAIN_AVAILABLE = False

try:
    import chromadb
    CHROMADB_AVAILABLE = True
except ImportError:
    CHROMADB_AVAILABLE = False


class LightweightVectorStore:
    """Dependency-light RAG index for environments without embedding models."""

    def __init__(self):
        self.documents = []

    def add_texts(self, texts):
        for text in texts:
            cleaned = text.strip()
            if cleaned:
                self.documents.append(cleaned)

    def similarity_search_with_score(self, query, k=5):
        if not self.documents:
            return []
        query_terms = set(re.findall(r"[a-z0-9]+", query.lower()))
        scored = []
        for document in self.documents:
            document_terms = Counter(re.findall(r"[a-z0-9]+", document.lower()))
            overlap = sum(
                1 for term in query_terms
                if term in document_terms
            )
            score = overlap / max(1, sqrt(len(query_terms) * max(1, len(document_terms))))
            scored.append((LightweightDocument(document), score))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:k]


class LightweightDocument:
    def __init__(self, page_content):
        self.page_content = page_content

def build_or_load_vectorstore(data_dir: str = PROJECT_DATA_DIR) -> Optional[object]:
    """Build or load vector store with error handling"""
    if not LANGCHAIN_AVAILABLE or not CHROMADB_AVAILABLE:
        store = LightweightVectorStore()
        directory = Path(data_dir)
        if directory.exists():
            texts = []
            for file_path in directory.rglob("*"):
                if file_path.is_file() and file_path.suffix.lower() in (".txt", ".md", ".csv"):
                    try:
                        texts.append(file_path.read_text(encoding="utf-8", errors="ignore"))
                    except Exception:
                        continue
            store.add_texts(texts)
        return store if store.documents else None
    
    try:
        embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
        vectorstore = Chroma(persist_directory=CHROMA_DIR, embedding_function=embeddings)
        return vectorstore
    except Exception as e:
        logging.error(f"Vectorstore init failed: {e}")
        return None

def ingest_directory_into_store(directory_path: str, vectorstore: Optional[object] = None) -> bool:
    """Ingest documents from directory into vector store"""
    if not LANGCHAIN_AVAILABLE or not CHROMADB_AVAILABLE:
        store = vectorstore or build_or_load_vectorstore(directory_path)
        if not isinstance(store, LightweightVectorStore):
            return False
        directory = Path(directory_path)
        texts = []
        if directory.exists():
            for file_path in directory.rglob("*"):
                if file_path.is_file() and file_path.suffix.lower() in (".txt", ".md", ".csv"):
                    try:
                        texts.append(file_path.read_text(encoding="utf-8", errors="ignore"))
                    except Exception:
                        continue
        store.add_texts(texts)
        return bool(texts)
    
    if vectorstore is None:
        vectorstore = build_or_load_vectorstore()
        if vectorstore is None:
            return False
    
    try:
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        directory = Path(directory_path)
        if not directory.exists():
            return False
        
        texts: List[str] = []
        for file_path in directory.rglob("*.txt"):
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    texts.append(f.read())
            except Exception:
                continue
        
        if not texts:
            return False
        
        chunks = text_splitter.split_text("\n".join(texts))
        vectorstore.add_texts(chunks)
        return True
    except Exception as e:
        logging.error(f"Ingest failed: {e}")
        return False

def add_uploaded_file(file_content: str, filename: str, vectorstore: Optional[object] = None) -> bool:
    """Add uploaded file to vector store"""
    if not LANGCHAIN_AVAILABLE or not CHROMADB_AVAILABLE:
        if isinstance(vectorstore, LightweightVectorStore):
            vectorstore.add_texts([file_content])
            return bool(file_content.strip())
        return False
    
    if vectorstore is None:
        vectorstore = build_or_load_vectorstore()
        if vectorstore is None:
            return False
    
    try:
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = text_splitter.split_text(file_content)
        vectorstore.add_texts(chunks)
        return True
    except Exception as e:
        logging.error(f"Upload add failed: {e}")
        return False

def retrieve_with_scores(query: str, vectorstore: Optional[object] = None, k: int = 5) -> List[Tuple[str, float]]:
    """Retrieve documents with similarity scores"""
    if not LANGCHAIN_AVAILABLE or not CHROMADB_AVAILABLE:
        if isinstance(vectorstore, LightweightVectorStore):
            try:
                results = vectorstore.similarity_search_with_score(query, k=k)
                return [(doc.page_content, score) for doc, score in results]
            except Exception as exc:
                logging.error(f"Retrieve failed: {exc}")
                return []
        return []
    
    if vectorstore is None:
        vectorstore = build_or_load_vectorstore()
        if vectorstore is None:
            return []
    
    try:
        results = vectorstore.similarity_search_with_score(query, k=k)
        return [(doc.page_content, score) for doc, score in results]
    except Exception as e:
        logging.error(f"Retrieve failed: {e}")
        return []
