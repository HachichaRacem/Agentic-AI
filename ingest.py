from pathlib import Path
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams
from langchain_community.document_loaders import (
    PyMuPDFLoader,
    TextLoader,
    CSVLoader,
    Docx2txtLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_qdrant import QdrantVectorStore

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
QDRANT_PATH = str(BASE_DIR / "qdrant_db")
COLLECTION_NAME = "embedded_iot_kb"
BATCH_SIZE = 64

def load_documents():
    docs = []
    for file in DATA_DIR.rglob("*"):
        ext = file.suffix.lower()
        if ext == ".pdf":
            docs.extend(PyMuPDFLoader(str(file)).load())
        elif ext == ".csv":
            docs.extend(CSVLoader(str(file), encoding="utf-8").load())
        elif ext == ".docx":
            docs.extend(Docx2txtLoader(str(file)).load())
        elif ext in [".md", ".txt", ".c", ".h", ".py", ".ino"]:
            docs.extend(TextLoader(str(file), encoding="utf-8").load())
    return docs

def main():
    ollama_url = input("Paste your Kaggle ngrok URL: ").strip().rstrip("/")

    raw_docs = load_documents()
    if not raw_docs:
        print("No supported files found in ./data")
        return

    splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=150)
    chunks = splitter.split_documents(raw_docs)
    print(f"Loaded {len(raw_docs)} page(s)/row(s) -> {len(chunks)} chunks.")

    embeddings = OllamaEmbeddings(
        model="nomic-embed-text",
        base_url=ollama_url,
        client_kwargs={"headers": {"ngrok-skip-browser-warning": "true"}},
    )

    # Probe 1 vector to get exact dimension (768 for nomic-embed-text) and verify ngrok works
    print("Testing connection to Kaggle Ollama...")
    dim = len(embeddings.embed_query("test"))
    print(f"Connected! Embedding dimension = {dim}")

    client = QdrantClient(path=QDRANT_PATH)
    if client.collection_exists(COLLECTION_NAME):
        client.delete_collection(COLLECTION_NAME)
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
    )

    vector_store = QdrantVectorStore(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding=embeddings,
    )

    total = len(chunks)
    for i in range(0, total, BATCH_SIZE):
        batch = chunks[i : i + BATCH_SIZE]
        vector_store.add_documents(batch)
        print(f"Indexed {min(i + BATCH_SIZE, total)} / {total} chunks", end="\r")

    print(f"\nDone! Stored {total} chunks in {QDRANT_PATH}")

if __name__ == "__main__":
    main()