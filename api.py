"""HTTP API for the React UI; model inference remains on the Kaggle Ollama URL."""

from functools import lru_cache
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse
import os

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from openai import OpenAI
from pydantic import BaseModel, Field
from qdrant_client import QdrantClient
from langchain.tools import tool
from langchain.agents import create_agent
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_qdrant import QdrantVectorStore


BASE_DIR = Path(__file__).resolve().parent
QDRANT_PATH = str(BASE_DIR / "qdrant_db")
COLLECTION_NAME = "embedded_iot_kb"

app = FastAPI(title="IoT Agent API", version="1.0.0")
allowed_origins = os.getenv(
    "CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in allowed_origins.split(",") if origin.strip()],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


class ConnectionRequest(BaseModel):
    ollama_url: str = Field(min_length=8, max_length=2048)


class ChatRequest(ConnectionRequest):
    question: str = Field(min_length=1, max_length=12000)
    top_k: int = Field(default=3, ge=1, le=6)
    verify: bool = False
    openrouter_api_key: Optional[str] = Field(default=None, max_length=512)


def normalize_url(value: str) -> str:
    url = value.strip().rstrip("/")
    parsed = urlparse(url)
    if parsed.scheme not in ("https", "http") or not parsed.netloc:
        raise HTTPException(status_code=422, detail="Enter a valid http:// or https:// Ollama URL.")
    return url


@lru_cache(maxsize=1)
def get_qdrant_client() -> QdrantClient:
    """Keep one local-storage client: Qdrant forbids multiple owners of the same folder."""
    return QdrantClient(path=QDRANT_PATH)


@lru_cache(maxsize=4)
def get_vector_store(base_url: str) -> QdrantVectorStore:
    embeddings = OllamaEmbeddings(
        model="nomic-embed-text",
        base_url=base_url,
        client_kwargs={"headers": {"ngrok-skip-browser-warning": "true"}},
    )
    return QdrantVectorStore(
        client=get_qdrant_client(),
        collection_name=COLLECTION_NAME,
        embedding=embeddings,
    )


def verify_response(question: str, draft: str, sources: list[dict], api_key: str) -> str:
    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)
    context = "\n\n".join(
        f"[{source['name']}]\n{source['text']}" for source in sources
    ) or "No DB chunks retrieved."
    prompt = f"""You are a strict technical fact-checker for an Embedded Systems & IoT AI agent.
Compare the DRAFT ANSWER against the RETRIEVED SOURCES and your engineering knowledge.

USER QUESTION:
{question}

RETRIEVED SOURCES FROM QDRANT:
{context}

LLAMA 3.2 3B DRAFT ANSWER:
{draft}

If the draft is accurate and supported, return a clean final answer and end with:
**Verification (DeepSeek):** Approved (no errors found).
If it has incorrect or unsupported claims, correct it and end with:
**Verification (DeepSeek):** Corrected — [one-sentence summary of what was fixed]."""
    try:
        completion = client.chat.completions.create(
            model="deepseek/deepseek-v4-flash",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
        )
        return completion.choices[0].message.content or draft
    except Exception as exc:
        return f"{draft}\n\n*Verifier skipped: {exc}*"


@app.get("/api/health")
def health():
    return {"status": "ok", "service": "IoT Agent"}


@app.post("/api/connect")
def connect(request: ConnectionRequest):
    url = normalize_url(request.ollama_url)
    try:
        # The same embedding request used by retrieval verifies Ollama and ngrok.
        embeddings = OllamaEmbeddings(
            model="nomic-embed-text",
            base_url=url,
            client_kwargs={"headers": {"ngrok-skip-browser-warning": "true"}},
        )
        embeddings.embed_query("connection test")
        get_vector_store(url)
        info = get_qdrant_client().get_collection(COLLECTION_NAME)
        return {
            "status": "connected",
            "collection": COLLECTION_NAME,
            "points": info.points_count or 0,
        }
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Could not reach the Kaggle Ollama endpoint or local Qdrant collection: {exc}",
        ) from exc


@app.post("/api/chat")
def chat(request: ChatRequest):
    url = normalize_url(request.ollama_url)
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="Question cannot be empty.")
    try:
        vector_store = get_vector_store(url)
        sources: list[dict] = []

        @tool
        def search_iot_knowledge_base(query: str) -> str:
            """Search the local Embedded Systems and IoT knowledge base for technical facts."""
            results = vector_store.similarity_search(query, k=request.top_k)
            sources.clear()
            formatted = []
            for index, doc in enumerate(results, 1):
                source_name = str(doc.metadata.get("source", "unknown"))
                text = doc.page_content
                sources.append({"name": Path(source_name).name, "text": text})
                formatted.append(f"[{index}] ({source_name}):\n{text}")
            return "\n\n".join(formatted) if formatted else "No matching records found."

        llm = ChatOllama(
            model="llama3.2:3b",
            base_url=url,
            temperature=0.1,
            num_ctx=8192,
            client_kwargs={"headers": {"ngrok-skip-browser-warning": "true"}},
        )
        agent = create_agent(
            model=llm,
            tools=[search_iot_knowledge_base],
            system_prompt=(
                "You are a helpful Embedded Systems & IoT assistant. Whenever the user asks "
                "a technical question about protocols, microcontrollers, MQTT, RTOS, or project "
                "notes, ALWAYS call search_iot_knowledge_base first and ground your answer in "
                "the retrieved data. Be clear when the sources do not contain the answer."
            ),
        )
        result = agent.invoke({"messages": [{"role": "user", "content": question}]})
        draft = result["messages"][-1].content
        if not isinstance(draft, str):
            draft = str(draft)

        answer = draft
        verified = bool(request.verify and request.openrouter_api_key)
        if verified:
            answer = verify_response(question, draft, sources, request.openrouter_api_key)
        return {
            "answer": answer,
            "draft": draft if verified else None,
            "verified": verified,
            "sources": sources,
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"The RAG request failed: {exc}") from exc


# Serve the built React app from the same origin when `npm run build` has been run.
frontend_dist = BASE_DIR / "frontend" / "dist"
if frontend_dist.exists():
    app.mount("/", StaticFiles(directory=frontend_dist, html=True), name="frontend")
