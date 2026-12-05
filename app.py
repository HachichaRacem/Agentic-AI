from pathlib import Path
import streamlit as st
from openai import OpenAI
from qdrant_client import QdrantClient
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain.tools import tool
from langchain.agents import create_agent

BASE_DIR = Path(__file__).resolve().parent
QDRANT_PATH = str(BASE_DIR / "qdrant_db")
COLLECTION_NAME = "embedded_iot_kb"

st.set_page_config(page_title="IoT Agent", page_icon="🤖")
st.title("🤖 IoT Agent")
st.caption("Llama 3.2 3B (Kaggle) + Qdrant Vector DB (Local) + Llama 3.3 70B Verifier (Groq)")

with st.sidebar:
    st.header("Connection")
    ollama_url = st.text_input(
        "Kaggle ngrok URL",
        placeholder="https://xxxx.ngrok-free.app",
    ).strip().rstrip("/")

    st.divider()
    use_verifier = st.checkbox("Verify answers with DeepSeek", value=True)
    groq_api_key = st.text_input("OpenRoute Key", type="password").strip()
    st.divider()
    top_k = st.slider("Chunks to retrieve (k)", 1, 6, 3)

if not ollama_url:
    st.info("Paste your Kaggle ngrok URL in the sidebar to start chatting.")
    st.stop()


@st.cache_resource
def get_vector_store(base_url: str):
    embeddings = OllamaEmbeddings(
        model="nomic-embed-text",
        base_url=base_url,
        client_kwargs={"headers": {"ngrok-skip-browser-warning": "true"}},
    )
    client = QdrantClient(path=QDRANT_PATH)
    return QdrantVectorStore(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding=embeddings,
    )


def verify_response(question: str, draft: str, sources: list, api_key: str) -> str:
    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
    )
    context = (
        "\n\n".join(f"[{src}]\n{txt}" for src, txt in sources)
        or "No DB chunks retrieved."
    )

    verification_prompt = f"""You are a strict technical fact-checker for an Embedded Systems & IoT AI agent.
Compare the DRAFT ANSWER against the RETRIEVED SOURCES and your engineering knowledge.

USER QUESTION:
{question}

RETRIEVED SOURCES FROM QDRANT:
{context}

LLAMA 3.2 3B DRAFT ANSWER:
{draft}

Instructions:
1. If the draft is accurate and supported by the sources, return a clean final answer and end with: "**Verification (DeepSeek):** Approved (no errors found)."
2. If the draft has wrong specs, pin counts, or unsupported claims, return the corrected answer and end with: "**Verification (DeepSeek):** Corrected — [1-sentence summary of what was fixed]."
"""
    try:
        completion = client.chat.completions.create(
            model="deepseek/deepseek-v4-flash",
            messages=[{"role": "user", "content": verification_prompt}],
            temperature=0.1,
        )
        return completion.choices[0].message.content
    except Exception as e:
        return f"{draft}\n\n*⚠️ Verifier skipped ({e})*"

vector_store = get_vector_store(ollama_url)

# Keep track of retrieved chunks per turn so we can show sources in the UI
last_sources = []


@tool
def search_iot_knowledge_base(query: str) -> str:
    """Search the local Embedded Systems and IoT Qdrant database for technical facts, protocols, MCUs, MQTT, and FreeRTOS notes."""
    results = vector_store.similarity_search(query, k=top_k)
    last_sources.clear()
    formatted = []
    for i, doc in enumerate(results, 1):
        src = doc.metadata.get("source", "unknown")
        last_sources.append((src, doc.page_content))
        formatted.append(f"[{i}] ({src}):\n{doc.page_content}")
    return "\n\n".join(formatted) if formatted else "No matching records found."


llm = ChatOllama(
    model="llama3.2:3b",
    base_url=ollama_url,
    temperature=0.1,
    num_ctx=8192,
    client_kwargs={"headers": {"ngrok-skip-browser-warning": "true"}},
)

agent = create_agent(
    model=llm,
    tools=[search_iot_knowledge_base],
    system_prompt=(
        "You are a helpful Embedded Systems & IoT assistant. "
        "Whenever the user asks a technical question about protocols, microcontrollers, "
        "MQTT, RTOS, or project notes, ALWAYS call search_iot_knowledge_base first "
        "and ground your answer in the retrieved data."
    ),
)

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Ask about I2C, SPI, ESP32, STM32, MQTT, or FreeRTOS..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        last_sources.clear()

        with st.spinner("Thinking and querying Qdrant..."):
            result = agent.invoke(
                {"messages": [{"role": "user", "content": prompt}]}
            )
            draft = result["messages"][-1].content

        if use_verifier and groq_api_key:
            with st.spinner("Verifying answer with DeepSeek..."):
                answer = verify_response(prompt, draft, last_sources, groq_api_key)
        else:
            answer = draft

        st.markdown(answer)

        if use_verifier and groq_api_key:
            with st.expander("Original Llama 3.2 3B draft"):
                st.caption(draft)

        if last_sources:
            with st.expander("Sources retrieved from Qdrant"):
                for src, text in last_sources:
                    st.markdown(f"**{src}**")
                    st.caption(text)

    st.session_state.messages.append({"role": "assistant", "content": answer})
