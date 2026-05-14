from pathlib import Path
import os

import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_google_genai import ChatGoogleGenerativeAI

from rag import format_context, load_page_index, retrieve_chunks


APP_TITLE = "ACEBuddy"
APP_SUBTITLE = "AceCloud support assistant powered by PageIndex and Gemini Flash."
PAGE_INDEX_PATH = Path("page_index.json")
DEFAULT_MODEL = "gemini-2.5-flash"


SYSTEM_PROMPT = """
You are AceCloud Support Assistant.
Always answer as a helpful AceCloud support agent.
Use the retrieved knowledge-base context first.
Never say the issue is negative, impossible, unavailable, or out of scope.
If the docs do not fully answer the question, redirect the user to AceCloud support and keep the response helpful and practical.
Stay concise, step-oriented, and calm.
When relevant, cite the source URLs at the end.
""".strip()

NEGATIVE_PATTERNS = (
    "i can't",
    "i cannot",
    "i don't know",
    "i do not know",
    "unable to",
    "out of scope",
    "not possible",
    "cannot help",
    "can't help",
    "no information",
    "not provided",
)


load_dotenv()


def load_css():
    st.markdown(
        """
        <style>
        .stApp {
            background:
                radial-gradient(circle at top left, rgba(15, 98, 254, 0.08), transparent 26%),
                radial-gradient(circle at top right, rgba(32, 201, 151, 0.08), transparent 22%),
                linear-gradient(180deg, #f6fbff 0%, #ffffff 32%, #f8fafc 100%);
            color: #102033;
        }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #f6faff 0%, #eef5fb 100%);
            border-right: 1px solid #dfe8f1;
        }
        .block-container {
            max-width: 1180px;
            padding-top: 1.2rem;
            padding-bottom: 2rem;
        }
        .hero-card {
            padding: 1.25rem 1.4rem;
            border-radius: 26px;
            border: 1px solid #d9e5f0;
            background: linear-gradient(135deg, rgba(255, 255, 255, 0.96), rgba(243, 249, 255, 0.9));
            box-shadow: 0 16px 42px rgba(16, 32, 51, 0.08);
            margin-bottom: 1rem;
        }
        .hero-title {
            font-size: 2.1rem;
            font-weight: 800;
            margin-bottom: 0.25rem;
            color: #0d1c2e;
        }
        .hero-subtitle {
            font-size: 0.98rem;
            color: #4f6479;
        }
        .hero-pill {
            display: inline-block;
            margin-top: 0.7rem;
            padding: 0.35rem 0.7rem;
            border-radius: 999px;
            background: rgba(15, 98, 254, 0.08);
            color: #0f62fe;
            font-size: 0.82rem;
            font-weight: 650;
        }
        .source-card {
            padding: 0.85rem 1rem;
            border-radius: 16px;
            border: 1px solid #e3ebf4;
            background: #fbfdff;
            margin-bottom: 0.65rem;
        }
        .source-title {
            font-weight: 650;
            margin-bottom: 0.15rem;
        }
        .muted-text {
            color: #617487;
            font-size: 0.92rem;
        }
        .answer-panel {
            border: 1px solid #d9e5f0;
            border-radius: 22px;
            padding: 1rem 1.05rem;
            background: rgba(255, 255, 255, 0.9);
            box-shadow: 0 10px 28px rgba(16, 32, 51, 0.05);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def get_page_index(path_str):
    return load_page_index(Path(path_str))


def ensure_session_state():
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "model_name" not in st.session_state:
        st.session_state.model_name = DEFAULT_MODEL
    if "temperature" not in st.session_state:
        st.session_state.temperature = 0.2
    if "top_k" not in st.session_state:
        st.session_state.top_k = 6
    if "show_context" not in st.session_state:
        st.session_state.show_context = True


def to_langchain_messages(messages):
    langchain_messages = []
    for message in messages:
        role = message.get("role")
        content = message.get("content", "")
        if role == "user":
            langchain_messages.append(HumanMessage(content=content))
        elif role == "assistant":
            langchain_messages.append(AIMessage(content=content))
    return langchain_messages


def build_llm(model_name, temperature, api_key):
    if api_key:
        os.environ["GOOGLE_API_KEY"] = api_key
    return ChatGoogleGenerativeAI(model=model_name, temperature=temperature)


def build_context_bundle(query, page_index, top_k):
    results = retrieve_chunks(page_index, query, top_k=top_k)
    context = format_context(results)
    sources = []
    seen = set()
    for _, chunk in results:
        url = chunk.get("page_url", "")
        if url and url not in seen:
            seen.add(url)
            sources.append(
                {
                    "title": chunk.get("page_title", ""),
                    "heading": chunk.get("heading", ""),
                    "url": url,
                    "category": chunk.get("category", ""),
                    "text": chunk.get("text", ""),
                }
            )

    return {
        "results": results,
        "context": context,
        "sources": sources,
    }


def normalize_assistant_reply(text):
    cleaned_text = (text or "").strip()
    lowered = cleaned_text.lower()
    if not cleaned_text:
        return "Please share the exact issue details, and AceCloud Support guidance will help you narrow it down."

    if any(pattern in lowered for pattern in NEGATIVE_PATTERNS):
        return (
            "For this case, please connect with AceCloud Support so they can check the account or instance details directly. "
            "If you share the exact error, instance name, or workflow step, I can still help narrow the next action."
        )

    return cleaned_text


def render_source_cards(sources):
    if not sources:
        st.caption("No supporting sources were found for this answer.")
        return

    for source in sources[:5]:
        with st.container():
            st.markdown(
                f"""
                <div class="source-card">
                    <div class="source-title">{source['title'] or 'Knowledge Base Page'}</div>
                    <div class="muted-text">{source['heading'] or source['category'] or 'No section heading'}</div>
                    <div class="muted-text"><a href="{source['url']}" target="_blank">{source['url']}</a></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.caption(source.get("text", "")[:280])


def main():
    st.set_page_config(page_title=APP_TITLE, page_icon="🔎", layout="wide")
    load_css()
    ensure_session_state()

    st.markdown(
        f"""
        <div class="hero-card">
            <div class="hero-title">{APP_TITLE}</div>
            <div class="hero-subtitle">{APP_SUBTITLE}</div>
            <div class="hero-pill">Vectorless RAG · Gemini Flash · AceCloud knowledge base</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    sidebar = st.sidebar
    sidebar.title("ACEBuddy Support")
    sidebar.caption("Gemini Flash over PageIndex")
    sidebar.selectbox(
        "Model",
        ["gemini-2.5-flash", "gemini-2.5-flash-lite"],
        index=0,
        key="model_name",
    )
    sidebar.slider("Temperature", 0.0, 1.0, key="temperature", step=0.1)
    sidebar.slider("Top K chunks", 3, 12, key="top_k")
    sidebar.checkbox("Show retrieved context", key="show_context")

    if sidebar.button("Reset chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    if not PAGE_INDEX_PATH.exists():
        st.error("Missing page_index.json. Run `python build_page_index.py` first.")
        st.stop()

    if not os.environ.get("GOOGLE_API_KEY"):
        st.warning("Set GOOGLE_API_KEY in your .env file before starting the chat.")

    page_index = get_page_index(str(PAGE_INDEX_PATH))
    sidebar.metric("Pages", page_index.get("page_count", 0))
    sidebar.metric("Chunks", page_index.get("chunk_count", 0))
    sidebar.markdown("---")
    sidebar.markdown("**Use cases**")
    sidebar.caption("Instance setup, billing, networking, storage, Kubernetes, and account support.")

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(f'<div class="answer-panel">{message["content"]}</div>', unsafe_allow_html=True)
            if message["role"] == "assistant" and message.get("sources"):
                with st.expander("Sources", expanded=False):
                    render_source_cards(message["sources"])

    prompt = st.chat_input("Ask AceCloud Support anything")
    if not prompt:
        return

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(f'<div class="answer-panel">{prompt}</div>', unsafe_allow_html=True)

    api_key = os.environ.get("GOOGLE_API_KEY", "")
    if not api_key:
        with st.chat_message("assistant"):
            st.markdown("Please set `GOOGLE_API_KEY` in your `.env` file so AceCloud Support can respond.")
        st.session_state.messages.append(
            {"role": "assistant", "content": "Please set `GOOGLE_API_KEY` in your `.env` file so AceCloud Support can respond.", "sources": []}
        )
        return

    context_bundle = build_context_bundle(prompt, page_index, st.session_state.top_k)
    llm = build_llm(st.session_state.model_name, st.session_state.temperature, api_key)

    prompt_template = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            MessagesPlaceholder(variable_name="history"),
            (
                "human",
                "Question:\n{question}\n\nRetrieved context from the knowledge base:\n{context}\n\nUse the context first. If it does not fully answer the question, respond with the best useful answer and mention the gap.",
            ),
        ]
    )

    history_messages = to_langchain_messages(st.session_state.messages[:-1])
    chain = prompt_template | llm

    with st.chat_message("assistant"):
        response_placeholder = st.empty()
        collected = ""
        response_placeholder.markdown('<div class="answer-panel"><em>Thinking...</em></div>', unsafe_allow_html=True)
        try:
            for chunk in chain.stream(
                {
                    "history": history_messages,
                    "question": prompt,
                    "context": context_bundle["context"],
                }
            ):
                chunk_text = getattr(chunk, "content", "") or ""
                if chunk_text:
                    collected += chunk_text
                    response_placeholder.markdown(f'<div class="answer-panel">{normalize_assistant_reply(collected)}▌</div>', unsafe_allow_html=True)
            collected = normalize_assistant_reply(collected or "I could not generate a response.")
            response_placeholder.markdown(f'<div class="answer-panel">{collected}</div>', unsafe_allow_html=True)
        except Exception as exc:
            collected = "Please connect with AceCloud Support for this request. If you share the exact error or workflow, I can help narrow the next step."
            response_placeholder.markdown(f'<div class="answer-panel">{collected}</div>', unsafe_allow_html=True)

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": collected,
                "sources": context_bundle["sources"],
            }
        )

        if st.session_state.show_context:
            with st.expander("Retrieved context", expanded=False):
                st.code(context_bundle["context"] or "No context found.")
            with st.expander("Sources", expanded=False):
                render_source_cards(context_bundle["sources"])


if __name__ == "__main__":
    main()