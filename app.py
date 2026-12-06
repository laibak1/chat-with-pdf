"""
Chat with PDF - AI Assistant (RAG based)
-----------------------------------------
The user uploads a PDF and asks questions about it.
The app finds the most relevant parts of the PDF, asks the Gemini LLM to answer
using only those parts, and shows which page each answer came from.

Pipeline:  PDF -> Text -> Chunks -> Embeddings -> Vector Search -> LLM -> Answer + Sources
"""

import os
import time

import numpy as np
import streamlit as st
from google import genai
from google.genai import types
from pypdf import PdfReader

# ---------------- Settings ----------------
EMBED_MODEL = "gemini-embedding-001"   # converts text into vectors (numbers)
CHAT_MODEL = "gemini-3.5-flash-lite"       # writes the answers
# Backup models, tried in order if the main model is busy or unavailable
FALLBACK_MODELS = ["gemini-4-hydrogen", "gemini-3.5-flash"]
MAX_RETRIES = 3                        # attempts per model when the server is busy
CHUNK_SIZE = 1000                      # characters per chunk
CHUNK_OVERLAP = 200                    # overlap so sentences are not cut in half
TOP_K = 4                              # chunks given to the LLM per question
EMBED_BATCH = 100                      # chunks embedded per API call


# ---------------- Helper: call Gemini with retry + fallback ----------------
def generate(client, prompt, temperature):
    """Calls the LLM. If the server is busy (429/500/503), waits and retries,
    then switches to a backup model. Returns the response text."""
    last_error = None
    for model in [CHAT_MODEL] + FALLBACK_MODELS:
        for attempt in range(MAX_RETRIES):
            try:
                response = client.models.generate_content(
                    model=model,
                    contents=prompt,
                    config=types.GenerateContentConfig(temperature=temperature),
                )
                return response.text
            except Exception as e:
                last_error = e
                code = getattr(e, "code", None)
                if code in (429, 500, 503, 504):      # busy: wait 2s, 4s, then retry
                    time.sleep(2 ** (attempt + 1))
                    continue
                break                                  # e.g. 404 model not found: try next model
    raise last_error


def friendly_error(e):
    """Turns API errors into a short, readable message."""
    code = getattr(e, "code", None)
    if code == 503:
        return "⚠️ Google's Gemini servers are very busy right now. Please wait a minute and try again."
    if code == 429:
        return "⚠️ The free usage limit was reached. Please wait a minute and try again."
    if code in (400, 401, 403):
        return "⚠️ The API key is invalid or does not have access. Please check your Gemini API key."
    return f"⚠️ Error: {e}"


# ---------------- Step 1: Extract text from the PDF ----------------
def read_pdf(file):
    """Extracts the text of each page along with its page number."""
    reader = PdfReader(file)
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append({"page": i, "text": text})
    return pages


# ---------------- Step 2: Split text into chunks ----------------
def split_into_chunks(pages, source_name):
    """Splits each page into small overlapping chunks."""
    chunks = []
    step = CHUNK_SIZE - CHUNK_OVERLAP
    for p in pages:
        text = " ".join(p["text"].split())  # clean extra spaces/newlines
        for start in range(0, len(text), step):
            piece = text[start:start + CHUNK_SIZE]
            if len(piece) > 50:  # skip very small pieces
                chunks.append({"text": piece, "page": p["page"], "source": source_name})
            if start + CHUNK_SIZE >= len(text):
                break
    return chunks


# ---------------- Step 3: Create embeddings ----------------
def embed_texts(client, texts, task_type):
    """Converts texts into vectors (in batches)."""
    vectors = []
    for i in range(0, len(texts), EMBED_BATCH):
        batch = texts[i:i + EMBED_BATCH]
        result = client.models.embed_content(
            model=EMBED_MODEL,
            contents=batch,
            config=types.EmbedContentConfig(task_type=task_type),
        )
        vectors.extend(e.values for e in result.embeddings)
    arr = np.array(vectors, dtype=np.float32)
    # normalize so that dot product = cosine similarity
    arr /= np.linalg.norm(arr, axis=1, keepdims=True) + 1e-10
    return arr


# ---------------- Step 4: Find relevant chunks ----------------
def search(client, question, chunks, vectors, k=TOP_K):
    """Returns the chunks most similar to the question."""
    q_vec = embed_texts(client, [question], task_type="RETRIEVAL_QUERY")[0]
    scores = vectors @ q_vec
    best = np.argsort(scores)[::-1][:k]
    return [(chunks[i], float(scores[i])) for i in best]


# ---------------- Step 5: Generate the answer with the LLM ----------------
def answer_question(client, question, retrieved):
    context = "\n\n".join(
        f"[Source: {c['source']}, Page {c['page']}]\n{c['text']}" for c, _ in retrieved
    )
    prompt = f"""You are a helpful assistant that answers questions using ONLY the PDF context below.
If the answer is not in the context, say: "This information was not found in the PDF."
Answer in English. Mention the page number(s) you used.

CONTEXT:
{context}

QUESTION: {question}
"""
    return generate(client, prompt, temperature=0.2)


# ---------------- Step 6: Summary of the whole PDF ----------------
MAX_SUMMARY_CHARS = 300_000  # for very large PDFs, only this much text is sent


def summarize_pdfs(client, docs):
    """Sends the full text of each PDF to the LLM and returns a summary."""
    full_text = ""
    for name, text in docs.items():
        full_text += f"\n\n===== {name} =====\n{text}"
    full_text = full_text[:MAX_SUMMARY_CHARS]

    prompt = f"""Summarize the following PDF document(s) for a student.
Use this format with markdown headings:
### Overview
(2-3 sentences: what the document is about)
### Key Points
(5-8 bullet points covering the main ideas)
### Conclusion
(1-2 sentences)
If there is more than one PDF, give a separate summary for each.

DOCUMENT TEXT:
{full_text}
"""
    return generate(client, prompt, temperature=0.3)


# ---------------- Streamlit Interface ----------------
st.set_page_config(page_title="Chat with PDF", page_icon="📄", layout="wide")
st.title("📄 Chat with PDF – AI Assistant")
st.caption("Upload a PDF and ask anything about it. (RAG + Google Gemini)")

with st.sidebar:
    st.header("⚙️ Setup")
    api_key = st.text_input(
        "Gemini API Key", type="password", value=os.getenv("GEMINI_API_KEY", "")
    )
    st.markdown("[Get a free API key here](https://aistudio.google.com/apikey)")
    files = st.file_uploader("Upload PDF", type="pdf", accept_multiple_files=True)
    process = st.button("📥 Process PDFs", use_container_width=True)

    if "chunks" in st.session_state:
        st.success(
            f"✅ {st.session_state.n_files} PDF(s), "
            f"{len(st.session_state.chunks)} chunks ready"
        )
        make_summary = st.button("📝 Summarize PDF", use_container_width=True)
    else:
        make_summary = False
    if st.button("🗑️ Clear chat", use_container_width=True):
        st.session_state.messages = []

if "messages" not in st.session_state:
    st.session_state.messages = []

# Process the PDFs
if process:
    if not api_key:
        st.sidebar.error("Please enter your API key first.")
    elif not files:
        st.sidebar.error("Please upload at least one PDF.")
    else:
        client = genai.Client(api_key=api_key)
        all_chunks = []
        docs = {}  # full text of each PDF (for the summary)
        with st.spinner("Reading the PDF and building the index..."):
            for f in files:
                pages = read_pdf(f)
                docs[f.name] = "\n".join(p["text"] for p in pages)
                all_chunks.extend(split_into_chunks(pages, f.name))
            if not all_chunks:
                st.sidebar.error("No text found in the PDF (it may be a scanned PDF).")
            else:
                try:
                    vectors = embed_texts(
                        client, [c["text"] for c in all_chunks], "RETRIEVAL_DOCUMENT"
                    )
                except Exception as e:
                    st.sidebar.error(friendly_error(e))
                else:
                    st.session_state.chunks = all_chunks
                    st.session_state.vectors = vectors
                    st.session_state.docs = docs
                    st.session_state.n_files = len(files)
                    st.session_state.messages = []
                    st.rerun()

# Summary button clicked
if make_summary:
    if not api_key:
        st.sidebar.error("Please enter your API key first.")
    else:
        with st.spinner("Reading the whole PDF and writing a summary..."):
            try:
                client = genai.Client(api_key=api_key)
                summary = summarize_pdfs(client, st.session_state.docs)
            except Exception as e:
                summary = friendly_error(e)
        st.session_state.messages.append({"role": "user", "content": "📝 Summarize the PDF"})
        st.session_state.messages.append({"role": "assistant", "content": summary})

# Show previous chat
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("📚 Sources"):
                for s in msg["sources"]:
                    st.markdown(f"**{s['source']} – Page {s['page']}** (score {s['score']:.2f})")
                    st.caption(s["text"][:300] + "...")

# New question
question = st.chat_input("Ask a question about your PDF...")
if question:
    if "chunks" not in st.session_state:
        st.warning("Please upload a PDF from the sidebar and click 'Process PDFs' first.")
    elif not api_key:
        st.warning("Please enter your API key in the sidebar.")
    else:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    client = genai.Client(api_key=api_key)
                    retrieved = search(
                        client, question,
                        st.session_state.chunks, st.session_state.vectors,
                    )
                    answer = answer_question(client, question, retrieved)
                except Exception as e:
                    answer, retrieved = friendly_error(e), []
            st.markdown(answer)
            sources = [
                {"source": c["source"], "page": c["page"], "text": c["text"], "score": s}
                for c, s in retrieved
            ]
            if sources:
                with st.expander("📚 Sources"):
                    for s in sources:
                        st.markdown(f"**{s['source']} – Page {s['page']}** (score {s['score']:.2f})")
                        st.caption(s["text"][:300] + "...")

        st.session_state.messages.append(
            {"role": "assistant", "content": answer, "sources": sources}
        )
