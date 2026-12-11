"""
Chat with PDF - AI Assistant (RAG based)
-----------------------------------------
The user uploads a PDF and can:
  1. Ask questions (by typing or by voice) and get answers grounded in the PDF,
     with the page numbers they came from, and listen to the answers.
  2. Get a one-click summary of the whole document.
  3. Generate a multiple-choice quiz from the PDF, take it, and see the score,
     explanations and weak topics.

Pipeline:  PDF -> Text -> Chunks -> Embeddings -> Vector Search -> LLM -> Answer + Sources
"""

import hashlib
import json
import os
import re
import time

import numpy as np
import streamlit as st
import streamlit.components.v1 as components
from google import genai
from google.genai import types
from pypdf import PdfReader

# ---------------- Settings ----------------
EMBED_MODEL = "gemini-embedding-001"        # converts text into vectors (numbers)
CHAT_MODEL = "gemini-3.5-flash-lite"        # writes answers, summaries, quizzes and transcripts
# Backup models, tried in order if the main model is busy or unavailable
FALLBACK_MODELS = ["gemini-4-hydrogen", "gemini-3.5-flash"]
MAX_RETRIES = 3                             # attempts per model when the server is busy
CHUNK_SIZE = 1000                           # characters per chunk
CHUNK_OVERLAP = 200                         # overlap so sentences are not cut in half
TOP_K = 4                                   # chunks given to the LLM per question
EMBED_BATCH = 100                           # chunks embedded per API call
MAX_DOC_CHARS = 300_000                     # max text sent for a summary or quiz


# ---------------- Helper: call Gemini with retry + fallback ----------------
def generate(client, contents, temperature, json_mode=False):
    """Calls the LLM. If the server is busy (429/500/503), waits and retries,
    then switches to a backup model. Returns the response text."""
    config = types.GenerateContentConfig(temperature=temperature)
    if json_mode:
        config = types.GenerateContentConfig(temperature=temperature, response_mime_type="application/json")
    last_error = None
    for model in [CHAT_MODEL] + FALLBACK_MODELS:
        for attempt in range(MAX_RETRIES):
            try:
                response = client.models.generate_content(model=model, contents=contents, config=config)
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
def all_text(docs):
    """Joins the text of all PDFs (with page markers), up to the size limit."""
    full = ""
    for name, text in docs.items():
        full += f"\n\n===== {name} =====\n{text}"
    return full[:MAX_DOC_CHARS]


def summarize_pdfs(client, docs):
    """Sends the full text of each PDF to the LLM and returns a summary."""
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
{all_text(docs)}
"""
    return generate(client, prompt, temperature=0.3)


# ---------------- Step 7: Quiz generator ----------------
def parse_json(text):
    """Reads JSON from the model reply, even if it is wrapped in ``` fences."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    data = json.loads(text)
    if isinstance(data, dict):  # e.g. {"questions": [...]}
        data = next((v for v in data.values() if isinstance(v, list)), [])
    return data


def clean_quiz(items):
    """Keeps only well-formed questions: 4 options and a valid answer index."""
    quiz = []
    for q in items if isinstance(items, list) else []:
        try:
            options = [str(o).strip() for o in q["options"]]
            answer = int(q["answer"])
            if len(options) == 4 and 0 <= answer < 4 and str(q["question"]).strip():
                page = q.get("page")
                quiz.append({
                    "question": str(q["question"]).strip(),
                    "options": options,
                    "answer": answer,
                    "explanation": str(q.get("explanation", "")).strip(),
                    "page": int(page) if str(page).isdigit() else None,
                    "topic": str(q.get("topic", "General")).strip() or "General",
                })
        except (KeyError, TypeError, ValueError):
            continue
    return quiz


def make_quiz(client, docs, n_questions, difficulty):
    """Asks the LLM to write a multiple-choice quiz based only on the PDF text."""
    prompt = f"""Create a multiple-choice quiz of exactly {n_questions} questions from the document below.
Difficulty: {difficulty}.
Rules:
- Use ONLY information found in the document.
- Each question has exactly 4 options and exactly one correct option.
- Mix different parts of the document; do not repeat questions.
- The page number is shown in the text as [Page N]; give the page where the answer is found.

Return ONLY a JSON array. Each item must have these keys:
"question" (string), "options" (array of 4 strings), "answer" (index 0-3 of the correct option),
"explanation" (one sentence why it is correct), "page" (integer), "topic" (2-4 word topic name).

DOCUMENT TEXT:
{all_text(docs)}
"""
    for _ in range(2):  # one extra try if the reply cannot be read
        try:
            quiz = clean_quiz(parse_json(generate(client, prompt, temperature=0.4, json_mode=True)))
        except (json.JSONDecodeError, AttributeError):
            continue
        if quiz:
            return quiz[:n_questions]
    raise ValueError("The quiz could not be created. Please try again.")


# ---------------- Step 8: Voice ----------------
def transcribe(client, audio_bytes, mime_type):
    """Converts a spoken question (audio) into text using Gemini."""
    prompt = ("Transcribe this audio recording exactly as spoken. The speaker is asking a question. "
              "Return only the transcript text, nothing else. If there is no clear speech, return EMPTY.")
    text = generate(client, [types.Part.from_bytes(data=audio_bytes, mime_type=mime_type), prompt], temperature=0).strip()
    return "" if text.upper().strip(". ") == "EMPTY" else text


def speak_button(text):
    """A small 'Listen' button that reads the text aloud with the browser's built-in voice."""
    plain = re.sub(r"[#*_`>|]", "", text)               # remove markdown symbols
    plain = re.sub(r"\[(.*?)\]\(.*?\)", r"\1", plain)   # keep link text only
    # Safely encode the text as a JavaScript string: < > & are escaped so the
    # AI's text can never break out of the script and run as code.
    js_text = json.dumps(plain).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    html = f"""
      <div style="font-family:sans-serif;display:flex;gap:8px">
        <button id="play" style="padding:5px 12px;border-radius:8px;border:1px solid #ccc;background:#f5f5ff;cursor:pointer">🔊 Listen</button>
        <button id="stop" style="padding:5px 12px;border-radius:8px;border:1px solid #ccc;background:#fff;cursor:pointer">⏹ Stop</button>
      </div>
      <script>
        const text = {js_text};
        document.getElementById("play").onclick = () => {{
          speechSynthesis.cancel();
          const u = new SpeechSynthesisUtterance(text);
          u.lang = "en-US"; u.rate = 1;
          speechSynthesis.speak(u);
        }};
        document.getElementById("stop").onclick = () => speechSynthesis.cancel();
      </script>"""
    if hasattr(st, "iframe"):          # newer Streamlit
        st.iframe(html, height=42)
    else:                              # older Streamlit
        components.html(html, height=42)


# ---------------- Streamlit Interface ----------------
st.set_page_config(page_title="Chat with PDF", page_icon="📄", layout="wide")
st.title("📄 Chat with PDF – AI Assistant")
st.caption("Upload a PDF, ask anything by typing or by voice, get a summary, and test yourself with a quiz. (RAG + Google Gemini)")

defaults = {"messages": [], "voice_round": 0, "quiz": None, "quiz_round": 0, "quiz_done": False, "quiz_scores": []}
for k, v in defaults.items():
    st.session_state.setdefault(k, v)

with st.sidebar:
    st.header("⚙️ Setup")
    api_key = st.text_input("Gemini API Key", type="password", value=os.getenv("GEMINI_API_KEY", ""))
    st.markdown("[Get a free API key here](https://aistudio.google.com/apikey)")
    files = st.file_uploader("Upload PDF", type="pdf", accept_multiple_files=True)
    process = st.button("📥 Process PDFs", use_container_width=True)

    ready = "chunks" in st.session_state
    make_summary = False
    mode = "💬 Chat"
    if ready:
        st.success(f"✅ {st.session_state.n_files} PDF(s), {len(st.session_state.chunks)} chunks ready")
        mode = st.radio("Mode", ["💬 Chat", "🧠 Quiz"], horizontal=True)
        if mode == "💬 Chat":
            make_summary = st.button("📝 Summarize PDF", use_container_width=True)
            if st.button("🗑️ Clear chat", use_container_width=True):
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
        docs = {}  # full text of each PDF with page markers (for the summary and quiz)
        with st.spinner("Reading the PDF and building the index..."):
            for f in files:
                pages = read_pdf(f)
                docs[f.name] = "\n".join(f"[Page {p['page']}]\n{p['text']}" for p in pages)
                all_chunks.extend(split_into_chunks(pages, f.name))
            if not all_chunks:
                st.sidebar.error("No text found in the PDF (it may be a scanned PDF).")
            else:
                try:
                    vectors = embed_texts(client, [c["text"] for c in all_chunks], "RETRIEVAL_DOCUMENT")
                except Exception as e:
                    st.sidebar.error(friendly_error(e))
                else:
                    st.session_state.update(chunks=all_chunks, vectors=vectors, docs=docs, n_files=len(files),
                                            messages=[], quiz=None, quiz_done=False, quiz_scores=[])
                    st.rerun()


def show_sources(sources):
    if sources:
        with st.expander("📚 Sources"):
            for s in sources:
                st.markdown(f"**{s['source']} – Page {s['page']}** (score {s['score']:.2f})")
                st.caption(s["text"][:300] + "...")


def ask(question, via_voice=False):
    """Answers a question (typed or spoken) and adds it to the chat."""
    st.session_state.messages.append({"role": "user", "content": ("🎤 " if via_voice else "") + question})
    with st.chat_message("user"):
        st.markdown(("🎤 " if via_voice else "") + question)
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                client = genai.Client(api_key=api_key)
                retrieved = search(client, question, st.session_state.chunks, st.session_state.vectors)
                answer = answer_question(client, question, retrieved)
            except Exception as e:
                answer, retrieved = friendly_error(e), []
        st.markdown(answer)
        sources = [{"source": c["source"], "page": c["page"], "text": c["text"], "score": s} for c, s in retrieved]
        show_sources(sources)
        if retrieved:
            speak_button(answer)
    st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})


# =====================================================================
#  CHAT MODE
# =====================================================================
if mode == "💬 Chat":
    if make_summary:
        if not api_key:
            st.sidebar.error("Please enter your API key first.")
        else:
            with st.spinner("Reading the whole PDF and writing a summary..."):
                try:
                    summary = summarize_pdfs(genai.Client(api_key=api_key), st.session_state.docs)
                except Exception as e:
                    summary = friendly_error(e)
            st.session_state.messages.append({"role": "user", "content": "📝 Summarize the PDF"})
            st.session_state.messages.append({"role": "assistant", "content": summary, "speak": True})

    # Show previous chat
    for i, msg in enumerate(st.session_state.messages):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            show_sources(msg.get("sources"))
            if msg["role"] == "assistant" and (msg.get("sources") or msg.get("speak")):
                speak_button(msg["content"])

    # Voice question
    if ready:
        audio = st.audio_input("🎤 Ask by voice (click the mic, speak your question, then click stop)",
                               key=f"voice_{st.session_state.voice_round}")
        if audio is not None:
            if not api_key:
                st.warning("Please enter your API key in the sidebar.")
            else:
                with st.spinner("Listening to your question..."):
                    try:
                        spoken = transcribe(genai.Client(api_key=api_key), audio.getvalue(), audio.type or "audio/wav")
                    except Exception as e:
                        spoken = None
                        st.error(friendly_error(e))
                st.session_state.voice_round += 1   # clears the recorder for the next question
                if spoken:
                    ask(spoken, via_voice=True)
                    st.rerun()
                elif spoken == "":
                    st.warning("I could not hear a question. Please try again and speak clearly.")

    # Typed question
    question = st.chat_input("Ask a question about your PDF...")
    if question:
        if not ready:
            st.warning("Please upload a PDF from the sidebar and click 'Process PDFs' first.")
        elif not api_key:
            st.warning("Please enter your API key in the sidebar.")
        else:
            ask(question)
            st.rerun()   # redraw so the new answer appears above the voice recorder

# =====================================================================
#  QUIZ MODE
# =====================================================================
else:
    st.subheader("🧠 Quiz Generator")
    quiz = st.session_state.quiz

    if quiz is None:
        st.write("Test your understanding of the PDF. The AI writes multiple-choice questions only from your document.")
        c1, c2 = st.columns(2)
        n_q = c1.selectbox("Number of questions", [5, 10, 15], index=0)
        level = c2.selectbox("Difficulty", ["Easy", "Medium", "Hard"], index=1)
        if st.button("✨ Generate Quiz", type="primary"):
            if not api_key:
                st.warning("Please enter your API key in the sidebar.")
            else:
                with st.spinner("Reading the PDF and writing questions..."):
                    try:
                        st.session_state.quiz = make_quiz(genai.Client(api_key=api_key), st.session_state.docs, n_q, level)
                        st.session_state.quiz_done = False
                        st.session_state.quiz_round += 1
                        st.rerun()
                    except Exception as e:
                        st.error(friendly_error(e) if getattr(e, "code", None) else f"⚠️ {e}")
    else:
        done = st.session_state.quiz_done
        rnd = st.session_state.quiz_round
        answers = [st.session_state.get(f"q_{rnd}_{i}") for i in range(len(quiz))]
        answered = sum(a is not None for a in answers)
        if not done:
            st.progress(answered / len(quiz), text=f"Answered {answered} of {len(quiz)}")

        for i, q in enumerate(quiz):
            st.markdown(f"**Q{i + 1}. {q['question']}**")
            choice = st.radio("Choose an answer", q["options"], index=None, key=f"q_{rnd}_{i}",
                              disabled=done, label_visibility="collapsed")
            if done:
                correct = q["options"][q["answer"]]
                page = f" (Page {q['page']})" if q["page"] else ""
                if choice == correct:
                    st.success(f"✅ Correct! {q['explanation']}{page}")
                else:
                    st.error(f"❌ {'Your answer: ' + choice + ' · ' if choice else 'Not answered · '}"
                             f"Correct answer: **{correct}**. {q['explanation']}{page}")
            st.divider()

        if not done:
            if st.button("✅ Submit Quiz", type="primary"):
                score = sum(a == q["options"][q["answer"]] for a, q in zip(answers, quiz))
                st.session_state.quiz_scores.append(round(score / len(quiz) * 100))
                st.session_state.quiz_done = True
                st.rerun()
        else:
            score = sum(a == q["options"][q["answer"]] for a, q in zip(answers, quiz))
            pct = round(score / len(quiz) * 100)
            c1, c2, c3 = st.columns(3)
            c1.metric("Score", f"{score} / {len(quiz)}")
            c2.metric("Percentage", f"{pct}%")
            c3.metric("Grade", "Excellent 🌟" if pct >= 80 else "Good 👍" if pct >= 60 else "Keep practising 📚")
            weak = sorted({q["topic"] for a, q in zip(answers, quiz) if a != q["options"][q["answer"]]})
            if weak:
                st.warning("📌 Topics to revise: " + ", ".join(weak))
            else:
                st.balloons()
                st.success("🎉 Perfect score! You know this document very well.")
            if len(st.session_state.quiz_scores) > 1:
                st.caption("Your quiz scores (%) in this session")
                st.line_chart(st.session_state.quiz_scores)
            if st.button("🔁 New Quiz"):
                st.session_state.quiz = None
                st.rerun()
