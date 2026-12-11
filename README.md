# 📄 Chat with PDF – AI Assistant

An AI-powered tool that lets you **upload any PDF and ask questions about it in plain language, by typing or by voice**, get a one-click summary, and **test yourself with an AI-generated quiz**. It is built on **Retrieval-Augmented Generation (RAG)**: instead of letting the AI answer from its general knowledge, the app first finds the most relevant parts of your PDF and then asks Google Gemini to answer **using only those parts**. Every answer shows the **page numbers it came from**, so it can be checked.

---

## ✨ Features

- **Upload one or more PDFs** and process them in a few seconds
- **Ask questions in natural language** through a chat interface
- **🎤 Ask by voice:** record your question with the microphone; it is transcribed by Gemini and answered like a typed question
- **🔊 Listen to answers:** every answer and summary can be read aloud with the browser's built-in voice
- **Source-grounded answers:** each answer cites the PDF name and page number
- **Sources panel:** shows the exact text chunks used and their similarity scores
- **Automatic retry and backup models** if Gemini's servers are busy
- **No hallucination by design:** if the answer is not in the PDF, the app says *"This information was not found in the PDF."*
- **One-click summary:** generates an Overview, Key Points and Conclusion for the whole document
- **Chat history** with a Clear Chat option
- **🧠 Quiz Generator:** creates 5, 10 or 15 multiple-choice questions (Easy / Medium / Hard) only from your PDF
  - Instant marking with ✅ / ❌, the correct answer, a short explanation and the page number
  - Score, percentage and grade, plus **topics to revise** based on the questions you got wrong
  - A chart of your quiz scores across attempts in the same session

---

## 🧠 How It Works (RAG Pipeline)

```
PDF ──► Text extraction ──► Chunking ──► Embeddings ──► Vector index
                                                             │
User question ──► Question embedding ──► Cosine similarity ──┘
                                              │
                                   Top 4 most relevant chunks
                                              │
                                  Gemini LLM (answer from context only)
                                              │
                                 Answer + page-number sources
```

| Step | What happens | Tool |
|---|---|---|
| 1. Load | Extract text from every page, keeping page numbers | `pypdf` |
| 2. Chunk | Split text into 1,000-character chunks with 200-character overlap | Python |
| 3. Embed | Convert each chunk into a vector | `gemini-embedding-001` |
| 4. Retrieve | Embed the question and find the 4 most similar chunks (cosine similarity) | NumPy |
| 5. Generate | Ask the LLM to answer using only the retrieved chunks | `gemini-3.5-flash-lite` |
| 6. Interface | Web app with chat, sources and summary | Streamlit |

**Voice:** microphone recording (`st.audio_input`) → Gemini transcribes the audio → the text goes through the same RAG pipeline. Answers are read aloud with the browser's Web Speech API (`speechSynthesis`).

**Quiz:** the full text of the PDF (with page markers) is sent to Gemini, which returns the questions as **JSON** (question, 4 options, correct index, explanation, page, topic). The app validates every question before showing it and marks the answers itself.

---

## 🛠️ Tech Stack

- **Language:** Python 3.10+
- **Web framework:** Streamlit
- **LLM & embeddings:** Google Gemini API (`google-genai`)
- **PDF parsing:** pypdf
- **Vector search:** NumPy (cosine similarity)

---

## 🚀 Setup Instructions

### 1. Prerequisites
- Python **3.10 or newer** ([download](https://www.python.org/downloads/)); on Windows, tick **"Add Python to PATH"** during installation
- A free **Gemini API key** from [Google AI Studio](https://aistudio.google.com/apikey)

### 2. Clone the repository
```bash
git clone https://github.com/<your-username>/chat-with-pdf.git
cd chat-with-pdf
```
(Or click **Code → Download ZIP** on GitHub and extract it.)

### 3. Install dependencies
```bash
python -m pip install -r requirements.txt
```

### 4. Run the app
```bash
python -m streamlit run app.py
```
The app opens in your browser at **http://localhost:8501**.

### 5. Use it
1. Paste your **Gemini API key** in the sidebar
2. **Upload a PDF** (text-based; scanned image PDFs are not supported)
3. Click **Process PDFs**
4. Ask questions in the chat box, **or click the 🎤 microphone and speak**, or click **Summarize PDF**
5. Click **🔊 Listen** under an answer to hear it
6. Switch **Mode** to **🧠 Quiz**, choose the number of questions and difficulty, click **Generate Quiz**, answer and **Submit**
7. Open **📚 Sources** under any answer to see the pages used

> **Optional:** set the key as an environment variable so you don't need to paste it each time:
> - Windows: `set GEMINI_API_KEY=your_key_here`
> - macOS/Linux: `export GEMINI_API_KEY=your_key_here`

---

## ⚙️ Configuration

The main settings are at the top of `app.py`:

| Setting | Default | Meaning |
|---|---|---|
| `EMBED_MODEL` | `gemini-embedding-001` | Model used to create embeddings |
| `CHAT_MODEL` | `gemini-3.5-flash-lite` | Model used to write answers and summaries |
| `FALLBACK_MODELS` | `gemini-4-hydrogen`, `gemini-3.5-flash` | Backup models used automatically if the main model is busy |
| `MAX_RETRIES` | `3` | Retries per model when the server is busy (503/429) |
| `CHUNK_SIZE` | `1000` | Characters per chunk |
| `CHUNK_OVERLAP` | `200` | Overlap between chunks |
| `TOP_K` | `4` | Chunks sent to the LLM per question |
| `MAX_DOC_CHARS` | `300000` | Maximum text sent for a summary or quiz |

---

## 📁 Project Structure

```
chat-with-pdf/
├── app.py             # Complete application (RAG, voice, quiz + Streamlit UI)
├── requirements.txt   # Python dependencies
├── .gitignore
└── README.md
```

---

## 🩹 Troubleshooting

| Problem | Solution |
|---|---|
| `No text found in the PDF` | The PDF is scanned (images). Use a text-based PDF. |
| `404 NOT_FOUND ... model is no longer available` | Update `CHAT_MODEL` in `app.py` to a current model listed in Google AI Studio. |
| `429` / quota error | The free-tier limit was reached. Wait a minute and try again. |
| `Gemini servers are very busy` (503) | Google's servers are overloaded. The app already retries and switches to backup models automatically; if it still fails, wait a minute and try again. |
| `python is not recognized` | Reinstall Python with "Add Python to PATH" ticked. |
| Microphone does not record | Allow microphone access in the browser (click the 🔒 icon next to the address bar). |
| 🔊 Listen is silent | Use Chrome or Edge and check the computer's volume; the voice comes from the browser. |
| `The quiz could not be created` | Click Generate Quiz again; very short PDFs may not have enough content for many questions. |

---

## 🔒 Note on API Keys

Never commit your API key to GitHub. The app reads it from the sidebar or from the `GEMINI_API_KEY` environment variable; it is not stored anywhere.
