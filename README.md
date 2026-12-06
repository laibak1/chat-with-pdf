# 📄 Chat with PDF – AI Assistant

An AI-powered tool that lets you **upload any PDF and ask questions about it in plain language**. It is built on **Retrieval-Augmented Generation (RAG)**: instead of letting the AI answer from its general knowledge, the app first finds the most relevant parts of your PDF and then asks Google Gemini to answer **using only those parts**. Every answer shows the **page numbers it came from**, so it can be checked.

---

## ✨ Features

- **Upload one or more PDFs** and process them in a few seconds
- **Ask questions in natural language** through a chat interface
- **Source-grounded answers:** each answer cites the PDF name and page number
- **Sources panel:** shows the exact text chunks used and their similarity scores
- **Automatic retry and backup models** if Gemini's servers are busy
- **No hallucination by design:** if the answer is not in the PDF, the app says *"This information was not found in the PDF."*
- **One-click summary:** generates an Overview, Key Points and Conclusion for the whole document
- **Chat history** with a Clear Chat option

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
4. Ask questions in the chat box, or click **Summarize PDF**
5. Open **📚 Sources** under any answer to see the pages used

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

---

## 📁 Project Structure

```
chat-with-pdf/
├── app.py             # Complete application (RAG pipeline + Streamlit UI)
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

---

## 🔒 Note on API Keys

Never commit your API key to GitHub. The app reads it from the sidebar or from the `GEMINI_API_KEY` environment variable; it is not stored anywhere.
