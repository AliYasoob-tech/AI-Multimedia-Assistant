# 🎙️ AI Multimedia Assistant

![Python](https://img.shields.io/badge/python-3.12+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat&logo=Streamlit&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?style=flat)

An end-to-end AI multimedia assistant for transcribing, summarizing, and conversing with video and audio content.

This project combines local speech-to-text, language-aware transcription, retrieval-augmented generation, and a Streamlit dashboard to turn long videos, lectures, podcasts, and meetings into searchable insights.

---

## ✨ Key Features

- **Multi-engine transcription** using local `Whisper` for English audio and `Sarvam AI` for Hinglish audio.
- **Context-aware extraction** of key decisions, action items, quotes, and core concepts.
- **Retrieval-Augmented Generation (RAG)** with ChromaDB and HuggingFace embeddings for reliable context-aware answers.
- **Interactive Streamlit dashboard** for playback, summaries, and conversational search.
- **Session-isolated vector stores** to prevent context bleed between different media files.

---

## 🧩 Prerequisites

- Python **3.12+**
- `ffmpeg` installed and available on your system `PATH` (required by `pydub`)
- Git (optional, for cloning the repo)

---

## 🚀 Install & Run

1. Clone the repository

```bash
git clone https://github.com/AliYasoob-tech/AI-Multimedia-Assistant.git
cd VideoAssistant
```

2. Create and activate a virtual environment

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
```

3. Install Python dependencies

```bash
pip install -r requirements.txt
```

4. Create your environment file

```bash
copy .env.example .env
```

5. Update `.env` with your API keys

```env
MISTRAL_API_KEY="your_mistral_api_key_here"
WHISPER_MODEL="small"
SARVAM_API_KEY="your_sarvam_api_key_here"
SARVAM_STT_MODEL="saaras:v3"
```

6. Start the app

```bash
streamlit run app.py
```

---

## 📌 Notes

- The repository includes both `requirements.txt` and `pyproject.toml`.
- `openai-whisper`, `torch`, and `torchaudio` are used for local transcription.
- `chromadb`, `sentence-transformers`, and `langchain` power the RAG pipeline.

---

## 📁 Project Structure

- `app.py` — Streamlit application entry point
- `main.py` — core orchestration logic
- `core/` — transcription, summarization, RAG, and vector store modules
- `utils/` — supporting utilities
- `vector_db/` — local Chroma database storage

---

## 💡 Recommended Workflow

1. Upload or provide a video/audio source.
2. Generate transcription and embeddings.
3. Review extracted summaries and action items.
4. Ask questions in the chat interface for context-aware answers.

---

## ❤️ Acknowledgements

Built with Streamlit, LangChain, ChromaDB, Whisper, and HuggingFace embeddings.
