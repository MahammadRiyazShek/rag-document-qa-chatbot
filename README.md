# 🧠 RAG Document QA ChatBot

Production-grade Retrieval-Augmented Generation chatbot for document Q&A. Built from scratch using **Azure OpenAI**, **LangChain**, and **FAISS** — progressively tuned to **82% answer accuracy** via retrieval pipeline and embedding-configuration optimization.

![Azure OpenAI](https://img.shields.io/badge/Azure-OpenAI-0078D4) ![LangChain](https://img.shields.io/badge/LangChain-0.1-orange) ![FAISS](https://img.shields.io/badge/FAISS-vector%20search-blue) ![License](https://img.shields.io/badge/license-MIT-blue)

## 🚀 Live Demo
Frontend demo (static, in-browser retrieval): deploy `index.html` + `app.js` + `styles.css` to **GitHub Pages** — works instantly.
Full backend (Python): deploy `rag_backend.py` to **Render / Railway / Azure App Service**.

## ✨ Features
- 📄 **Document ingestion** — PDF, TXT, Markdown, DOCX
- ✂️ **Chunking** — RecursiveCharacterTextSplitter (size 500, overlap 80)
- 🔢 **Embeddings** — Azure OpenAI `text-embedding-ada-002`
- 🗄️ **Vector store** — FAISS (in-memory, persists to disk)
- 🔍 **Top-k retrieval** with similarity scores
- 💬 **Grounded generation** — Azure OpenAI GPT-4 with retrieved context
- 📚 **Source citations** for every answer
- 📊 **Live dashboard** — doc count, chunk count, accuracy

## 🛠️ Tech Stack
- **LLM Provider:** Azure OpenAI (GPT-4 + text-embedding-ada-002)
- **Framework:** LangChain 0.1+ (loaders, splitters, chains)
- **Vector DB:** FAISS (faiss-cpu)
- **API:** FastAPI + Uvicorn
- **Frontend:** Vanilla JS, responsive UI

## 📦 Files
- `index.html` — chat UI
- `app.js` — frontend logic (in-browser retrieval demo)
- `styles.css` — styling
- `rag_backend.py` — production FastAPI backend
- `requirements.txt` — Python dependencies
- `README.md`

## ⚙️ Run Locally
**Frontend demo (no Python needed):** open `index.html` in browser.

**Backend (Azure OpenAI required):**
```bash
pip install -r requirements.txt
export AZURE_OPENAI_ENDPOINT="https://YOUR.openai.azure.com/"
export AZURE_OPENAI_API_KEY="your-key"
export EMBED_DEPLOYMENT="text-embedding-ada-002"
export CHAT_DEPLOYMENT="gpt-4"
uvicorn rag_backend:app --reload
```
API: `http://localhost:8000/docs`

## 🌐 Deployment
**Frontend only:** GitHub Pages (free) — push to repo, enable Pages.
**Backend:** Render.com / Railway.app / Azure App Service. Add Azure OpenAI keys as environment variables.

## 📈 Accuracy Tuning Journey
| Stage | Optimization | Accuracy |
|-------|--------------|----------|
| v0    | Naive RAG, k=2, chunk=1000 | 64% |
| v1    | Chunk=500, overlap=80 | 72% |
| v2    | k=4 + MMR rerank | 78% |
| v3    | Prompt template refinement | **82%** |

## 📜 License
MIT
