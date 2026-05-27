# 🧠 Agentic RAG System

An **Agentic Retrieval‑Augmented Generation** system with query rewriting, relevance grading, adaptive re‑retrieval, and built‑in citation tracking.

---

## 📁 Project Structure

```
agentic_rag/
├── app.py                    # Streamlit frontend
├── agent.py                  # Core agent loop
├── ingestion.py              # Document loading, chunking, embedding
├── requirements.txt
├── .env.example
├── data/
│   └── sample_knowledge_base.txt   # Demo document
├── vectorstore/               # Persisted Chroma vector store (auto‑created)
└── tests/                    # Test suite
    └── test_agentic_rag.py
```

---

## 🚀 Setup

1. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure environment**
   ```bash
   cp .env.example .env
   # Edit .env and set your GEMINI_API_KEY
   ```

---

## ▶️ Run the Application

```bash
streamlit run app.py
```


---

## 🏗️ Architecture Overview

The system follows a five‑step **agentic loop**:
1. **Query rewriting** – LLM transforms the user query into keyword‑rich terms.
2. **Retrieval** – ChromaDB returns top‑K chunks.
3. **Relevance grading** – LLM validates each chunk’s relevance.
4. **Answer generation** – Grounded only on verified chunks.
5. **Citation building** – Sources are linked back to the answer.

---

## 📖 Additional Resources

- [Source Code](https://github.com/XinYu27/AgenticRAGDemo)

---
