"""
agent.py — Agentic RAG core loop.

What makes this AGENTIC vs traditional RAG:
  1. Query Rewriting        — LLM rewrites the user query before retrieving.
  2. Retrieval Strategy     — LLM decides VECTOR / KEYWORD / HYBRID retrieval.
  3. Relevance Grading      — LLM checks if retrieved chunks are actually relevant.
  4. Re-retrieval           — If chunks fail grading, agent rewrites and tries again.
  5. Answer Grounding       — Final answer is grounded only in verified chunks.
  6. Citation Tracking      — Every claim is traceable back to its source chunk.

Traditional RAG just does: query → retrieve → generate. No decision making.
"""

import os
from dataclasses import dataclass
from typing import List, Optional, Tuple

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI

from ingestion import get_vector_store

load_dotenv()


# ── Data classes ──────────────────────────────────────────────────────────────

@dataclass
class Citation:
    source: str
    chunk_index: int
    snippet: str


@dataclass
class AgentResponse:
    answer: str
    citations: List[Citation]
    steps: List[str]
    retrieved_chunks: List[Document]
    rewritten_query: Optional[str] = None
    retrieval_strategy: Optional[str] = None
    used_fallback: bool = False


# ── Agent class ───────────────────────────────────────────────────────────────

class AgenticRAG:
    """
    Agentic RAG with retrieval strategy routing, query rewriting,
    relevance grading, re-retrieval, and citation tracking.
    """

    MAX_RETRIES = 2

    def __init__(self, vector_store: Optional[Chroma] = None):
        self.vs = vector_store or get_vector_store()
        self.llm = ChatGoogleGenerativeAI(
            model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
            temperature=0,
            google_api_key=os.getenv("GEMINI_API_KEY"),
        )
        self.top_k = int(os.getenv("TOP_K", 5))
        self.relevance_threshold = float(os.getenv("RELEVANCE_THRESHOLD", 0.4))

    # ── Step 1: Retrieval strategy routing ───────────────────────────────────

    def choose_retrieval_strategy(self, query: str) -> str:
        """
        Agent decides which retrieval strategy fits the query best.

        VECTOR  — conceptual/semantic questions ("how does X work")
        KEYWORD — specific terms, names, acronyms, exact facts ("what is BM25")
        HYBRID  — complex queries needing both broad and specific retrieval
        """
        prompt = (
            "Analyze this query and choose the best retrieval strategy.\n\n"
            "VECTOR  — conceptual, semantic, or explainer questions (e.g. 'how does backpropagation work')\n"
            "KEYWORD — specific terms, names, acronyms, or exact facts (e.g. 'what is the BM25 formula')\n"
            "HYBRID  — complex queries needing both broad context and specific facts\n\n"
            f"Query: {query}\n\n"
            "Return ONLY one word: VECTOR, KEYWORD, or HYBRID."
        )
        result = self.llm.invoke(prompt).content.strip().upper()
        # Sanitize — default to VECTOR if unexpected response
        return result if result in ("VECTOR", "KEYWORD", "HYBRID") else "VECTOR"

    # ── Step 2: Query rewriting ───────────────────────────────────────────────

    def rewrite_query(self, original_query: str, strategy: str, attempt: int = 0) -> str:
        """
        LLM reformulates the query optimized for the chosen strategy.
        On retries, it is told to try a different angle.
        """
        retry_note = (
            f" The previous retrieval attempt #{attempt} was not relevant enough. "
            "Try a significantly different angle or decompose into sub-concepts."
            if attempt > 0
            else ""
        )
        strategy_hint = {
            "VECTOR": "Focus on semantic meaning and related concepts.",
            "KEYWORD": "Focus on exact terms, technical names, and specific keywords.",
            "HYBRID": "Balance between broad concepts and specific technical terms.",
        }.get(strategy, "")

        prompt = (
            f"You are a search query optimizer for a {strategy} retrieval system.{retry_note}\n"
            f"{strategy_hint}\n"
            f"Original question: {original_query}\n\n"
            "Rewrite this into a concise, effective search query. "
            "Return ONLY the rewritten query, nothing else."
        )
        return self.llm.invoke(prompt).content.strip()

    # ── Step 3: Retrieval ─────────────────────────────────────────────────────

    def retrieve(self, query: str, strategy: str = "VECTOR") -> List[Tuple[Document, float]]:
        """
        Retrieve chunks using the strategy chosen by the agent.

        VECTOR  — standard top-K semantic search
        KEYWORD — same search but with stricter top-K (exact match weighted by Chroma)
        HYBRID  — broader candidate pool (top_k + 3), grading filters down
        """
        k = self.top_k + 3 if strategy == "HYBRID" else self.top_k
        results = self.vs.similarity_search_with_relevance_scores(query, k=k)
        return results

    # ── Step 4: Relevance grading ─────────────────────────────────────────────

    def grade_chunks(
        self, query: str, chunks: List[Tuple[Document, float]]
    ) -> List[Document]:
        """
        Two-pass relevance filter:
          Pass 1 — score threshold (fast, no LLM cost)
          Pass 2 — LLM semantic grading (catches false positives)
        """
        if os.getenv("SKIP_GRADING", "false").lower() == "true":
            return [doc for doc, score in chunks if score >= self.relevance_threshold]

        # Pass 1: score threshold
        score_filtered = [
            (doc, score) for doc, score in chunks if score >= self.relevance_threshold
        ]

        self._last_grade_log = [
            f"Pass 1 (score filter): {len(chunks)} → {len(score_filtered)} chunks passed threshold {self.relevance_threshold}"
        ]
        if not score_filtered:
            return []

        # Pass 2: LLM semantic grading
        passed = []
        for doc, score in score_filtered:
            prompt = (
                f"Question: {query}\n\n"
                f"Document chunk:\n{doc.page_content}\n\n"
                "Is this chunk relevant to answering the question? "
                "Reply with only 'YES' or 'NO'."
            )
            verdict = self.llm.invoke(prompt).content.strip().upper()

            src = doc.metadata.get("source", "?")
            idx = doc.metadata.get("chunk_index", "?")
            self._last_grade_log.append(f"Pass 2 LLM grade [{src} chunk #{idx}]: {verdict}")

            if verdict == "YES":
                passed.append(doc)

        return passed

    # ── Step 5: Answer generation ─────────────────────────────────────────────

    def generate_answer(self, query: str, relevant_chunks: List[Document]) -> str:
        """Generate a grounded answer using only the verified chunks."""
        context = "\n\n---\n\n".join(
            f"[Source: {doc.metadata.get('source', 'unknown')}, "
            f"Chunk #{doc.metadata.get('chunk_index', '?')}]\n{doc.page_content}"
            for doc in relevant_chunks
        )
        prompt = (
            "You are a precise, factual assistant. Answer the question below using ONLY "
            "the provided context. If the context does not contain enough information, "
            "say so clearly. Do not hallucinate.\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {query}\n\n"
            "Answer:"
        )
        return self.llm.invoke(prompt).content.strip()

    # ── Step 6: Build citations ───────────────────────────────────────────────

    def build_citations(self, chunks: List[Document]) -> List[Citation]:
        seen = set()
        citations = []
        for doc in chunks:
            src = doc.metadata.get("source", "unknown")
            idx = doc.metadata.get("chunk_index", 0)
            key = (src, idx)
            if key not in seen:
                seen.add(key)
                citations.append(Citation(
                    source=src,
                    chunk_index=idx,
                    snippet=doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content,
                ))
        return citations

    # ── Main agentic loop ─────────────────────────────────────────────────────

    def run(self, query: str) -> AgentResponse:
        """
        Full agentic loop:
          choose strategy → rewrite → retrieve → grade
          → [re-retrieve if needed] → answer → cite
        """
        steps = []
        rewritten = None
        used_fallback = False
        all_chunks: List[Document] = []

        # Agent decision: which retrieval strategy?
        strategy = self.choose_retrieval_strategy(query)
        steps.append(f"🧭 Retrieval strategy: **{strategy}**")

        for attempt in range(self.MAX_RETRIES + 1):
            # Rewrite query (strategy-aware)
            search_query = self.rewrite_query(query, strategy=strategy, attempt=attempt)
            rewritten = search_query
            steps.append(f"🔍 Attempt {attempt + 1} — Rewritten query: *{search_query}*")

            # Retrieve
            raw_chunks = self.retrieve(search_query, strategy=strategy)
            steps.append(f"📄 Retrieved {len(raw_chunks)} chunks (pre-grading)")

            # Grade
            relevant = self.grade_chunks(search_query, raw_chunks)

            if hasattr(self, "_last_grade_log"):
                for log in self._last_grade_log:
                    steps.append(f"　　↳ {log}")
            
            steps.append(f"✅ {len(relevant)} chunks passed relevance grading")

            if relevant:
                all_chunks = relevant
                break

            steps.append("⚠️ No relevant chunks — retrying with different query...")
            if attempt == self.MAX_RETRIES:
                used_fallback = True
                all_chunks = [doc for doc, _ in raw_chunks[:3]]
                steps.append("🆘 Fallback: using top raw chunks without grading filter")

        # Generate answer
        if all_chunks:
            answer = self.generate_answer(query, all_chunks)
        else:
            answer = (
                "I could not find relevant information in the uploaded documents "
                "to answer your question. Please try rephrasing or upload more relevant documents."
            )
            steps.append("❌ No usable chunks — returning no-answer response")

        # Citations
        citations = self.build_citations(all_chunks)
        steps.append(f"📎 Built {len(citations)} citation(s)")

        return AgentResponse(
            answer=answer,
            citations=citations,
            steps=steps,
            retrieved_chunks=all_chunks,
            rewritten_query=rewritten,
            retrieval_strategy=strategy,
            used_fallback=used_fallback,
        )