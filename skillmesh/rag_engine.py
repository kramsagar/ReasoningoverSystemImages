"""
rag_engine.py -- Reasoning Layer.

Combines:
  - FAISS semantic search over skill.md chunks ("thinking" memory)
  - NetworkX graph impact analysis ("topology" reasoning)

then asks the local LLM to answer using both as context. This is what lets
SkillMesh answer questions like:

    "What breaks if Falcon fails?"          -> graph impact analysis
    "Where is risk scoring happening?"       -> graph + vector search
    "How does the ingestion pipeline work?"  -> vector search only
"""

from __future__ import annotations

import re

IMPACT_RE = re.compile(
    r"what(?:'s| is| would| will)?\s+(?:break|fail|happen)s?\b.*?\bif\b\s+(.+?)\s+"
    r"(?:fails?|breaks?|goes? down|is down|crashes?|stops?)\b",
    re.IGNORECASE,
)

LOCATE_RE = re.compile(
    r"where\s+(?:is|are)\s+(.+?)\s+(?:happening|implemented|located|done|handled)\b",
    re.IGNORECASE,
)

SYSTEM_PROMPT = """You are SkillMesh, a reasoning assistant for a software \
system whose architecture was extracted from design diagrams into:

- skill.md documents: free-text descriptions of components (semantic search \
results, labeled "RELEVANT KNOWLEDGE" below)
- graph.json: a dependency graph between components (impact analysis \
results, labeled "GRAPH IMPACT ANALYSIS" below)

Answer the user's question using ONLY the context provided. Reference \
specific component ids/names from the context. If the context does not \
contain enough information to answer confidently, say so explicitly rather \
than guessing.
"""


class RagEngine:
    def __init__(self, llm_client, vector_store, graph_engine, top_k: int = 5):
        self.llm = llm_client
        self.vector_store = vector_store
        self.graph_engine = graph_engine
        self.top_k = top_k

    def ask(self, question: str) -> str:
        graph_context = self._graph_context(question)
        vector_context = self._vector_context(question)

        parts = [f"QUESTION:\n{question}"]
        if graph_context:
            parts.append(f"GRAPH IMPACT ANALYSIS:\n{graph_context}")
        if vector_context:
            parts.append(f"RELEVANT KNOWLEDGE (skill.md excerpts):\n{vector_context}")
        if not graph_context and not vector_context:
            parts.append("(No matching context found in the local knowledge base.)")

        prompt = "\n\n".join(parts)
        return self.llm.chat([{"role": "user", "content": prompt}], system=SYSTEM_PROMPT)

    # -- context builders ---------------------------------------------------------

    def _graph_context(self, question: str) -> str:
        target = None
        m = IMPACT_RE.search(question)
        if m:
            target = m.group(1)
        else:
            m = LOCATE_RE.search(question)
            if m:
                target = m.group(1)

        if not target:
            return ""

        analysis = self.graph_engine.impact_analysis(target)
        if not analysis.get("found"):
            matches = self.graph_engine.search_nodes(target)
            if not matches:
                return f"No component matching '{target}' found in the dependency graph."
            lines = [f"Components matching '{target}':"]
            for match in matches:
                lines.append(
                    f"- {match['id']} ({match.get('label', match['id'])}): "
                    f"{match.get('description', '')}"
                )
            return "\n".join(lines)

        lines = [
            f"Node: {analysis['node']} ({analysis['attrs'].get('label', analysis['node'])})",
            f"Description: {analysis['attrs'].get('description', '')}",
        ]
        if analysis["would_break"]:
            lines.append("Would break if this fails (depends on it, directly or transitively):")
            for n in analysis["would_break"]:
                lines.append(f"  - {n['id']} ({n['label']})")
        else:
            lines.append("Nothing else in the graph depends on this component.")

        if analysis["depends_on"]:
            lines.append("This component depends on:")
            for n in analysis["depends_on"]:
                lines.append(f"  - {n['id']} ({n['label']})")

        return "\n".join(lines)

    def _vector_context(self, question: str) -> str:
        results = self.vector_store.query(question, top_k=self.top_k)
        if not results:
            return ""
        lines = []
        for r in results:
            src = r.get("source_image", r.get("doc_id", "unknown"))
            lines.append(f"[source: {src} | score={r['score']:.3f}]\n{r['text']}")
        return "\n\n".join(lines)
