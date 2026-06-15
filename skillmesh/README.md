# SkillMesh (local, pure Python)

A fully local pipeline that turns a sequence of **architecture diagram
images** into queryable knowledge:

```
image(s) --extractor--> skill.md  (knowledge, for LLM reasoning)
                    \--> graph.json (dependency structure, for impact analysis)

skill.md   -> chunk + embed -> FAISS index        ("memory")
graph.json -> merge          -> NetworkX DiGraph  ("topology")

question -> RAG engine -> [FAISS search + graph impact analysis] -> local LLM -> answer
```

This maps directly onto the SkillMesh design:

| Design component | File                  | Purpose                              |
|-------------------|-----------------------|---------------------------------------|
| extractor          | `extractor.py`         | image -> knowledge (skill.md + graph.json) |
| vector DB          | `vector_store.py`       | memory (FAISS, local, on disk)        |
| graph DB           | `graph_engine.py`        | topology (NetworkX DiGraph, on disk)  |
| RAG engine         | `rag_engine.py`           | thinking (combines FAISS + graph)     |
| ingestion pipeline | `ingest.py`                | upload -> extract -> save -> index -> merge |
| API / interface    | `cli.py`                    | command line entry point              |

Everything is plain Python. No databases to install, no cloud services, no
VS Code extension required. State lives under `data/`.

---

## 1. Install

```bash
pip install -r requirements.txt --break-system-packages   # or use a venv
```

## 2. Provide a local multimodal LLM

`extractor.py` needs a **vision** model (image -> text) and `rag_engine.py`
needs a **chat** model (text -> text). Both are accessed through a single
OpenAI-compatible endpoint configured in `config.py`.

The easiest fully-local option is **[Ollama](https://ollama.com)**:

```bash
ollama serve
ollama pull llava        # or llama3.2-vision, bakllava, ... (vision)
ollama pull llama3.1      # or any text model (reasoning)
```

By default `config.py` points at `http://localhost:11434/v1` with models
`llava` (vision) and `llama3.1` (chat). Override with env vars if you use
different models or LM Studio / llama.cpp / vLLM instead:

```bash
export SKILLMESH_LLM_URL="http://localhost:11434/v1"
export SKILLMESH_VISION_MODEL="llava"
export SKILLMESH_CHAT_MODEL="llama3.1"
```

> **About "vscode.lm / GitHub Copilot" as the LLM:** `vscode.lm` is a JS/TS
> API that only exists inside a running VS Code extension process -- it
> cannot be imported or called from a plain Python script. If you (or a VS
> Code extension) expose it as an OpenAI-compatible HTTP endpoint, just set
> `SKILLMESH_LLM_URL` to that endpoint's address -- nothing else in this
> project changes. Otherwise, Ollama above gives you a genuinely
> local + offline multimodal model with zero extra plumbing.

### Try it without any LLM at all

Every command supports `--mock`, which uses `mock_llm.py` instead of a real
model. This lets you verify the whole pipeline (chunking, FAISS indexing,
graph merging, impact analysis, RAG context assembly) end to end before
setting up a real model:

```bash
python cli.py ingest --dir ./diagrams --mock
python cli.py ask "What breaks if Falcon fails?" --mock
```

---

## 3. Ingest a sequence of diagrams

```bash
python cli.py ingest diagram1.png diagram2.png diagram3.png
# or
python cli.py ingest --dir ./diagrams
```

For each image this:

1. Sends the image to the vision model with a structured extraction prompt
   (`extractor.EXTRACTION_PROMPT`).
2. Parses the response into a markdown knowledge doc and a
   `{"nodes": [...], "edges": [...]}` dependency graph.
3. Saves `data/skills/<image>.skill.md` and `data/graphs/<image>.graph.json`.
4. Chunks the skill.md and adds it to the FAISS index
   (`data/vector_db/index.faiss` + `meta.json`).
5. Merges the per-image graph into `data/graphs/master_graph.json`
   (a single NetworkX `DiGraph` covering everything ingested so far).

Re-running `ingest` on the same image replaces its old chunks/nodes/edges,
so it's safe to re-ingest after fixing a diagram.

---

## 4. Ask questions

```bash
python cli.py ask "What breaks if Falcon fails?"
python cli.py ask "Where is risk scoring happening?"
python cli.py ask "How does the ingestion pipeline work?"
```

`rag_engine.RagEngine.ask()`:

- Detects **impact questions** ("what breaks/fails if X fails") and
  **location questions** ("where is X happening/implemented") with regexes,
  and runs `graph_engine.impact_analysis()` / `search_nodes()` for those.
  - Edge convention: `A -> B` means "A depends on B". So "what breaks if B
    fails" = all ancestors of B (`nx.ancestors`), and "what does B depend
    on" = all descendants of B (`nx.descendants`).
- Always runs a FAISS semantic search over skill.md chunks for the question.
- Sends both as context to the chat model with a system prompt that tells it
  to answer only from that context.

---

## 5. Inspect the graph directly (no LLM needed)

```bash
python cli.py graph summary           # list all nodes + their edges
python cli.py graph impact Falcon     # ancestors / descendants of "Falcon"
python cli.py graph search risk       # keyword search over id/label/description
```

`graph impact` does fuzzy matching: "Falcon" will match a node id like
`FalconService` or a label like "Falcon Payment Service".

---

## Files

```
config.py        - paths + LLM endpoint configuration (plain dict)
embeddings.py     - local text embedders for FAISS (hashing by default,
                     optional sentence-transformers)
llm_client.py      - OpenAI-compatible chat/vision client (Ollama, LM Studio, ...)
mock_llm.py         - offline mock LLM for testing (--mock flag)
extractor.py         - image -> skill.md + graph.json (the "Ingestion Layer")
vector_store.py       - FAISS-backed local vector store (the "memory")
graph_engine.py        - NetworkX DiGraph store + impact analysis (the "topology")
ingest.py                - orchestrates extractor -> vector_store + graph_engine
rag_engine.py             - combines FAISS + graph for question answering
cli.py                     - command line entry point
requirements.txt
data/                       - all generated state (skills/, graphs/, vector_db/)
```

## graph.json schema

```json
{
  "nodes": [
    {
      "id": "FalconService",
      "label": "Falcon Payment Service",
      "type": "service",
      "description": "...",
      "source_images": ["diagram2"]
    }
  ],
  "edges": [
    {
      "source": "FalconService",
      "target": "PaymentsDB",
      "relation": "depends_on",
      "description": "...",
      "source_images": ["diagram2"]
    }
  ]
}
```

## Notes on "fully local"

- **FAISS** (`IndexFlatIP`) and **NetworkX** (`DiGraph`) run entirely
  in-process and persist to plain files under `data/`.
- The **default embedder** (`HashingEmbedder`, scikit-learn's
  `HashingVectorizer`) needs no model download and works completely offline
  from the first run. Set `CONFIG["vector_store"]["use_sentence_transformers"]
  = True` in `config.py` for better semantic search quality (downloads a
  small model once via `sentence-transformers`, then offline).
- The only network call in normal operation is to your **local** LLM
  endpoint (e.g. `http://localhost:11434`) -- nothing leaves your machine.
