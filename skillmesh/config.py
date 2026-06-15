"""
config.py -- Central configuration for the local SkillMesh pipeline.

Everything is plain Python. Edit the CONFIG dict below (or set the
environment variables it reads) to change paths or which local LLM
endpoint is used. No YAML / JSON config files required.
"""

import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")

CONFIG = {
    "paths": {
        "data_dir": DATA_DIR,
        "skills_dir": os.path.join(DATA_DIR, "skills"),
        "graphs_dir": os.path.join(DATA_DIR, "graphs"),
        "vector_dir": os.path.join(DATA_DIR, "vector_db"),
        "master_graph": os.path.join(DATA_DIR, "graphs", "master_graph.json"),
        "vector_index": os.path.join(DATA_DIR, "vector_db", "index.faiss"),
        "vector_meta": os.path.join(DATA_DIR, "vector_db", "meta.json"),
    },

    # ------------------------------------------------------------------
    # LLM endpoint. This must be an OpenAI-compatible /v1/chat/completions
    # server running on YOUR machine. Out of the box this works with:
    #
    #   - Ollama:        http://localhost:11434/v1   (fully local + offline)
    #   - LM Studio:      http://localhost:1234/v1
    #   - llama.cpp server / vLLM / etc.
    #
    # vscode.lm (GitHub Copilot's models inside VS Code) is a JS/TS-only
    # extension API and cannot be called directly from plain Python. If you
    # build a small local bridge that re-exposes it as an OpenAI-compatible
    # endpoint, just point base_url at that bridge instead -- nothing else
    # in this project needs to change.
    # ------------------------------------------------------------------
    "llm": {
        "base_url": os.environ.get("SKILLMESH_LLM_URL", "http://localhost:11434/v1"),
        "api_key": os.environ.get("SKILLMESH_LLM_API_KEY", "not-needed"),
        # Text reasoning model (used for "ask" queries)
        "chat_model": os.environ.get("SKILLMESH_CHAT_MODEL", "llama3.1"),
        # Multimodal model (used for image -> skill.md/graph.json)
        "vision_model": os.environ.get("SKILLMESH_VISION_MODEL", "llava"),
        "timeout": 300,
    },

    "vector_store": {
        "embedding_dim": 512,
        "chunk_words": 220,
        "overlap_words": 40,
        "top_k": 5,
        # Set True to use sentence-transformers (better quality, downloads
        # a small model the first time it runs, then fully offline).
        "use_sentence_transformers": False,
        "st_model": "all-MiniLM-L6-v2",
    },
}


def ensure_dirs() -> None:
    for key in ("skills_dir", "graphs_dir", "vector_dir"):
        os.makedirs(CONFIG["paths"][key], exist_ok=True)
