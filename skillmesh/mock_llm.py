"""
mock_llm.py -- offline mock LLM for testing the SkillMesh pipeline without
any real model server running.

Use it with the `--mock` flag on the CLI:

    python cli.py ingest --dir ./test_images --mock
    python cli.py ask "What breaks if Falcon fails?" --mock

`vision()` fabricates a plausible skill.md + graph.json block for whatever
the image filename suggests (e.g. "falcon_service.png" -> node id "Falcon").
`chat()` just summarizes the context it was given, so you can verify the
retrieval + graph-impact plumbing end to end before wiring up a real model.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import List, Optional

from extractor import GRAPH_END, GRAPH_START, SKILL_END, SKILL_START


def _titleize(stem: str) -> str:
    words = re.split(r"[\s_\-]+", stem)
    return " ".join(w.capitalize() for w in words if w)


def _node_id(stem: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", stem).strip("_")
    parts = [p for p in cleaned.split("_") if p]
    return "".join(p.capitalize() for p in parts) or "Component"


class MockLLMClient:
    """Implements the same .vision() / .chat() interface as LocalLLMClient."""

    def vision(
        self,
        image_path: str,
        prompt: str,
        system: Optional[str] = None,
        temperature: float = 0.1,
        model: Optional[str] = None,
    ) -> str:
        stem = Path(image_path).stem
        node_id = _node_id(stem)
        label = _titleize(stem)

        skill_md = (
            f"# {label}\n\n"
            f"This is a mock extraction for `{image_path}`.\n\n"
            f"## Responsibility\n"
            f"`{label}` is a component identified in this diagram. "
            f"(Mock mode: replace with a real vision model to get an actual "
            f"description of what's in the image.)\n\n"
            f"## Notes\n"
            f"- Component id: `{node_id}`\n"
            f"- Source image: `{image_path}`\n"
        )

        graph_json = (
            "{\n"
            '  "nodes": [\n'
            "    {\n"
            f'      "id": "{node_id}",\n'
            f'      "label": "{label}",\n'
            '      "type": "service",\n'
            f'      "description": "Mock component extracted from {Path(image_path).name}."\n'
            "    },\n"
            "    {\n"
            '      "id": "Database",\n'
            '      "label": "Database",\n'
            '      "type": "database",\n'
            '      "description": "Generic mock datastore used by extracted services."\n'
            "    }\n"
            "  ],\n"
            '  "edges": [\n'
            "    {\n"
            f'      "source": "{node_id}",\n'
            '      "target": "Database",\n'
            '      "relation": "depends_on",\n'
            '      "description": "Mock dependency edge."\n'
            "    }\n"
            "  ]\n"
            "}"
        )

        return (
            f"{SKILL_START}\n{skill_md}\n{SKILL_END}\n\n"
            f"{GRAPH_START}\n{graph_json}\n{GRAPH_END}\n"
        )

    def chat(
        self,
        messages: List[dict],
        system: Optional[str] = None,
        temperature: float = 0.2,
        model: Optional[str] = None,
    ) -> str:
        user_content = messages[-1]["content"] if messages else ""
        return (
            "[MOCK ANSWER -- no real LLM was called]\n\n"
            "Here is the context SkillMesh assembled for your question. "
            "Plug in a real model (Ollama/LM Studio/etc.) via config.py to "
            "get an actual reasoned answer.\n\n"
            "----------------------------------------\n"
            f"{user_content}\n"
            "----------------------------------------"
        )
