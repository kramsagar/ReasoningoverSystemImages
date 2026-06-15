"""
extractor.py -- Ingestion Layer (Image -> Knowledge).

Mirrors the design:

    Image -> Base64 encoding -> Multimodal LLM -> Outputs: skill.md, graph.json

DiagramExtractor sends one diagram image to the configured vision model with
a structured prompt, then parses the response into:

  - skill_md  : free-text markdown knowledge document (for semantic search /
                 LLM reasoning)
  - graph_json: {"nodes": [...], "edges": [...]} dependency graph (for
                 impact analysis)
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, Tuple

SKILL_START = "<<<SKILL_MD>>>"
SKILL_END = "<<<END_SKILL_MD>>>"
GRAPH_START = "<<<GRAPH_JSON>>>"
GRAPH_END = "<<<END_GRAPH_JSON>>>"


EXTRACTION_PROMPT = f"""You are a senior software architect. You are given an image of a \
system architecture / design diagram (a screenshot, whiteboard photo, or exported diagram).

Carefully read every component, label, arrow, and grouping in the image. Then produce \
TWO outputs.

1) A markdown knowledge document describing what this diagram shows: the components \
present, their responsibilities/purpose, important configuration or technology details \
visible in the image, and how they relate to each other. Write it so another engineer \
(or an LLM doing retrieval-augmented reasoning) can understand the system from this text \
alone. Use clear headings per component.

2) A dependency graph in JSON with this EXACT schema:
{{
  "nodes": [
    {{"id": "ShortStableId", "label": "Human readable name", "type": "service|database|queue|external|ui|component|other", "description": "1-2 sentence summary"}}
  ],
  "edges": [
    {{"source": "NodeId", "target": "NodeId", "relation": "depends_on|calls|writes_to|reads_from|publishes_to|subscribes_to|other", "description": "optional short note"}}
  ]
}}

Rules:
- An edge means "source" depends on / calls "target" -- i.e. if "target" fails, "source" \
is affected.
- Node ids must be short, stable, alphanumeric/underscore identifiers derived from the \
diagram's own labels (e.g. "TMS", "RiskScoring", "VectorDB"). Reuse the SAME id for the \
same component if it appears more than once.
- Every edge's source/target MUST reference a node id defined in "nodes".
- If the diagram does not show explicit dependencies, infer the most reasonable ones from \
arrows, grouping, and layout, and keep "description" honest about what is inferred vs. \
explicit.
- Output ONLY valid JSON inside the GRAPH_JSON block -- no comments, no trailing commas, \
no markdown code fences.

Respond using EXACTLY this structure and nothing else (no commentary before, between, or \
after the blocks):

{SKILL_START}
<markdown content here>
{SKILL_END}

{GRAPH_START}
<json content here>
{GRAPH_END}
"""


class ExtractionError(RuntimeError):
    pass


class DiagramExtractor:
    """Turns one diagram image into (skill_md_text, graph_json_dict)."""

    def __init__(self, vision_client, prompt: str = EXTRACTION_PROMPT):
        self.vision_client = vision_client
        self.prompt = prompt

    def extract(self, image_path: str, image_id: str | None = None) -> Tuple[str, Dict[str, Any]]:
        image_id = image_id or Path(image_path).stem
        raw = self.vision_client.vision(image_path, self.prompt)

        skill_md, graph = self._parse(raw)
        graph = self._normalize_graph(graph, source=image_id)
        skill_md = self._annotate_skill(skill_md, image_id, image_path)
        return skill_md, graph

    # -- parsing -----------------------------------------------------------

    def _parse(self, raw: str) -> Tuple[str, Dict[str, Any]]:
        skill_md = self._extract_block(raw, SKILL_START, SKILL_END)
        graph_raw = self._extract_block(raw, GRAPH_START, GRAPH_END)

        if skill_md is None or graph_raw is None:
            # Model didn't follow the format exactly -- try to salvage a JSON
            # object from the response and treat the rest as skill.md.
            graph_raw = graph_raw or self._find_json_object(raw)
            skill_md = skill_md or raw

        graph_raw = self._strip_code_fence(graph_raw or "")

        try:
            graph = json.loads(graph_raw)
        except (TypeError, json.JSONDecodeError) as e:
            raise ExtractionError(
                f"Could not parse graph.json from model output: {e}\n--- raw output ---\n{raw}"
            ) from e

        if not isinstance(graph, dict) or "nodes" not in graph or "edges" not in graph:
            raise ExtractionError(f"graph.json missing 'nodes'/'edges' keys: {graph}")

        return skill_md.strip(), graph

    @staticmethod
    def _extract_block(text: str, start: str, end: str) -> str | None:
        m = re.search(re.escape(start) + r"(.*?)" + re.escape(end), text, re.DOTALL)
        return m.group(1).strip() if m else None

    @staticmethod
    def _strip_code_fence(text: str) -> str:
        text = text.strip()
        if text.startswith("```"):
            text = re.sub(r"^```[a-zA-Z]*\n?", "", text)
            text = re.sub(r"\n?```$", "", text)
        return text.strip()

    @staticmethod
    def _find_json_object(text: str) -> str | None:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            return None
        return text[start : end + 1]

    # -- normalization -------------------------------------------------------

    def _normalize_graph(self, graph: Dict[str, Any], source: str) -> Dict[str, Any]:
        nodes = []
        seen_ids = set()
        for n in graph.get("nodes", []):
            node_id = str(n.get("id") or n.get("label") or "").strip()
            if not node_id:
                continue
            node_id = re.sub(r"\s+", "_", node_id)
            if node_id in seen_ids:
                continue
            seen_ids.add(node_id)
            nodes.append(
                {
                    "id": node_id,
                    "label": n.get("label", node_id),
                    "type": n.get("type", "other"),
                    "description": n.get("description", ""),
                    "source_images": [source],
                }
            )

        edges = []
        for e in graph.get("edges", []):
            src = re.sub(r"\s+", "_", str(e.get("source", "")).strip())
            tgt = re.sub(r"\s+", "_", str(e.get("target", "")).strip())
            if not src or not tgt or src not in seen_ids or tgt not in seen_ids:
                continue
            edges.append(
                {
                    "source": src,
                    "target": tgt,
                    "relation": e.get("relation", "depends_on"),
                    "description": e.get("description", ""),
                    "source_images": [source],
                }
            )

        return {"nodes": nodes, "edges": edges}

    @staticmethod
    def _annotate_skill(skill_md: str, image_id: str, image_path: str) -> str:
        header = f"<!-- source_image: {image_path} | image_id: {image_id} -->\n\n"
        return header + skill_md
