"""
ingest.py -- Ingestion Pipeline.

Mirrors the design:

    upload image -> extractor -> save files -> push to vector DB -> load into graph

For an image sequence, each image is processed in turn and contributes its
own skill.md + graph.json, which are merged into the shared vector index and
master dependency graph.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import List

from extractor import DiagramExtractor


class IngestPipeline:
    def __init__(self, config: dict, llm_client, vector_store, graph_engine):
        self.config = config
        self.extractor = DiagramExtractor(llm_client)
        self.vector_store = vector_store
        self.graph_engine = graph_engine

    def ingest_image(self, image_path: str) -> dict:
        image_id = Path(image_path).stem
        skill_md, graph_json = self.extractor.extract(image_path, image_id)

        skill_path = os.path.join(self.config["paths"]["skills_dir"], f"{image_id}.skill.md")
        graph_path = os.path.join(self.config["paths"]["graphs_dir"], f"{image_id}.graph.json")

        with open(skill_path, "w", encoding="utf-8") as f:
            f.write(skill_md)

        with open(graph_path, "w", encoding="utf-8") as f:
            json.dump(graph_json, f, indent=2)

        n_chunks = self.vector_store.add_document(
            image_id, skill_md, metadata={"source_image": str(image_path)}
        )
        self.graph_engine.merge_subgraph(graph_json)

        return {
            "image_id": image_id,
            "skill_path": skill_path,
            "graph_path": graph_path,
            "chunks_indexed": n_chunks,
            "nodes_in_image": len(graph_json.get("nodes", [])),
            "edges_in_image": len(graph_json.get("edges", [])),
        }

    def ingest_sequence(self, image_paths: List[str]) -> List[dict]:
        return [self.ingest_image(p) for p in image_paths]
