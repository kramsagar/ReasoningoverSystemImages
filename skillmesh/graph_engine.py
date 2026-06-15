"""
graph_engine.py -- local dependency graph engine (NetworkX DiGraph).

This is the "topology" component from the design -- the graph.json ->
impact analysis half of the system.

Each ingested diagram contributes a small subgraph; subgraphs are merged
into one master dependency graph, persisted as plain JSON on disk
(data/graphs/master_graph.json).

Edge convention: an edge (A -> B) means "A depends on / calls B". So if B
fails, every node with a path TO B (B's ancestors in the graph) is
potentially affected -- that's "what breaks if B fails".
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import networkx as nx


class LocalGraphEngine:
    def __init__(self, path: str):
        self.path = Path(path)
        self.graph = nx.DiGraph()
        self._load()

    # -- persistence ---------------------------------------------------------

    def _load(self) -> None:
        if not self.path.exists():
            return
        with open(self.path, "r", encoding="utf-8") as f:
            data = json.load(f)
        for n in data.get("nodes", []):
            node_id = n["id"]
            attrs = {k: v for k, v in n.items() if k != "id"}
            self.graph.add_node(node_id, **attrs)
        for e in data.get("edges", []):
            attrs = {k: v for k, v in e.items() if k not in ("source", "target")}
            self.graph.add_edge(e["source"], e["target"], **attrs)

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        data: Dict[str, Any] = {"nodes": [], "edges": []}
        for n, attrs in self.graph.nodes(data=True):
            data["nodes"].append({"id": n, **attrs})
        for u, v, attrs in self.graph.edges(data=True):
            data["edges"].append({"source": u, "target": v, **attrs})
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    # -- ingestion -------------------------------------------------------------

    def merge_subgraph(self, graph_json: Dict[str, Any]) -> None:
        """Merge a {"nodes": [...], "edges": [...]} subgraph (as produced by
        extractor.DiagramExtractor) into the master graph, and persist."""

        for n in graph_json.get("nodes", []):
            node_id = n["id"]
            attrs = {k: v for k, v in n.items() if k != "id"}
            new_sources = set(attrs.pop("source_images", []))

            if node_id in self.graph:
                existing = self.graph.nodes[node_id]
                existing_sources = set(existing.get("source_images", []))
                for k, v in attrs.items():
                    if v:
                        existing[k] = v
                existing["source_images"] = sorted(existing_sources | new_sources)
            else:
                attrs["source_images"] = sorted(new_sources)
                self.graph.add_node(node_id, **attrs)

        for e in graph_json.get("edges", []):
            u, v = e["source"], e["target"]
            attrs = {k: val for k, val in e.items() if k not in ("source", "target")}
            new_sources = set(attrs.pop("source_images", []))

            if self.graph.has_edge(u, v):
                existing = self.graph.edges[u, v]
                existing_sources = set(existing.get("source_images", []))
                for k, val in attrs.items():
                    if val:
                        existing[k] = val
                existing["source_images"] = sorted(existing_sources | new_sources)
            else:
                attrs["source_images"] = sorted(new_sources)
                self.graph.add_edge(u, v, **attrs)

        self.save()

    # -- queries -------------------------------------------------------------------

    def find_node(self, query: str) -> Optional[str]:
        """Best-effort fuzzy lookup of a node id from free text
        (e.g. 'Falcon' or 'the falcon payment service')."""
        q = query.strip().lower()
        if not q:
            return None

        # 1) exact id match (case-insensitive)
        for n in self.graph.nodes:
            if str(n).lower() == q:
                return n

        # 2) exact label match
        for n, attrs in self.graph.nodes(data=True):
            if str(attrs.get("label", "")).lower() == q:
                return n

        # 3) node id/label is a whole word inside the query, or vice versa
        for n, attrs in self.graph.nodes(data=True):
            label = str(attrs.get("label", n)).lower()
            if str(n).lower() in q or label in q or q in str(n).lower() or q in label:
                return n

        return None

    def impact_analysis(self, query: str) -> Dict[str, Any]:
        """If the matched node fails, what else is affected (its ancestors -
        things that depend on it), and what does it itself depend on (its
        descendants)?"""
        node_id = self.find_node(query)
        if node_id is None:
            return {"query": query, "found": False}

        affected = sorted(nx.ancestors(self.graph, node_id))
        depends_on = sorted(nx.descendants(self.graph, node_id))

        return {
            "query": query,
            "found": True,
            "node": node_id,
            "attrs": dict(self.graph.nodes[node_id]),
            "would_break": [
                {"id": n, "label": self.graph.nodes[n].get("label", n)} for n in affected
            ],
            "depends_on": [
                {"id": n, "label": self.graph.nodes[n].get("label", n)} for n in depends_on
            ],
        }

    def search_nodes(self, keyword: str) -> List[Dict[str, Any]]:
        kw = keyword.strip().lower()
        results = []
        for n, attrs in self.graph.nodes(data=True):
            haystacks = [str(n), str(attrs.get("label", "")), str(attrs.get("description", ""))]
            if any(kw in h.lower() for h in haystacks):
                results.append({"id": n, **attrs})
        return results

    def summary(self) -> str:
        if self.graph.number_of_nodes() == 0:
            return "(graph is empty -- run `python cli.py ingest ...` first)"

        lines = [
            f"Nodes: {self.graph.number_of_nodes()}, Edges: {self.graph.number_of_edges()}",
            "",
        ]
        for n, attrs in sorted(self.graph.nodes(data=True)):
            label = attrs.get("label", n)
            desc = attrs.get("description", "")
            lines.append(f"- {n} ({label}): {desc}")
            for _, tgt, eattrs in self.graph.out_edges(n, data=True):
                rel = eattrs.get("relation", "depends_on")
                lines.append(f"    -> {rel} -> {tgt}")
        return "\n".join(lines)
