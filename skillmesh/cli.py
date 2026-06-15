"""
cli.py -- command line interface for the local SkillMesh pipeline.

Usage examples
--------------

Ingest a sequence of diagram images:

    python cli.py ingest diagram1.png diagram2.png diagram3.png
    python cli.py ingest --dir ./diagrams

Ask questions over everything ingested so far:

    python cli.py ask "What breaks if Falcon fails?"
    python cli.py ask "Where is risk scoring happening?"
    python cli.py ask "How does the ingestion pipeline work?"

Inspect the dependency graph directly (no LLM needed):

    python cli.py graph summary
    python cli.py graph impact Falcon
    python cli.py graph search risk

Testing without a real LLM (no model server required):

    python cli.py ingest --dir ./test_images --mock
    python cli.py ask "What breaks if Falcon fails?" --mock
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

from config import CONFIG, ensure_dirs
from graph_engine import LocalGraphEngine
from ingest import IngestPipeline
from llm_client import LLMError, build_llm_client
from rag_engine import RagEngine
from vector_store import FaissVectorStore

IMAGE_EXTENSIONS = ("*.png", "*.jpg", "*.jpeg", "*.webp", "*.bmp")


def _build_llm(mock: bool):
    if mock:
        from mock_llm import MockLLMClient

        return MockLLMClient()
    return build_llm_client(CONFIG)


def _build_components(mock: bool = False):
    ensure_dirs()
    llm = _build_llm(mock)
    vector_store = FaissVectorStore(CONFIG)
    graph_engine = LocalGraphEngine(CONFIG["paths"]["master_graph"])
    return llm, vector_store, graph_engine


def cmd_ingest(args):
    llm, vector_store, graph_engine = _build_components(mock=args.mock)
    pipeline = IngestPipeline(CONFIG, llm, vector_store, graph_engine)

    image_paths = list(args.images)
    if args.dir:
        for ext in IMAGE_EXTENSIONS:
            image_paths.extend(sorted(glob.glob(os.path.join(args.dir, ext))))

    if not image_paths:
        print("No images given. Pass image paths or --dir <folder>.")
        return 1

    for p in image_paths:
        print(f"Ingesting {p} ...")
        try:
            result = pipeline.ingest_image(p)
        except LLMError as e:
            print(f"  LLM error: {e}")
            return 1

        print(
            f"  -> {result['image_id']}: "
            f"{result['nodes_in_image']} node(s), {result['edges_in_image']} edge(s), "
            f"{result['chunks_indexed']} chunk(s) indexed"
        )
        print(f"     skill.md   -> {result['skill_path']}")
        print(f"     graph.json -> {result['graph_path']}")

    print(f"\nVector store now has {vector_store.count()} chunks total.")
    print(
        f"Graph now has {graph_engine.graph.number_of_nodes()} node(s), "
        f"{graph_engine.graph.number_of_edges()} edge(s) total."
    )
    return 0


def cmd_ask(args):
    llm, vector_store, graph_engine = _build_components(mock=args.mock)
    rag = RagEngine(llm, vector_store, graph_engine, top_k=CONFIG["vector_store"]["top_k"])
    try:
        answer = rag.ask(args.question)
    except LLMError as e:
        print(f"LLM error: {e}")
        return 1
    print(answer)
    return 0


def cmd_graph(args):
    _, _, graph_engine = _build_components(mock=True)  # graph commands never need an LLM

    if args.action == "summary":
        print(graph_engine.summary())
        return 0

    if args.target is None:
        print(f"`graph {args.action}` requires a target name, e.g.: python cli.py graph {args.action} Falcon")
        return 1

    if args.action == "impact":
        analysis = graph_engine.impact_analysis(args.target)
        if not analysis.get("found"):
            print(f"No component found matching '{args.target}'.")
            return 1
        print(f"Node: {analysis['node']} ({analysis['attrs'].get('label')})")
        print(f"Description: {analysis['attrs'].get('description', '')}")
        print("\nWould break if this fails:")
        if analysis["would_break"]:
            for n in analysis["would_break"]:
                print(f"  - {n['id']} ({n['label']})")
        else:
            print("  (nothing else depends on it)")
        print("\nDepends on:")
        if analysis["depends_on"]:
            for n in analysis["depends_on"]:
                print(f"  - {n['id']} ({n['label']})")
        else:
            print("  (no further dependencies)")
        return 0

    if args.action == "search":
        matches = graph_engine.search_nodes(args.target)
        if not matches:
            print(f"No components matching '{args.target}'.")
            return 1
        for m in matches:
            print(f"- {m['id']} ({m.get('label')}): {m.get('description', '')}")
        return 0

    return 1


def main():
    parser = argparse.ArgumentParser(
        description="Local SkillMesh: diagrams -> skill.md + graph.json -> FAISS + GraphRAG"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="Ingest one or more diagram images")
    p_ingest.add_argument("images", nargs="*", help="Image file paths")
    p_ingest.add_argument("--dir", help="Ingest all images in this directory")
    p_ingest.add_argument("--mock", action="store_true", help="Use the offline mock LLM (for testing)")
    p_ingest.set_defaults(func=cmd_ingest)

    p_ask = sub.add_parser("ask", help="Ask a question over the ingested knowledge")
    p_ask.add_argument("question")
    p_ask.add_argument("--mock", action="store_true", help="Use the offline mock LLM (for testing)")
    p_ask.set_defaults(func=cmd_ask)

    p_graph = sub.add_parser("graph", help="Inspect the dependency graph directly (no LLM needed)")
    p_graph.add_argument("action", choices=["summary", "impact", "search"])
    p_graph.add_argument("target", nargs="?", default=None)
    p_graph.set_defaults(func=cmd_graph)

    args = parser.parse_args()
    sys.exit(args.func(args))


if __name__ == "__main__":
    main()
