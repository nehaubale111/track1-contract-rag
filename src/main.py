"""
Main pipeline: ingest -> retrieve -> agentic extract+validate+retry -> output JSON.

Usage:
    python main.py [--pdf PATH] [--schema PATH] [--output PATH] [--max-retries N]
"""
import argparse
import json
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from ingest import extract_chunks
from retrieval import VectorStore
from agent import extract
from validator import finalize_notes


def run_pipeline(pdf_path: str, schema_path: str, output_path: str, max_retries: int = 2):
    print(f"\n{'='*60}")
    print("STEP 1: Ingestion & Chunking")
    print("="*60)
    chunks = extract_chunks(pdf_path)
    print(f"Extracted {len(chunks)} chunks")
    for c in chunks[:3]:
        print(f"  [{c.chunk_id}] {c.chunk_type} | {c.source} | {c.section or 'no section'}")

    print(f"\n{'='*60}")
    print("STEP 2: Building Vector Store (FAISS + sentence-transformers, "
          "falls back to TF-IDF if embedding model unavailable)")
    print("="*60)
    store = VectorStore()
    store.build(chunks)

    schema = None
    if schema_path and os.path.exists(schema_path):
        with open(schema_path) as f:
            schema = json.load(f)
        print(f"\nLoaded JSON Schema from {schema_path}")
    else:
        print(f"\nWARNING: schema file not found at {schema_path} — "
              f"formal JSON Schema validation will be skipped.")

    print(f"\n{'='*60}")
    print("STEP 3: Agentic Extraction + Validation Workflow")
    print("(retrieve -> extract -> validate -> retry failed fields -> re-validate, "
          f"max {max_retries} retries)")
    print("="*60)
    result = extract(store, schema=schema, max_retries=max_retries)

    result = finalize_notes(result)

    n_notes = len(result.get("validation_notes", []))
    print(f"\nFinal validation_notes count: {n_notes}")
    for note in result["validation_notes"]:
        print(f"  [{note['severity'].upper()}] {note['field']}: {note['issue'][:100]}...")

    print(f"\n{'='*60}")
    print(f"STEP 4: Writing output -> {output_path}")
    print("="*60)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(result, f, indent=2)
    print("Done.")
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Contract RAG extraction pipeline")
    parser.add_argument(
        "--pdf",
        default=os.path.join(os.path.dirname(__file__), "..", "data", "input", "Track1_Sample_Contract.pdf"),
        help="Path to contract PDF",
    )
    parser.add_argument(
        "--schema",
        default=os.path.join(os.path.dirname(__file__), "..", "data", "input", "Track1_Extraction_Schema.json"),
        help="Path to target JSON Schema",
    )
    parser.add_argument(
        "--output",
        default=os.path.join(os.path.dirname(__file__), "..", "output", "extraction.json"),
        help="Output JSON path",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=2,
        help="Maximum agentic retry rounds for failed fields (default 2)",
    )
    args = parser.parse_args()
    run_pipeline(args.pdf, args.schema, args.output, max_retries=args.max_retries)
