#!/usr/bin/env python
# generate_tools_training_data.py
#
# Use a local big LLM via Ollama to generate tools-aware training data:
#  - schemas + documents
#  - questions that require SQL, docs, or both
#  - tool_calls (run_sql, search_docs)
#  - tool_results
#  - final_answer
#
# Output: tools_traces.jsonl

import json
import requests
from pathlib import Path
from typing import List, Dict

OLLAMA_URL = "http://localhost:11434/api/generate"
TEACHER_MODEL = "gpt-oss:20b"

NUM_SCHEMAS = 3
QAS_PER_SCHEMA = 10

OUT_PATH = Path("tools_traces.jsonl")

TOOLS_DEFINITION_TEXT = """
You have access to the following tools:

1) run_sql
   - description: run a SQL query on the relational database defined by the schema.
   - args: { "query": "SQL_QUERY_STRING" }
   - returns: a list of rows, where each row is a JSON object mapping column names to values.

2) search_docs
   - description: search a corpus of unstructured text documents (emails, notes, call summaries, etc.).
   - args: {
       "query": "TEXT_QUERY",
       "k": INTEGER_NUMBER_OF_SNIPPETS_TO_RETURN
     }
   - returns: a list of short text snippets, each a JSON object with at least:
       { "doc_id": "...", "snippet": "..." }
"""


def call_ollama(prompt: str, model: str = TEACHER_MODEL) -> str:
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
    }
    resp = requests.post(OLLAMA_URL, json=payload)
    resp.raise_for_status()
    data = resp.json()
    return data["response"]


def build_schema_prompt(schema_index: int) -> str:
    return f"""
You are a large language model acting as a tutor to a smaller tool-using agent.

Your job for this schema is:

 1) Invent ONE realistic relational database schema in SQL DDL.
    - 3 to 6 tables
    - Include primary keys and foreign keys
    - Use a coherent domain (e.g. e-commerce, insurance, HR, logistics, learning platform, etc.)

 2) Invent a small unstructured document corpus that logically matches the schema's entities.
    - At least 5 documents, each with:
        doc_id, related_entity (e.g. customer_id, order_id, user_id, etc.), and snippet (a short paragraph).
    - Documents should contain qualitative information: complaints, feedback, reasons, notes.

 3) Produce EXACTLY {QAS_PER_SCHEMA} question–answer cases for this schema.

The tools available to the agent are described as follows:

{TOOLS_DEFINITION_TEXT}

For each question–answer case, create a JSON object with:

  - "question": a natural language question from a business user.
    The question must be answerable by:
      * SQL only  (some cases)
      * docs only (some cases)
      * both SQL and docs (some cases)

    Across all {QAS_PER_SCHEMA} questions for this schema, ensure:
      - At least 3 require only SQL (no unstructured info).
      - At least 3 require only docs.
      - At least 3 require a combination of SQL and docs.

  - "tool_calls": a list of tool invocations that a good agent should perform in order,
      using only:
        - run_sql
        - search_docs
    Each tool call is a JSON object: {{"name": "...", "args": {{...}}}}.

  - "tool_results": a JSON object containing the simulated results of those calls:
        {{
          "run_sql": [ ... ],      // list of rows (JSON objects) or empty list
          "search_docs": [ ... ]   // list of doc snippet objects or empty list
        }}

  - "final_answer": a concise natural-language answer based solely on tool_results.

Output format:

Return a SINGLE JSON object with structure:

{{
  "schema_name": "SomeName",
  "schema_ddl": "CREATE TABLE ...; ...",
  "documents": [
    {{"doc_id": "...", "related_entity": "...", "snippet": "..."}}, ...
  ],
  "qa_pairs": [
    {{
      "question": "...",
      "tool_calls": [{{"name": "run_sql", "args": {{...}}}}, ...],
      "tool_results": {{
        "run_sql": [ ... ],
        "search_docs": [ ... ]
      }},
      "final_answer": "..."
    }}, ...
  ]
}}

Requirements:
- Make sure schema_ddl, documents, tool_calls, tool_results, and final_answer are consistent.
- tool_calls must only use the two tools: run_sql and search_docs.
- tool_results.run_sql must match the queries implied by tool_calls.
- tool_results.search_docs must be coherent snippets compatible with the documents.
- final_answer must be derivable from tool_results.
- Return ONLY valid JSON. No comments, no backticks, no extra text.
"""


def generate_schemas(num_schemas: int) -> List[Dict]:
    schemas = []
    for i in range(num_schemas):
        print(f"Generating tools-aware schema {i + 1}/{num_schemas}...")
        prompt = build_schema_prompt(i)
        raw = call_ollama(prompt)
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            print(f"Failed to parse JSON for schema {i + 1}. Raw response snippet:")
            print(raw[:1000])
            continue

        if "schema_ddl" not in obj or "documents" not in obj or "qa_pairs" not in obj:
            print(f"Schema {i + 1} JSON missing required fields. Skipping.")
            continue

        schemas.append(obj)
    return schemas


def flatten_schemas_to_traces(schemas: List[Dict]) -> List[Dict]:
    traces = []
    for schema_obj in schemas:
        schema_name = schema_obj.get("schema_name", "UnknownSchema")
        schema_ddl = schema_obj.get("schema_ddl", "").strip()
        documents = schema_obj.get("documents", [])
        qa_pairs = schema_obj.get("qa_pairs", [])

        for qa in qa_pairs:
            rec = {
                "schema_name": schema_name,
                "schema_ddl": schema_ddl,
                "tools_definition": TOOLS_DEFINITION_TEXT.strip(),
                "documents": documents,
                "question": qa.get("question", "").strip(),
                "tool_calls": qa.get("tool_calls", []),
                "tool_results": qa.get("tool_results", {}),
                "final_answer": qa.get("final_answer", "").strip(),
            }
            traces.append(rec)
    return traces


def main():
    schemas = generate_schemas(NUM_SCHEMAS)
    print(f"Successfully generated {len(schemas)} tools-aware schemas.")

    traces = flatten_schemas_to_traces(schemas)
    print(f"Flattened into {len(traces)} tools QA traces.")

    with OUT_PATH.open("w", encoding="utf-8") as f:
        for t in traces:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")

    print(f"Wrote {len(traces)} lines to {OUT_PATH}")


if __name__ == "__main__":
    main()
