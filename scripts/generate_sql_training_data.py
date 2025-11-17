#!/usr/bin/env python
# generate_sql_training_data.py
#
# Use a local big LLM hosted by Ollama (e.g. gpt-oss:20b) to generate
# training data for a small SLM that learns:
#   - Given a schema + question -> write the SQL query.
#   - Given schema + question + SQL result -> write a natural-language answer.
#
# Output: sql_traces.jsonl

import json
import requests
from pathlib import Path
from typing import List, Dict

OLLAMA_URL = "http://localhost:11434/api/generate"
TEACHER_MODEL = "gpt-oss:20b"  # change to your local model name

NUM_SCHEMAS = 5
QAS_PER_SCHEMA = 8

OUT_PATH = Path("sql_traces.jsonl")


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
You are a large language model acting as a data engineering + SQL tutor.

Task:
- Invent ONE realistic but synthetic relational database schema.
- The schema should have BETWEEN 3 AND 6 TABLES.
- Include different kinds of relations:
  - one-to-many (via foreign keys),
  - many-to-many (via link tables) if you like,
  - and a mix of integer / text / date / numeric columns.
- Use clear, conventional names (e.g., customers, orders, order_items, products, payments).

For this schema, generate EXACTLY {QAS_PER_SCHEMA} question-answer pairs where:
  - Each question is a natural language question that requires at least WHERE, GROUP BY, or JOIN.
  - At least HALF of the questions must require JOINs across two or more tables.
  - For each question you must provide:

    1) "sql_query": a correct SQL SELECT query that answers the question.
    2) "simulated_result": a small list (2–5 rows) of plausible example results
       (list of JSON objects with column names as keys).
    3) "answer": a brief natural language answer that summarizes the simulated_result.

Output format:
Return a SINGLE JSON object with the structure:

{{
  "schema_name": "SomeDescriptiveName",
  "schema_ddl": "CREATE TABLE ...; CREATE TABLE ...; ...",
  "qa_pairs": [
    {{
      "question": "...",
      "sql_query": "...",
      "simulated_result": [ {{...}}, {{...}} ],
      "answer": "..."
    }},
    ...
  ]
}}

Requirements:
- "schema_ddl" must contain valid SQL DDL for all tables, including primary and foreign keys.
- "qa_pairs" must have EXACTLY {QAS_PER_SCHEMA} elements.
- sql_query must reference the tables/columns defined in schema_ddl.
- simulated_result must be consistent with the query and the schema.
- answer must be consistent with simulated_result.
- Return ONLY valid JSON. No comments, no backticks, no extra text.
"""


def generate_schemas(num_schemas: int) -> List[Dict]:
    schemas = []
    for i in range(num_schemas):
        print(f"Generating schema {i + 1}/{num_schemas}...")
        prompt = build_schema_prompt(i)
        raw = call_ollama(prompt)
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            print(f"Failed to parse JSON for schema {i + 1}. Raw response snippet:")
            print(raw[:1000])
            continue

        if "schema_ddl" not in obj or "qa_pairs" not in obj:
            print(f"Schema {i + 1} JSON missing required fields. Skipping.")
            continue

        schemas.append(obj)
    return schemas


def flatten_schemas_to_traces(schemas: List[Dict]) -> List[Dict]:
    traces = []
    for schema_obj in schemas:
        schema_name = schema_obj.get("schema_name", "UnknownSchema")
        schema_ddl = schema_obj.get("schema_ddl", "").strip()
        qa_pairs = schema_obj.get("qa_pairs", [])

        for qa in qa_pairs:
            rec = {
                "schema_name": schema_name,
                "schema_ddl": schema_ddl,
                "question": qa.get("question", "").strip(),
                "sql_query": qa.get("sql_query", "").strip(),
                "simulated_result": qa.get("simulated_result", []),
                "answer": qa.get("answer", "").strip(),
            }
            traces.append(rec)
    return traces


def main():
    schemas = generate_schemas(NUM_SCHEMAS)
    print(f"Successfully generated {len(schemas)} schemas.")

    traces = flatten_schemas_to_traces(schemas)
    print(f"Flattened into {len(traces)} QA traces.")

    with OUT_PATH.open("w", encoding="utf-8") as f:
        for t in traces:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")

    print(f"Wrote {len(traces)} lines to {OUT_PATH}")


if __name__ == "__main__":
    main()
