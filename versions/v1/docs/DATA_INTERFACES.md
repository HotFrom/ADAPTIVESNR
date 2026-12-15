# Data and Workspace Interfaces

## MetaQA

The knowledge base is read from `kb.txt`, one triple per line:

```text
subject|relation|object
```

The question file is a JSON list. Required fields are:

```json
{
  "id": "optional-id",
  "question": "question text",
  "qtype": "movie_to_actor_to_movie",
  "answer": ["gold entity"],
  "topic_entity": "optional explicit topic entity"
}
```

If `topic_entity` is absent, the topic entity must be enclosed in square
brackets in the question.

## Fixed-hop GraphRAG

The runner reads three JSON artifacts from one workspace directory.

`vdb_entities.json`:

```json
{"data": [{"entity_name": "ENTITY", "content": "...", "source_id": "chunk-1"}]}
```

`vdb_relationships.json`:

```json
{
  "data": [
    {
      "__id__": "relation-1",
      "src_id": "ENTITY_A",
      "tgt_id": "ENTITY_B",
      "content": "...",
      "source_id": "chunk-1"
    }
  ]
}
```

`kv_store_text_chunks.json`:

```json
{"chunk-1": {"content": "...", "tokens": 20}}
```

Multiple source IDs may be joined with `<SEP>`.

The questions file is a JSON list with `id`, `question`, `answer`, and
optionally `source`, `evidence`, and `question_type`.
