# Evaluation results

2026-12-28, chat model `gpt-6-luna`, embedding model `text-embedding-3-small`, 18 scenarios, average of 3 run(s).

| Mode | Correct answers | Stale answers (update scenarios) | Prompt tokens per question |
|---|---|---|---|
| `none` | 17% | 0% | 1098 |
| `vector_only` | 91% | 11% | 1188 |
| `layered` | 100% | 0% | 660 |

Correct answers by type:

| Mode | Recall | Update | Past incident | Long chat |
|---|---|---|---|---|
| `none` | 0% | 0% | 0% | 100% |
| `vector_only` | 78% | 89% | 100% | 100% |
| `layered` | 100% | 100% | 100% | 100% |

Prompt tokens count only the call that answers the question. In `layered`, the fact writer, compaction and incident reports also use tokens, and those are not in the table.
