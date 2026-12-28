# Handbook evaluation (62 questions)

| Metric | Plain RAG | + Date filter | + Names the version | + Conflict warnings | + Hybrid search (final) |
|---|---|---|---|---|---|
| Correct (all 62) | 53% | 87% | 98% | 98% | 100% |
| Changed rules | 23% | 86% | 95% | 95% | 100% |
| Removed rules | 0% | 100% | 100% | 100% | 100% |
| As-of accuracy | 0% | 44% | 100% | 100% | 100% |
| Unchanged | 100% | 100% | 100% | 100% | 100% |
| Refuses unknowns | 100% | 100% | 100% | 100% | 100% |
| Current-version % (top-1) | 51% | 89% | 89% | 89% | 89% |
| Wrong-version chunks ↓ | 59% | 0% | 0% | 0% | 0% |
| Names version | 0% | 0% | 100% | 100% | 100% |
| Conflict precision | - | - | - | 100% | 88% |
| Conflict recall | 0% | 0% | 0% | 75% | 88% |

# pandas docs evaluation (48 questions)

| Metric | Plain RAG | Version-aware | Version-aware + hybrid |
|---|---|---|---|
| Correct (all 48) | 85% | 92% | 92% |
| Asked for a version | 82% | 91% | 94% |
| No version → latest | 100% | 100% | 100% |
| Feature not yet released | 100% | 100% | 86% |
| Refuses unknowns | 67% | 67% | 67% |
| Right section retrieved | 84% | 92% | 95% |
| Top chunk from right version | 66% | 76% | 76% |
| Wrong-version chunks ↓ | 15% | 0% | 0% |
| Names version | 58% | 95% | 92% |

# pandas: answering model comparison (placeholder prompt)

| Metric | llama3.2 3B | llama3.2 3B + hybrid | qwen2.5 7B | qwen2.5 7B + hybrid |
|---|---|---|---|---|
| Correct (all 48) | 90% | 92% | 90% | 96% |
| Asked for a version | 94% | 97% | 88% | 97% |
| No version → latest | 100% | 100% | 100% | 100% |
| Feature not yet released | 71% | 71% | 100% | 100% |
| Refuses unknowns | 67% | 67% | 67% | 67% |
| Right section retrieved | 92% | 95% | 92% | 95% |
| Top chunk from right version | 76% | 76% | 76% | 76% |
| Wrong-version chunks ↓ | 0% | 0% | 0% | 0% |
| Names version | 92% | 89% | 89% | 95% |

# Handbook: answering model comparison

| Metric | llama3.2 3B | llama3.2 3B + hybrid | qwen2.5 7B | qwen2.5 7B + hybrid |
|---|---|---|---|---|
| Correct (all 62) | 98% | 100% | 98% | 100% |
| Changed rules | 95% | 100% | 95% | 100% |
| Removed rules | 100% | 100% | 100% | 100% |
| As-of accuracy | 100% | 100% | 100% | 100% |
| Unchanged | 100% | 100% | 100% | 100% |
| Refuses unknowns | 100% | 100% | 100% | 100% |
| Current-version % (top-1) | 89% | 89% | 89% | 89% |
| Wrong-version chunks ↓ | 0% | 0% | 0% | 0% |
| Names version | 100% | 100% | 98% | 100% |
| Conflict precision | 100% | 88% | 100% | 88% |
| Conflict recall | 75% | 88% | 75% | 88% |
