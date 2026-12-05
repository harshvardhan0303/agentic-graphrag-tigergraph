"""Comparison pipelines for the form's benchmark table (not part of build.sh / run.sh).

RAG       : question -> embedding -> FAISS vector search over the corpus chunks -> one answer call.
GraphRAG  : the same vector search finds the starting documents -> a FIXED expansion through
            TigerGraph (installed queries, no planning) -> one answer call.
Both use the same LLM, the same answer prompt (src/v2/prompts.ANSWER_SYSTEM) and the same answer
format as the agent, and are scored with the same scripts/score.py.
"""
