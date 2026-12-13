# Evaluating RAG Systems

RAG quality should be measured separately for retrieval and generation. Retrieval metrics include hit rate, which checks whether a relevant document appears in the top k results, and mean reciprocal rank (MRR), which rewards ranking the relevant document higher.

Generation is judged on faithfulness, also called groundedness, which asks whether every claim in the answer is supported by the retrieved context. Answer relevance asks whether the answer actually addresses the question, and context relevance asks whether the retrieved passages are useful for it.

Faithfulness can be estimated with an LLM acting as judge or with cheaper lexical overlap heuristics. A good evaluation set also contains unanswerable questions to verify that the system abstains instead of inventing an answer.
