# Retrieval-Augmented Generation Overview

Retrieval-augmented generation (RAG) combines a retriever with a large language model. Instead of relying only on what the model memorised during training, the system first fetches relevant passages from an external knowledge base and places them in the prompt.

RAG reduces hallucination because the model can ground its answer in retrieved evidence, and it lets teams update knowledge by re-indexing documents instead of retraining the model. The main stages are ingestion, retrieval, prompt construction and generation.

A typical failure of RAG is retrieval returning irrelevant passages. When that happens the model may still produce a fluent but wrong answer, which is why systems should score context relevance and abstain when nothing relevant is found.
