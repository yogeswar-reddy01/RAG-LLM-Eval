# Chunking Strategies

Documents are split into chunks before indexing because embeddings and prompts have limited size. Chunk size is a trade-off: small chunks give precise retrieval but may lose surrounding context, while large chunks keep context but dilute the embedding with unrelated content.

Overlap between neighbouring chunks protects sentences that would otherwise be cut at a boundary. A common starting point is 100 to 200 words per chunk with about 10 to 20 percent overlap.

Paragraph-aware chunking respects natural boundaries such as paragraphs and markdown headings. Attaching the nearest heading to each chunk gives the retriever extra signal about what the passage covers.
