# Hybrid Search and Rank Fusion

Hybrid search combines dense vector retrieval with lexical retrieval such as BM25. BM25 scores documents by term frequency and inverse document frequency, so it excels at exact keywords, names and codes, which are the weak spot of embeddings.

The two ranked lists need to be merged. Reciprocal rank fusion (RRF) adds up 1 divided by (k plus rank) for each list in which a document appears. Because it uses ranks instead of raw scores, it needs no score normalisation, and the constant k, often 60, damps the influence of top positions.

Multi-query expansion improves recall further. The system rewrites the user question into several differently worded queries, retrieves for each one, and fuses all the rankings together.
