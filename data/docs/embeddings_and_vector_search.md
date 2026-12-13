# Embeddings and Vector Search

An embedding model maps text to a dense vector so that texts with similar meaning end up close together. Retrieval embeds the user query with the same model and ranks stored chunks by cosine similarity, which measures the angle between two vectors.

Vectors are usually L2-normalised so that cosine similarity becomes a simple dot product. For large collections, approximate nearest neighbor indexes such as HNSW trade a small amount of accuracy for much faster search than a brute-force scan.

Dense retrieval handles paraphrases well, for example matching "car" with "automobile", but it can miss exact identifiers, error codes and rare keywords.
