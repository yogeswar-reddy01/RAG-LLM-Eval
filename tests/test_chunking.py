from rag_platform.chunking import chunk_document


def test_chunks_respect_max_words_and_keep_heading():
    text = "# Title\n\n" + "\n\n".join(" ".join(f"w{i}_{j}" for j in range(40)) for i in range(6))
    chunks = chunk_document("doc", text, max_words=60, overlap=10)
    assert len(chunks) > 1
    assert all(c.text.startswith("Title\n") for c in chunks)
    assert all(c.meta["n_words"] <= 60 for c in chunks)
    assert [c.id for c in chunks] == [f"doc::{i}" for i in range(len(chunks))]


def test_overlap_repeats_tail_words():
    words = " ".join(f"t{i}" for i in range(100))
    chunks = chunk_document("d", words, max_words=40, overlap=10)
    first_tail = chunks[0].text.split()[-10:]
    assert chunks[1].text.split()[:10] == first_tail


def test_empty_and_invalid():
    assert chunk_document("d", "   \n\n ") == []
    try:
        chunk_document("d", "x", max_words=5, overlap=5)
    except ValueError:
        return
    raise AssertionError("expected ValueError")
