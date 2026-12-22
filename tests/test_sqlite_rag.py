import sys
from types import SimpleNamespace

import pytest

from codepilot.rag import DocIndex


def test_persistent_cosine_search_and_refresh(tmp_path, monkeypatch):
    encoded = []

    class Model:
        def __init__(self, name, *, local_files_only):
            assert local_files_only

        def encode(self, texts, **kwargs):
            encoded.extend(texts)
            vectors = {"a": [100, 100], "b": [2, 0], "c": [-1, 0], "query": [3, 0]}
            return [vectors[text] for text in texts]

    monkeypatch.setitem(sys.modules, "sentence_transformers",
                        SimpleNamespace(SentenceTransformer=Model))
    first = tmp_path / "first.md"
    second = tmp_path / "second.txt"
    first.write_text("a")
    second.write_text("b")
    store = tmp_path / "vectors"
    index = DocIndex(tmp_path, store)
    assert encoded == ["a", "b"]
    encoded.clear()
    index = DocIndex(tmp_path, store)
    assert index.ingest() == 2
    assert not encoded
    hits = index.search("query")
    assert [h["source"] for h in hits] == ["second.txt", "first.md"]
    assert hits[1]["score"] == pytest.approx(2 ** -0.5)
    assert hits[1]["distance"] == pytest.approx(1 - 2 ** -0.5)
    first.write_text("c")
    index.ingest([first])
    assert [h["text"] for h in index.search("query")] == ["b", "c"]
    second.write_text("")
    index.ingest()
    assert index.search("query")[0]["score"] == -1
    assert index.search(" ") == index.search("query", k=0) == []
