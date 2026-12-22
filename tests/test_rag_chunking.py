from pathlib import Path
from codepilot.rag import DocIndex


def test_chunking_preserves_content_and_bounds_size():
    source = Path("sample.md")
    text = "\n\n".join(["A" * 800, "B" * 800, "C" * 800])
    chunks = DocIndex._chunks(source, text, max_chars=500, overlap=50)
    assert chunks
    assert all(name == "sample.md" for name, _ in chunks)
    assert all(len(chunk) <= 500 for _, chunk in chunks)
    assert "A" in "".join(chunk for _, chunk in chunks)
    assert "B" in "".join(chunk for _, chunk in chunks)
    assert "C" in "".join(chunk for _, chunk in chunks)
