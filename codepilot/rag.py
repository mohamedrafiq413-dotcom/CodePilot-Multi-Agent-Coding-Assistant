"""Persistent SQLite vector search using Sentence Transformers and NumPy."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Iterable

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class DocIndex:
    def __init__(
        self,
        docs_dir: str | Path,
        persist_dir: str | Path = ".data/vectors",
        collection: str = "codepilot_docs",
        model_name: str = DEFAULT_MODEL,
    ):
        # Keep model and numerical imports out of lightweight MCP sessions.
        from sentence_transformers import SentenceTransformer

        self.docs_dir = Path(docs_dir)
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.database = self.persist_dir / "vectors.sqlite3"
        self.scope = (collection, model_name, str(self.docs_dir.resolve()))
        self.model = SentenceTransformer(model_name, local_files_only=True)
        # Each operation owns its connection. MCP searches run on worker threads.
        with closing(sqlite3.connect(self.database)) as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS chunks (
                    collection TEXT, model TEXT, root TEXT, path TEXT,
                    position INTEGER, source TEXT, content TEXT, vector BLOB,
                    PRIMARY KEY (collection, model, root, path, position)
                ) WITHOUT ROWID
            """)
            empty = not db.execute(
                "SELECT 1 FROM chunks WHERE collection=? AND model=? AND root=? LIMIT 1",
                self.scope,
            ).fetchone()
        if empty:
            self.ingest()

    def _encode(self, texts):
        import numpy as np

        vectors = np.asarray(
            self.model.encode(texts, convert_to_numpy=True, show_progress_bar=False),
            dtype="<f4",
        )
        if vectors.ndim != 2 or len(vectors) != len(texts):
            raise ValueError("Unexpected embedding shape")
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if not np.isfinite(norms).all() or (norms == 0).any():
            raise ValueError("Invalid embedding norm")
        return vectors / norms

    @staticmethod
    def _chunks(
        path: Path,
        text: str,
        max_chars: int = 1400,
        overlap: int = 180,
    ) -> list[tuple[str, str]]:
        # Heading-aware paragraphs, then bounded windows to avoid giant chunks.
        blocks = [b.strip() for b in text.split("\n\n") if b.strip()]
        chunks: list[str] = []
        current = ""

        for block in blocks:
            if len(current) + len(block) + 2 <= max_chars:
                current = f"{current}\n\n{block}".strip()
            else:
                if current:
                    chunks.append(current)

                if len(block) > max_chars:
                    start = 0
                    while start < len(block):
                        chunks.append(block[start:start + max_chars])
                        start += max_chars - overlap
                    current = ""
                else:
                    current = block

        if current:
            chunks.append(current)

        return [(path.name, chunk) for chunk in chunks]

    def ingest(self, paths: Iterable[Path] | None = None) -> int:
        files = (
            list(paths)
            if paths is not None
            else sorted(
                [
                    *self.docs_dir.rglob("*.md"),
                    *self.docs_dir.rglob("*.txt"),
                    *self.docs_dir.rglob("*.pdf"),
                ]
            )
        )

        chunks = {}
        selected = {str(path.resolve()) for path in files}
        for path in files:
            if path.suffix.lower() == ".pdf":
                try:
                    from pypdf import PdfReader
                except ImportError as exc:
                    raise RuntimeError(
                        "PDF ingestion requires pypdf. Install project requirements."
                    ) from exc

                reader = PdfReader(str(path))
                text = "\n\n".join(
                    page.extract_text() or "" for page in reader.pages
                )
            else:
                text = path.read_text(encoding="utf-8")

            for index, (source, chunk) in enumerate(
                self._chunks(path, text)
            ):
                chunks[str(path.resolve()), index] = (source, chunk)

        with closing(sqlite3.connect(self.database, timeout=30)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            existing = {
                (path, pos): content
                for path, pos, content in db.execute(
                    "SELECT path, position, content FROM chunks "
                    "WHERE collection=? AND model=? AND root=?", self.scope
                )
            }
            changed = [key for key, (_, text) in chunks.items() if existing.get(key) != text]
            if changed:
                vectors = self._encode([chunks[key][1] for key in changed])
                db.executemany(
                    "INSERT OR REPLACE INTO chunks VALUES (?,?,?,?,?,?,?,?)",
                    [(*self.scope, *key, *chunks[key], vector.tobytes())
                     for key, vector in zip(changed, vectors, strict=True)],
                )
            # A partial refresh must leave unrelated documents intact.
            db.executemany(
                "DELETE FROM chunks WHERE collection=? AND model=? AND root=? "
                "AND path=? AND position=?",
                [(*self.scope, *key) for key in existing.keys() - chunks.keys()
                 if paths is None or key[0] in selected],
            )
        return len(chunks)

    def search(self, query: str, k: int = 4) -> list[dict]:
        import numpy as np

        if not query.strip() or k <= 0:
            return []
        with closing(sqlite3.connect(self.database)) as db:
            rows = db.execute(
                "SELECT source, content, vector FROM chunks "
                "WHERE collection=? AND model=? AND root=? ORDER BY path, position",
                self.scope,
            ).fetchall()
        if not rows:
            return []
        matrix = np.stack([np.frombuffer(row[2], dtype="<f4") for row in rows])
        # Both stored vectors and the query are unit length.
        scores = np.clip(matrix @ self._encode([query])[0], -1, 1)
        return [
            {"source": rows[i][0], "text": rows[i][1],
             "score": float(scores[i]), "distance": 1.0 - float(scores[i])}
            for i in np.argsort(-scores, kind="stable")[:k]
        ]
