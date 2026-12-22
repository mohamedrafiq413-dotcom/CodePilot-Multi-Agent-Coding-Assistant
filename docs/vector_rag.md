# Finding the right note with SQLite vectors

A question about a missing printer acknowledgement can match a note on duplicate submissions even when the wording differs. CodePilot embeds both the question and the document chunks with a cached Sentence Transformer.

The index stores normalized float32 vectors next to their text in .data/vectors/vectors.sqlite3. Collection, model name and document root separate independent corpora. A full refresh reuses unchanged chunks and removes obsolete rows within that scope.

At search time NumPy scores each stored vector by its dot product with the normalized question vector. This gives cosine similarity. A higher score ranks first. The score measures proximity in the embedding space and does not establish that the retrieved advice is correct.
