"""Score retrieval candidates with SQLite FTS5 BM25.

The MATCH query is restricted to candidate row IDs; IDF and average length use
the complete table. Negating FTS5's score makes larger values better. Tokenization
uses the index tokenizer: unicode61 for word-based matching or trigram for
substring matching. With trigram, words shorter than three characters do not match.
The implementation uses FTS5 scoring semantics, not Lucene scoring semantics."""
from utils.retrieval.query_parse import to_fts5_query


def bm25_raw_scores(backend, config, query_text, rows):
    """Raw BM25 scores {item_id: score} for the candidate rows that match query_text."""
    field = config.get('bm25_details_field', 'bm25_details')
    if field != backend.meta['bm25']['field']:
        raise ValueError(f"bm25_details_field '{field}' is not the indexed BM25 field "
                         f"'{backend.meta['bm25']['field']}'")
    match = to_fts5_query(query_text)
    if match is None or not rows:
        return {}
    placeholders = ','.join('?' * len(rows))
    cur = backend.conn().execute(
        f'SELECT rowid, bm25(items_fts) FROM items_fts WHERE items_fts MATCH ? AND rowid IN ({placeholders})',
        [match] + [int(r) for r in rows])
    return {backend.item_ids[r]: -score for r, score in cur}
