"""
LocalBackend — the in-memory local index plus the lookups the retrieval
functions need. One instance per index directory; safe to share between threads
(numpy arrays are read-only, each thread gets its own SQLite connection).
"""
import sqlite3
import threading

import numpy as np

from utils.retrieval.local_index import check_fts5, load_local_index


class LocalBackend:
    """Open the read-only catalogue index shared by simulation workers.

    Args:
        index_dir: Directory containing items.db, vectors/text.npy and meta.json.

    Item records and normalized vectors are shared across workers. Each thread obtains
    its own SQLite connection through conn. SQLite must provide FTS5; invalid index
    assets or unavailable FTS5 raise an exception while the backend is opened."""

    def __init__(self, index_dir):
        check_fts5()                                   # BM25 queries need FTS5
        idx = load_local_index(index_dir)
        self.index_dir = index_dir
        self.meta = idx['meta']
        self.items = idx['items']                     # list of dicts, _source types, row_idx order
        self.vectors = idx['vectors']                 # float32, L2-normalised
        self.vectors64 = self.vectors.astype(np.float64)
        self.db_path = idx['db_path']
        self.n = len(self.items)
        self.col_itemid = self.meta['col_itemid']
        self.columns = [c['name'] for c in self.meta['columns']]
        self.item_ids = [it[self.col_itemid] for it in self.items]
        self.item_id_str = [str(i) for i in self.item_ids]
        self._local = threading.local()
        self._tokens = {}
        self._lock = threading.Lock()

    def conn(self):
        """Per-thread read-only SQLite connection."""
        con = getattr(self._local, 'con', None)
        if con is None:
            con = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True)
            self._local.con = con
        return con

    def has_column(self, name):
        """Return whether the stored catalogue contains the named field."""
        return name in self.columns

    def item_embedding(self, row):
        """Return the normalized embedding for a catalogue row as a Python list."""
        return self.vectors[row].tolist()

    def field_tokens(self, field, tokenize):
        """Per row, tokenize(text) of a text field, cached per (field, tokenize). None if the field is absent."""
        if field not in self.columns:
            return None
        key = (field, tokenize)
        with self._lock:
            if key not in self._tokens:
                self._tokens[key] = [tokenize(it[field]) if isinstance(it[field], str) else []
                                     for it in self.items]
            return self._tokens[key]


_LAZY_GUARD = threading.Lock()


def lazy(obj, name, build):
    """Cache a value on an object, computing it at most once across threads.

    Args:
        obj: Object with a writable __dict__, usually a LocalBackend.
        name: Cache key local to the object.
        build: Zero-argument factory called while holding the object's cache lock.

    Returns:
        The cached value. Factory exceptions propagate without caching a value."""
    with _LAZY_GUARD:
        lock = obj.__dict__.setdefault('_omnisim_lazy_lock', threading.RLock())
    with lock:
        cache = obj.__dict__.setdefault('_omnisim_lazy', {})
        if name not in cache:
            cache[name] = build()
        return cache[name]
