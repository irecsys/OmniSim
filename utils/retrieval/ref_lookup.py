"""Resolve reference titles to catalogue embedding vectors.

Each title is matched against the literal ``title`` column with RapidFuzz ratio
after default_process normalization. A score of at least SCORE_CUTOFF is required;
ties follow catalogue order. Missing matches and lookup errors are skipped. Returned
vectors preserve the order of matching input titles. Catalogues without a ``title``
column yield no reference vectors. These vectors can personalize retrieval without
changing the query text."""
from rapidfuzz import fuzz, process
from rapidfuzz import utils as rf_utils

TITLE_FIELD = 'title'          # Reference lookup uses the literal title column, independently of col_title.
SCORER = fuzz.ratio
SCORE_CUTOFF = 80


def _title_choices(backend):
    """{row: title} of the rows with a non-empty title, in row order. Cached on the backend instance
    (a module-level cache keyed by id(backend) could hand a new backend the titles of a collected one)."""
    with backend._lock:
        choices = getattr(backend, '_title_choices', None)
        if choices is None:
            choices = {r: it[TITLE_FIELD] for r, it in enumerate(backend.items)
                       if isinstance(it.get(TITLE_FIELD), str) and it[TITLE_FIELD]}
            backend._title_choices = choices
        return choices


def match_title(backend, title):
    """Replacement point R4: (row, score) of the best-matching title, or None below SCORE_CUTOFF."""
    m = process.extractOne(title, _title_choices(backend), scorer=SCORER,
                           processor=rf_utils.default_process, score_cutoff=SCORE_CUTOFF)
    return None if m is None else (m[2], m[1])


def lookup_reference_embeddings(backend, config, reference_titles, trace=None):
    """Local equivalent of simulator._lookup_reference_embeddings(es, config, reference_titles).

    trace: optional list, gets one {title, hit, item_id, score} per title (for the fixture replay).
    """
    embeddings = []
    for title in reference_titles:
        info = {'title': title, 'hit': False, 'item_id': None, 'score': None}
        try:
            if backend.has_column(TITLE_FIELD):
                m = match_title(backend, title)
                if m is not None:
                    row, score = m
                    emb = backend.item_embedding(row)
                    if emb:
                        embeddings.append(emb)
                        info.update(hit=True, item_id=backend.item_ids[row], score=score)
        except Exception:
            pass
        if trace is not None:
            trace.append(info)
    return embeddings
