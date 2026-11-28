r"""
Build a boolean eligibility mask over the catalogue before nearest-neighbor selection.

Semantics:
  excluded_ids       must_not terms on the keyword id field → compare as str (H&M ids are int)
  tokens             category_tokens: lowercase \w+ words (replacement point R5; the verification
                     tools inject ES's standard analyzer here)
  exclude_genres     must_not match on col_category (text) → word-level OR: exclude the doc if
                     any token of the genre occurs in the category; a genre with no tokens excludes nothing
  require_any_genre  should[match_phrase], minimum_should_match 1 → the genre's token sequence
                     occurs contiguously in the category; a genre with no tokens matches nothing
  require_genre_groups  (hard_genre_semantics each): [[genre,...],...]; an item is kept when, for every
                     group, the token sequence of one of the group's genres occurs in its category (as
                     require_any_genre per group, the groups intersected).
  year_range         range gte/lte on release_year; null never matches; no release_year column → nothing matches
  attribute_filters   (hard constraints on other fields, utils.constraints): [(field, op, values)]; op 'in' / 'eq'
                     keeps an item whose field contains the token sequence of one of the values (as
                     require_any_genre), 'not_in' drops it; an absent field matches nothing (in / eq) or excludes
                     nothing (not_in).

`reasons` (optional list): build_mask appends (reason, value, column) when a filter on its own leaves no item for a
reason that repeats on every retrieval — year_range without a release_year column, or require_any_genre that no
item's category matches. Reporting only; the mask is the same with or without it.
"""
import re

import numpy as np

_WORD = re.compile(r'\w+')


def category_tokens(text):
    """Replacement point R5: lowercase word tokens (\\w+) of a category value or a genre."""
    return _WORD.findall(text.lower())


def _contains_seq(tokens, seq):
    m = len(seq)
    return any(tokens[i:i + m] == seq for i in range(len(tokens) - m + 1))


def build_mask(backend, config, excluded_ids=None, year_range=None,
               exclude_genres=None, require_any_genre=None, reasons=None, attribute_filters=None,
               numeric_ranges=None, require_genre_groups=None):
    mask = np.ones(backend.n, dtype=bool)
    col_category = config['col_category']

    if excluded_ids:
        excluded = {str(x) for x in excluded_ids}
        mask &= np.array([s not in excluded for s in backend.item_id_str], dtype=bool)

    if exclude_genres:
        doc_tokens = backend.field_tokens(col_category, category_tokens)
        if doc_tokens is not None:
            for genre in exclude_genres:
                g = set(category_tokens(str(genre)))
                if g:
                    mask &= np.array([not (g & set(t)) for t in doc_tokens], dtype=bool)

    if year_range:
        if backend.has_column('release_year'):
            lo, hi = year_range[0], year_range[1]
            mask &= np.array([v is not None and (lo is None or v >= lo) and (hi is None or v <= hi)
                              for v in (it['release_year'] for it in backend.items)], dtype=bool)
        else:
            mask[:] = False
            if reasons is not None:
                reasons.append(('year_range_without_column', tuple(year_range), 'release_year'))

    if require_any_genre:
        doc_tokens = backend.field_tokens(col_category, category_tokens)
        seqs = [s for s in (category_tokens(str(g)) for g in require_any_genre) if s]
        if doc_tokens is None or not seqs:
            mask[:] = False
            matched = False
        else:
            hit = np.array([any(_contains_seq(t, s) for s in seqs) for t in doc_tokens], dtype=bool)
            mask &= hit
            matched = bool(hit.any())
        if reasons is not None and not matched:
            reasons.append(('require_any_genre_no_match', list(require_any_genre), col_category))

    for group in require_genre_groups or ():
        doc_tokens = backend.field_tokens(col_category, category_tokens)
        seqs = [s for s in (category_tokens(str(g)) for g in group) if s]
        if doc_tokens is None or not seqs:
            mask[:] = False
            matched = False
        else:
            hit = np.array([any(_contains_seq(t, s) for s in seqs) for t in doc_tokens], dtype=bool)
            mask &= hit
            matched = bool(hit.any())
        if reasons is not None and not matched:
            reasons.append(('require_any_genre_no_match', list(group), col_category))

    # hard ranges on other numeric fields, [(field, lo, hi)] (None = open end); a missing value — or a
    # rating with fewer than min_votes votes (utils.ranges.value_of) — does not match
    for field, lo, hi in numeric_ranges or ():
        if not backend.has_column(field):
            mask[:] = False
            continue
        from utils.ranges import contains, value_of
        mask &= np.array([contains((lo, hi), value_of(it, field, config)) for it in backend.items], dtype=bool)

    for field, op, values in attribute_filters or ():
        doc_tokens = backend.field_tokens(field, category_tokens)
        seqs = [s for s in (category_tokens(str(v)) for v in values) if s]
        if op == 'not_in':
            if doc_tokens is not None and seqs:
                mask &= np.array([not any(_contains_seq(t, s) for s in seqs) for t in doc_tokens], dtype=bool)
        elif doc_tokens is None or not seqs:
            mask[:] = False
        else:
            mask &= np.array([any(_contains_seq(t, s) for s in seqs) for t in doc_tokens], dtype=bool)

    return mask
