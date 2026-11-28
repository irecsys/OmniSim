"""Compare stated user requirements with a catalogue item for explanation and reranking.

match(constraints, item, config) compares each active constraint the parser took from the dialogue
(utils.constraints.ConstraintSet.active: soft and hard alike) with the item's catalogue values and sorts it into
met / unmet / unchecked. It reads only the dialogue's constraints and the catalogue — never the target (paper
Eq. 2) — and calls no LLM.

Fields compared:
- the category field (op in / not_in): the item's category text holds a value as a word sequence (the tokens of
  utils.retrieval.filters.category_tokens, as build_mask);
- a range field (release_year and the dataset's range_fields; op range with a value): utils.ranges.value_of (a
  rating with fewer than min_votes counts as missing) inside the range;
- the fields of constraint_match_fields (dataset config, e.g. original_language, production_countries, adult; op
  in / eq / not_in): the same word-sequence test, a value also matching through `value_aliases[field][value]`
  ("United States of America": [US, USA,...]) and `value_names[field][value]` ("en": English).
Anything else (other fields, a range without a value, a missing item value) is unchecked.
"""
import math

from utils import ranges
from utils.retrieval.filters import _contains_seq, category_tokens


def _as_list(value):
    return list(value) if isinstance(value, (list, tuple, set)) else [value]


def _missing(v):
    return v is None or (isinstance(v, float) and math.isnan(v)) or str(v).strip() in ('', 'nan', 'NaN', 'None')


def _forms(config, field, value):
    """The words that stand for `value` of `field`: itself, its aliases and its display name; also the code whose
    display name or alias it is (the parser may give "English" for original_language "en")."""
    aliases = ((config.get('value_aliases') or {}).get(field) or {})
    names = ((config.get('value_names') or {}).get(field) or {})
    forms = {str(value)}
    forms |= {str(a) for a in _as_list(aliases.get(value) or [])}
    if value in names:
        forms.add(str(names[value]))
    low = str(value).lower()
    for code, name in names.items():
        if str(name).lower() == low:
            forms.add(str(code))
    for canon, alts in aliases.items():
        if low in {str(a).lower() for a in _as_list(alts)}:
            forms.add(str(canon))
    return forms


def _has(config, field, text, value):
    tokens = category_tokens(str(text))
    return any(_contains_seq(tokens, seq) for seq in (category_tokens(f) for f in _forms(config, field, value)) if seq)


def checked_fields(config):
    """The fields match can check: the category field, the range fields and constraint_match_fields."""
    fields = {config.get('col_category'), 'release_year'} | set(ranges.range_fields(config))
    return fields | set(config.get('constraint_match_fields') or [])


def check(constraint, item, config):
    """True (met), False (unmet) or None (unchecked) for one constraint and one item (a dict or a pandas row)."""
    field, op, value = constraint.field, constraint.op, constraint.value
    if op == 'range':
        if value is None or not (field == 'release_year' or field in ranges.range_fields(config)):
            return None
        v = ranges.value_of(item, field, config)
        return None if v is None else ranges.contains(tuple(value), v)
    if field != config.get('col_category') and field not in (config.get('constraint_match_fields') or []):
        return None
    text = item.get(field)
    if _missing(text) or op not in ('in', 'eq', 'not_in'):
        return None
    hits = [_has(config, field, text, v) for v in _as_list(value)]
    if op == 'eq' and field == config.get('col_category'):
        return all(hits)                   # the category field holds every value
    return (not any(hits)) if op == 'not_in' else any(hits)


def check_with_codes(constraint, item, config):
    """check, and for a field of constraint_match_code_fields (optional generation rec_requirements_rerank, 11-13; dataset config,
    e.g. spoken_languages: original_language) also the constraints on that field (op in / eq / not_in): a value is
    held when the item's code field equals one of the value's forms under the code field (its code, its display name
    in value_names) or the item's own text holds one of them as a word sequence. Both item values missing:
    unchecked. Only the rerank uses it; match and the reason's requirements are unchanged."""
    codes = config.get('constraint_match_code_fields') or {}
    field = constraint.field
    if field not in codes:
        return check(constraint, item, config)
    code_field = codes[field]
    text, code = item.get(field), item.get(code_field)
    if (_missing(text) and _missing(code)) or constraint.op not in ('in', 'eq', 'not_in'):
        return None
    hits = []
    for v in _as_list(constraint.value):
        forms = _forms(config, code_field, v)
        held = not _missing(code) and str(code).lower() in {f.lower() for f in forms}
        if not held and not _missing(text):
            tokens = category_tokens(str(text))
            held = any(_contains_seq(tokens, seq) for seq in (category_tokens(f) for f in forms) if seq)
        hits.append(held)
    return (not any(hits)) if constraint.op == 'not_in' else any(hits)


def violations(constraints, item, config):
    """The number of constraints the item does not meet (check_with_codes False; unchecked counts as met)."""
    return sum(1 for c in constraints if check_with_codes(c, item, config) is False)


def _entry(constraint, item, config):
    field = constraint.field
    actual = ranges.value_of(item, field, config) if constraint.op == 'range' else item.get(field)
    if isinstance(actual, float) and actual.is_integer() and ranges.is_year(field):
        actual = int(actual)
    return {'id': constraint.id, 'field': field, 'op': constraint.op, 'value': constraint.value,
            'label': constraint.label, 'hard': constraint.hard, 'source': constraint.source,
            'actual': None if _missing(actual) else actual}


def match(constraints, item, config):
    """{'met': [...], 'unmet': [...], 'unchecked': [...]}: one entry per constraint (id, field, op, value, label,
    hard, source and the item's actual value), in the order given."""
    out = {'met': [], 'unmet': [], 'unchecked': []}
    for c in constraints:
        ok = check(c, item, config)
        out['unchecked' if ok is None else 'met' if ok else 'unmet'].append(_entry(c, item, config))
    return out


def describe(entry, config):
    """A short English phrase for a met / unmet entry, for the recommender's prompt: what the user asked for (the
    parser's label, else the value) and the item's value, e.g. "late 80s (it is from 1987)", "not Horror"."""
    field, op, value = entry['field'], entry['op'], entry['value']
    names = ((config.get('value_names') or {}).get(field) or {})
    said = entry.get('label') or ', '.join(str(names.get(v, v)) for v in _as_list(value))
    if op == 'not_in':
        said = f'not {said}'
    actual = entry.get('actual')
    if actual is None:
        return said
    shown = names.get(actual, actual) if not isinstance(actual, (int, float)) else actual
    if field == 'release_year':
        return f'{said} (it is from {shown})'
    return f'{said} (it has: {shown})'
