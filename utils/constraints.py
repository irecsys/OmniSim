"""Extract, validate and accumulate dialogue-grounded search constraints.

Constraint(id, field, op, value, hard, source, turn, status, relaxed, label)
  field   a catalogue field: a range field (release_year, and the dataset's range_fields such as vote_average; op
          range, value [lo, hi] with None for an open end), the category field (op in / not_in), a field whose
          values the schema lists ('enum': at most schema_max_values non-numeric values; op in / not_in / eq) —
          these can be hard; any other field is soft only.
  label   range fields: the parser gives a label ("late 80s", "highly rated") or an explicit number phrase ("after
          2000"), never a computed range; utils.ranges turns it into [lo, hi] with one fixed table. An unknown label
          gives a soft constraint without a range (WARNING). Soft ranges are recorded only: they add no keyword.
  hard    a hard constraint is a filter (build_mask); a soft one only adds keywords to the query. A constraint is hard
          only when its turn uses an explicit restriction word (RESTRICTION: must, has to, only, no X, not X, …) or
          is the opening request ([request]); the parser is told so, and validate makes any other one soft.
  source  the act of the user turn it came from: request / answer / reject ('profile' is reserved: the parser
          never sees the profile, so no constraint has it).
  status  active / superseded (a later constraint on the same field and op replaced it) / relaxed / retracted.

parse_search_request: one parser invocation per retrieval round, given the user's request / answer / reject turns,
the active constraints and the field schema — never the target item. It returns positive keywords for the query
and the constraint operations implied by the turns not parsed yet. Invalid output falls back (llm_calls.fallback)
to no new constraint and no keyword; the turns are parsed again next round.
"""
import json
import logging
import re
from dataclasses import asdict, dataclass, replace

from utils import llm_calls, ranges
from utils.dialogue import user_turns

logger = logging.getLogger(__name__)

SITE = 'parse_search_request'
PARSE_ACTS = ('request', 'answer', 'reject')
HARD_FIELD_OPS = {'range'}            # release_year
CATEGORY_OPS = {'in', 'not_in'}
SOFT_OPS = {'in', 'not_in', 'eq', 'range'}
PROMPT_MARKER = 'You turn what a user said into search constraints'
SCHEMA_MAX_VALUES = 50                 # default of schema_max_values: more values are not listed (the field is soft)
RESTRICTION = re.compile(r"\b(must|has to|have to|had to|need(?:s)? (?:it )?to|only|no|not|never|nothing|none|"
                         r"without|exclude|excluding|avoid)\b|n't\b", re.I)


@dataclass
class Constraint:
    """One requirement extracted from a user turn.

    Attributes:
        id: Identifier within the conversation's constraint set.
        field: Catalogue field to filter or describe.
        op: Comparison operation, such as in, not_in, eq or range.
        value: Values or interval bounds required by the operation.
        hard: Whether this requirement filters retrieval candidates.
        source: User dialogue act that supplied the requirement.
        turn: Source turn number for attribution.
        status: Lifecycle state, including active, superseded and relaxed.
        relaxed: Whether retrieval has weakened the requirement.
        label: User-facing range label, when present.
    """
    id: int
    field: str
    op: str
    value: object
    hard: bool
    source: str
    turn: int
    status: str = 'active'
    relaxed: bool = False             # made soft (or widened) by relax
    label: str = None                 # range fields: what the parser said ("late 80s"), turned into value


class ConstraintSet:
    """The constraints of one conversation, accumulated round by round."""

    def __init__(self):
        self.items = []
        self.parsed_turns = 0          # user turns (request / answer / reject) already parsed
        self.reference_titles = []
        self._next = 1

    def active(self):
        return [c for c in self.items if c.status == 'active']

    def add(self, field, op, value, hard, source, turn, label=None):
        """Add one constraint; an active one on the same field and op (or the opposite op on the category field
        with an overlapping value) is superseded: the later statement wins."""
        for c in self.active():
            same = c.field == field and c.op == op and (op == 'range' or c.value == value)
            opposite = (c.field == field and {c.op, op} == {'in', 'not_in'}
                        and set(_as_list(c.value)) & set(_as_list(value)))
            if same or opposite:
                c.status = 'superseded'
        c = Constraint(self._next, field, op, value, bool(hard), source, turn, label=label)
        self._next += 1
        self.items.append(c)
        return c

    def apply(self, ops):
        """ops: validated {'add': [...], 'modify': [...], 'retract': [...]}.  executes add only; modify and
        retract are the reserved interface and are logged and ignored."""
        for kind in ('modify', 'retract'):
            if ops.get(kind):
                logger.info(f"constraints: {kind} {ops[kind]} not executed (interface reserved for v2.3)")
        return [self.add(**a) for a in ops.get('add', [])]

    def hard_filters(self, category_field, genre_semantics='union'):
        """The build_mask arguments of the active hard constraints: year_range, numeric_ranges (the other range
        fields: [(field, lo, hi)], the latest per field), require_any_genre / exclude_genres (the category field) and
        attribute_filters (any other field, e.g. the opening field or a language).
        genre_semantics (hard_genre_semantics): 'union' (default generation) puts the values of every hard "in"
        constraint on the category field into require_any_genre (any of them); 'each' gives require_genre_groups
        instead, one group per constraint (each constraint met; within a constraint any value)."""
        ranges = [c for c in self.active() if c.hard and c.op == 'range' and c.value is not None]
        years = [c for c in ranges if c.field == 'release_year']
        numeric = {}
        for c in ranges:
            if c.field != 'release_year':
                numeric[c.field] = (c.field, c.value[0], c.value[1])
        require = sorted({v for c in self.active() if c.hard and c.field == category_field and c.op == 'in'
                          for v in _as_list(c.value)})
        exclude = sorted({v for c in self.active() if c.hard and c.field == category_field and c.op == 'not_in'
                          for v in _as_list(c.value)})
        out = {}
        attrs = [(c.field, 'in' if c.op == 'eq' else c.op, sorted({str(v) for v in _as_list(c.value)}))
                 for c in self.active() if c.hard and c.op != 'range' and c.field not in ('release_year', category_field)]
        if years:
            out['year_range'] = tuple(years[-1].value)
        if numeric:
            out['numeric_ranges'] = sorted(numeric.values())
        if require and genre_semantics == 'each':
            groups = []
            for c in self.active():
                if c.hard and c.field == category_field and c.op == 'in':
                    g = sorted({v for v in _as_list(c.value)})
                    if g and g not in groups:
                        groups.append(g)
            out['require_genre_groups'] = groups
        elif require:
            out['require_any_genre'] = require
        if exclude:
            out['exclude_genres'] = exclude
        if attrs:
            out['attribute_filters'] = attrs
        return out

    def soft_keywords(self):
        """Query keywords from the active soft constraints with a positive op. Soft ranges are recorded only
       : a keyword such as "1985-1989" does almost nothing for BM25 or the embedding."""
        words = []
        for c in self.active():
            if not c.hard and c.op in ('in', 'eq'):
                words += [str(v) for v in _as_list(c.value)]
        return words

    def as_prompt(self):
        return [{k: v for k, v in asdict(c).items() if k != 'status'} for c in self.active()]


def _as_list(value):
    return list(value) if isinstance(value, (list, tuple, set)) else [value]


def field_schema(backend, config):
    """The fields the parser may constrain: release_year (hard, a year range) when the index has it, the category
    field (hard, values from the catalogue), and the configured item attributes present in the index (soft)."""
    cat = config['col_category']
    schema = {}
    if backend is None:                    # no index (some unit tests): nothing to constrain
        return schema
    fields = ranges.range_fields(config)
    if backend.has_column('release_year'):
        years = [it['release_year'] for it in backend.items if isinstance(it.get('release_year'), (int, float))]
        spec = fields.get('release_year', {})
        schema['release_year'] = {'type': 'year range', 'hard': spec.get('hard', True),
                                  'span': [int(min(years)), int(max(years))] if years else None,
                                  'labels': ranges.labels('release_year', spec), '_range': spec}
    for field, spec in fields.items():
        if field != 'release_year' and backend.has_column(field):
            vals = [v for v in (ranges.value_of(it, field, config) for it in backend.items) if v is not None]
            schema[field] = {'type': 'number range', 'hard': spec['hard'],
                             'span': [min(vals), max(vals)] if vals else None, 'labels': ranges.labels(field, spec),
                             '_range': spec}
    if backend.has_column(cat):
        values = sorted({v.strip() for it in backend.items if isinstance(it.get(cat), str)
                         for v in it[cat].replace('|', ',').split(',') if v.strip()})
        schema[cat] = {'type': 'category', 'hard': True, 'values': values}
    limit = int(config.get('schema_max_values') or SCHEMA_MAX_VALUES)
    for key in (config.get('item_attributes') or {}):
        if key not in schema and key != 'release_year' and backend.has_column(key):
            schema[key] = _attribute_spec(backend, key, limit)
    return schema


def _attribute_spec(backend, key, limit):
    """An item attribute in the schema: 'enum' (hard allowed, values listed) when it has text values only and at
    most `limit` distinct ones (e.g. original_language); otherwise 'text' (soft only: numbers, booleans, free text,
    or too many values — H&M's 348 categories are the category field)."""
    raw = [it.get(key) for it in backend.items if it.get(key) is not None]
    if not raw or not all(isinstance(v, str) for v in raw):
        return {'type': 'text', 'hard': False}
    values = sorted({v.strip() for v in raw for v in v.replace('|', ',').split(',') if v.strip()})
    if len(values) > limit or all(re.fullmatch(r'[\d.\s$%-]+', v) for v in values):
        return {'type': 'text', 'hard': False}
    return {'type': 'enum', 'hard': True, 'values': values}


def schema_rows(schema):
    """The field schema as rows for the log and the run summary: field, type, hard, number of listed values (None
    when the field lists none)."""
    return [{'field': name, 'type': spec['type'], 'hard': bool(spec['hard']),
             'values': len(spec['values']) if 'values' in spec else None} for name, spec in schema.items()]


def public_schema(schema):
    """The field schema as the parser sees it: without the keys starting with '_' (the range spec)."""
    return {name: {k: v for k, v in spec.items() if not str(k).startswith('_')} for name, spec in schema.items()}


def _prompt(turns, cset, schema, first_new):
    lines = [f"{i}. [{m.get('act', 'answer')}] {m['content']}" for i, m in enumerate(turns)]
    return (
        f"{PROMPT_MARKER}. Read the user's turns of a recommendation dialogue and return JSON only.\n\n"
        f"User turns (index. [act] text):\n" + "\n".join(lines) + "\n\n"
        f"Constraints already active (do not repeat them):\n{json.dumps(cset.as_prompt())}\n\n"
        f"Fields you may constrain:\n{json.dumps(public_schema(schema))}\n\n"
        f"Return an object with:\n"
        f'- "keywords": 5-15 positive search keywords (item type, style, themes, era) taken from ALL turns. From a '
        f"[reject] turn take only what the user wants instead; never put what they reject into keywords.\n"
        f'- "add": new constraints stated in turns {first_new} and later only; each '
        f'{{"field", "op", "value", "hard", "turn"}}. A field of type "year range" or "number range" (release_year, '
        f'a rating): op "range" and, instead of "value", "label": the user\'s words for the period or level as a short '
        f'label, e.g. "80s", "late 80s", "early 1990s", "recent", "old", "highly rated", "well rated", "low rated", '
        f'or an explicit number phrase such as "between 1990 and 1995", "after 2000", "around 1990", "at least 7"; '
        f'never compute a range yourself. Category: op "in" or '
        f'"not_in", value a list of category values from the schema. A field that lists "values": op "in", "not_in" '
        f'or "eq", value from those values (e.g. a language "English" may be "en"). Other fields: op "in", "not_in" or '
        f'"eq", hard false.\n'
        f'  "hard" rules. "hard": true ONLY when the turn uses an explicit restriction word: "must", "has to", "only", '
        f'"no X", "not X" (e.g. "It has to be in English": language hard; "No horror, please": category not_in, '
        f'hard). Everything else is hard false: a preference ("preferably", "ideally", "maybe", "I\'d like", '
        f'"something like", "hoping for"), a mood or atmosphere ("melancholic", "moody", "a rainy vibe"), and a '
        f'taste for an era or a language said without a restriction word ("Something from the late \'80s, '
        f'preferably in English": the years and the language are both hard false). Mood and atmosphere words go into '
        f'"keywords" only, never into "add" ("Maybe something more melancholic": keywords only). What a [reject] turn '
        f'says about the shown item ("not the horror I asked for", "too dark") is hard false. A category named in '
        f'the [request] turn (the opening request) is hard.\n'
        f'- "reference_titles": titles the user explicitly compares to ("like X"), else [].\n'
        f'- "modify": [], "retract": [] (reserved).\n'
        f"Use only fields from the schema. Do not guess anything the user did not say."
    )


def _range_value(field, label, value, spec, hard):
    """(value, label, hard) of a range constraint. A label is converted with utils.ranges (the fixed table, or an
    explicit number phrase); an explicit [lo, hi] (numbers or None) is taken as it is; a single number is read as
    a number phrase. Unknown label: (None, label, False) and a WARNING; nothing usable: (None, None, hard)."""
    if label is None and isinstance(value, (int, float, str)) and not isinstance(value, bool):
        label = str(value)
    if label is not None and str(label).strip():
        r = ranges.to_range(field, label, spec.get('span'), spec.get('_range'))
        if r is None:
            logger.warning(f"constraints: unknown {field} label {str(label)!r}; kept as a soft constraint without "
                           f"a range")
            llm_calls.note_range(field, 'unknown')
            return None, str(label), False
        llm_calls.note_range(field, r[2])
        return [_num(field, r[0]), _num(field, r[1])], str(label), hard
    if isinstance(value, (list, tuple)) and len(value) == 2:
        try:
            lo, hi = (None if v is None else float(v) for v in value)
        except (TypeError, ValueError):
            return None, None, hard
        if lo is None and hi is None:
            return None, None, hard
        if lo is not None and hi is not None and lo > hi:
            lo, hi = hi, lo
        llm_calls.note_range(field, 'number')
        return [_num(field, lo), _num(field, hi)], None, hard
    return None, None, hard


def _num(field, v):
    if v is None:
        return None
    return int(round(v)) if ranges.is_year(field) else round(float(v), 2)


def validate(raw, turns, schema, first_new, negatives=(), reject_hard=()):
    """The parser's JSON → (keywords, ops, reference_titles). Raises ValueError when it is not usable at all;
    single invalid constraints are dropped, and constraints the dataset cannot filter on are made soft. A keyword
    equal (ignoring case) to a value of a negative constraint — one of this output's not_in constraints, or of
    `negatives` (the values of the active ones) — is dropped: what the user excludes never enters the query.
    reject_hard (reject_hard_constraints): from a rejection turn, a not_in on the category field
    ('category_not_in') and a release_year range with a value ('release_year') are hard whatever the parser said
    (the field's own spec['hard'] still applies); relax softens them first (step 1).  no extra hard constraints."""
    from utils.json_reply import first_json
    # 11-03 D1: the first JSON object of the reply; text after it (Cohere: an explanation) is ignored and counted
    data, trailing = first_json(raw, '{')
    if trailing:
        llm_calls.note_cleanup('parse_trailing_text', 'parse_search_request')
    if not isinstance(data, dict):
        raise ValueError('parser output is not a JSON object')
    keywords = [str(k).strip() for k in data.get('keywords') or [] if str(k).strip()]
    titles = [str(t).strip() for t in data.get('reference_titles') or [] if str(t).strip()]
    adds = []
    for a in data.get('add') or []:
        if not isinstance(a, dict):
            continue
        field, op, value = a.get('field'), a.get('op'), a.get('value')
        try:
            turn = int(a.get('turn'))
        except (TypeError, ValueError):
            continue
        if field not in schema or not (first_new <= turn < len(turns)):
            continue
        act = turns[turn].get('act', 'answer')
        spec = schema[field]
        hard = bool(a.get('hard')) and spec['hard']
        if hard and act != 'request' and not RESTRICTION.search(turns[turn].get('content') or ''):
            hard = False                   # no restriction word in the turn: a preference, never a filter
        label = None
        if spec['type'] in ('year range', 'number range'):
            if op != 'range':
                continue
            value, label, hard = _range_value(field, a.get('label'), value, spec, hard)
            if value is None and label is None:
                continue
        elif spec['type'] == 'category':
            if op not in CATEGORY_OPS:
                continue
            by_lower = {v.lower(): v for v in spec['values']}
            value = sorted({by_lower[str(v).strip().lower()] for v in _as_list(value)
                            if str(v).strip().lower() in by_lower})
            if not value:
                continue
        elif spec['type'] == 'enum':
            if op not in SOFT_OPS - {'range'}:
                continue
            by_lower = {v.lower(): v for v in spec['values']}
            mapped = sorted({by_lower[str(v).strip().lower()] for v in _as_list(value)
                             if str(v).strip().lower() in by_lower})
            if mapped:
                value = mapped
            else:                          # not a catalogue value: only a keyword
                value, hard = [str(v).strip() for v in _as_list(value) if str(v).strip()], False
                if not value:
                    continue
        else:
            if op not in SOFT_OPS:
                continue
            hard = False
        if act == 'reject' and reject_hard and (
                ('category_not_in' in reject_hard and spec['type'] == 'category' and op == 'not_in')
                or ('release_year' in reject_hard and field == 'release_year' and value is not None)):
            hard = bool(spec['hard'])
        adds.append({'field': field, 'op': op, 'value': value, 'hard': hard, 'source': act, 'turn': turn,
                     'label': label})
    excluded = {str(v).strip().lower() for v in negatives}
    excluded |= {str(v).strip().lower() for a in adds if a['op'] == 'not_in' for v in _as_list(a['value'])}
    keywords = [k for k in keywords if k.lower() not in excluded]
    return keywords, {'add': adds, 'modify': data.get('modify') or [], 'retract': data.get('retract') or []}, titles


def parse_search_request(config, client_chat, chat_history, cset, schema):
    """One parser call for this round. Updates cset (new constraints, parsed_turns, reference titles) and returns
    the positive keywords ([] on fallback)."""
    turns = user_turns(chat_history, PARSE_ACTS)
    first_new = cset.parsed_turns
    try:
        response = llm_calls.chat(client_chat, SITE,
            model=config['chat_model'],
            messages=[{"role": "user", "content": _prompt(turns, cset, schema, first_new)}],
            temperature=0,
            max_tokens=400,
            seed=int(config.get('seed') or 0),
        )
        negatives = [v for c in cset.active() if c.op == 'not_in' for v in _as_list(c.value)]
        keywords, ops, titles = validate(response.choices[0].message.content, turns, schema, first_new, negatives,
                                         config.get('reject_hard_constraints') or ())
    except Exception as e:
        return llm_calls.fallback(SITE, e, [], config)
    cset.apply(ops)
    cset.parsed_turns = len(turns)
    if titles:
        cset.reference_titles = titles
    return keywords


# ── relaxation (design §5): in the simulator layer, never inside search_items_local ──────────────────────────

YEAR_STEP, YEAR_WIDENINGS = 3, 2         # release_year's default (utils.ranges.range_fields)


def relax(cset, backend, config, excluded_ids):
    """When the active hard constraints, together with excluded_ids (the user's rated items and the items already
    rejected), leave no item, loosen them until some item is left:
      1 hard constraints from a rejection become soft (oldest first)
      2 hard ranges (release_year first, then the other range fields) widen by their field's step on each
        bounded side (range_fields: release_year 3 years, vote_average 0.5), `widenings` times (2), then become soft
      3 positive category constraints ("in", on the category field or the opening_field) become soft, oldest first
      4 any other hard constraint becomes soft, oldest first (so the latest statement is loosened last)
    Returns the steps taken as (type, constraint id) ([] when nothing was empty). Counts combined_empty (once per
    conversation as a WARNING) and the steps (llm_calls.note_relaxation).
    relax_min_candidates (1 = default): loosen while fewer than this many items are left (none left still
    counts combined_empty; 1 to N-1 left counts rc2_checks.relax.below_min). With an optional generation retrieval switch on
    (rc2_retrieval_on), the number of items the hard filters leave after any relaxation is counted per retrieval in
    rc2_checks.filter_sizes (0 / 1-9 / 10-29 / >=30)."""
    if backend is None:
        return []
    from utils.retrieval.filters import build_mask
    cat = config['col_category']
    semantics = config.get('hard_genre_semantics', 'union')
    min_n = int(config.get('relax_min_candidates', 1) or 1)

    def left():
        """Items the active hard filters leave with excluded_ids; None without hard filters."""
        filters = cset.hard_filters(cat, semantics)
        return int(build_mask(backend, config, excluded_ids=excluded_ids, **filters).sum()) if filters else None

    def empty():
        n = left()
        return n is not None and n < min_n

    def note_size():
        if rc2_retrieval_on(config):
            n = left()
            if n is None:
                n = int(build_mask(backend, config, excluded_ids=excluded_ids).sum())
            llm_calls.note_rc2('filter_sizes', '0' if n == 0 else '1-9' if n < 10 else '10-29' if n < 30 else '>=30')

    first = left()
    if first is None or first >= min_n:
        note_size()
        return []
    if first == 0:
        llm_calls.note_empty_filter('combined_empty', cset.hard_filters(cat, semantics), None, config.get('dataset'))
    else:
        llm_calls.note_rc2('relax', 'below_min')
    steps = []

    def soften(c, kind):
        c.hard, c.relaxed = False, True
        steps.append((kind, c.id))
        return not empty()

    def hard(pred):
        return [c for c in cset.active() if c.hard and pred(c)]

    done = False
    for c in hard(lambda c: c.source == 'reject'):
        if soften(c, 'reject_to_soft'):
            done = True
            break
    if not done:
        fields = ranges.range_fields(config)
        fields.setdefault('release_year', {'step': YEAR_STEP, 'widenings': YEAR_WIDENINGS})
        widen = [c for c in hard(lambda c: c.op == 'range' and c.value is not None and c.field in fields)]
        widen.sort(key=lambda c: c.field != 'release_year')            # years first, then the other fields
        for c in widen:
            spec = fields[c.field]
            kind = 'year' if c.field == 'release_year' else 'range'
            for _ in range(spec['widenings']):
                lo, hi = c.value
                c.value = [None if lo is None else _num(c.field, lo - spec['step']),
                           None if hi is None else _num(c.field, hi + spec['step'])]
                c.relaxed = True
                steps.append((f'{kind}_widened', c.id))
                if not empty():
                    done = True
                    break
            if done or soften(c, f'{kind}_to_soft'):
                done = True
                break
    if not done:
        for c in hard(lambda c: c.field in (cat, config.get('opening_field')) and c.op == 'in'):
            if soften(c, 'category_in_to_soft'):
                done = True
                break
    if not done:
        for c in hard(lambda c: True):
            if soften(c, 'other_to_soft'):
                break
    llm_calls.note_relaxation([kind for kind, _ in steps])
    logger.info(f"constraints relaxed: {steps}; active now {cset.as_prompt()}")
    note_size()
    return steps


def rc2_retrieval_on(config):
    """Whether one of the optional generation retrieval switches (plan 2.2-2.4) differs from its default (= default generation)."""
    return (config.get('hard_genre_semantics', 'union') != 'union' or bool(config.get('reject_hard_constraints'))
            or int(config.get('relax_min_candidates', 1) or 1) != 1)


def relaxed_count(steps):
    """How many distinct constraints one relaxation touched (for the notice's singular / plural)."""
    return len({cid for _, cid in steps})


SOFT_FILTER_OPS = ('range', 'eq', 'in')


def soft_filter_min_candidates(config):
    """soft_filter_min_candidates (optional generation structure variant GS3):
    0 (the default) = off: soft constraints only add query keywords, when the option is disabled. N >= 1: the recommendation retrieval
    also filters by the user's positive soft constraints (soft_filters) while at least N items are left. An integer
    >= 0; anything else is a config error."""
    value = config.get('soft_filter_min_candidates', 0)
    if value is None:
        return 0
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f'soft_filter_min_candidates must be an integer >= 0 (0 = off), got {value!r}')
    return value


def soft_filter_fields(config):
    """soft_filter_fields (GS3): the fields whose soft constraints soft_filters may take, a list of field names; None
    (the default) = every field the schema allows to be hard. Anything else is a config error."""
    value = config.get('soft_filter_fields')
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or not all(isinstance(v, str) and v for v in value):
        raise ValueError(f'soft_filter_fields must be a list of field names or null, got {value!r}')
    return list(value)


def soft_filters(cset, backend, config, schema, excluded_ids, min_n):
    """GS3 (soft_filter_min_candidates = min_n >= 1): the build_mask arguments of the active hard constraints plus the
    user's positive soft constraints, so that the candidates meet what the user has said (years, rating, country,
    language, genre said without a restriction word are soft: the parser makes them hard only with "must", "only",
   ...). Taken are the active soft constraints with op range (with a value) / eq / in on a field the schema allows
    to be hard, not loosened by relax. While the filters with excluded_ids leave fewer than min_n items, the oldest
    taken constraint is dropped (the latest statement is kept longest); none left: the hard filters alone.
    soft_filter_fields (a list of fields, or None = every field the schema allows to be hard) limits the fields. Only the
    user's own statements are used, never the target (paper Eq. 2); the constraints themselves are not changed.
    Counted in rc2_checks.soft_filter: used (some soft constraint filters), dropped (constraints dropped for size),
    none (no soft constraint to take)."""
    from utils.retrieval.filters import build_mask
    cat = config['col_category']
    semantics = config.get('hard_genre_semantics', 'union')
    fields = soft_filter_fields(config)
    taken = [c for c in cset.active()
             if not c.hard and not c.relaxed and c.op in SOFT_FILTER_OPS and c.value not in (None, [], '')
             and ((schema or {}).get(c.field) or {}).get('hard') and (fields is None or c.field in fields)]
    if not taken:
        llm_calls.note_rc2('soft_filter', 'none')
        return cset.hard_filters(cat, semantics)
    dropped = 0
    while taken:
        ids = {c.id for c in taken}
        trial = ConstraintSet()
        trial.items = [replace(c, hard=True) if c.id in ids else c for c in cset.items]
        filters = trial.hard_filters(cat, semantics)
        if int(build_mask(backend, config, excluded_ids=excluded_ids, **filters).sum()) >= min_n:
            llm_calls.note_rc2('soft_filter', 'used')
            if dropped:
                llm_calls.note_rc2('soft_filter', 'dropped', n=dropped)
            logger.info(f"soft filters: {[(c.field, c.op, c.value) for c in taken]} (dropped {dropped})")
            return filters
        taken.pop(0)
        dropped += 1
    llm_calls.note_rc2('soft_filter', 'dropped', n=dropped)
    return cset.hard_filters(cat, semantics)
