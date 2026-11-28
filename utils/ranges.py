"""
Numeric and year fields as configured intervals and user-facing labels.

A range constraint's value is [lo, hi], both ends inclusive; None is an open end ([1985, None] = 1985 or later).
The parser never computes a range from a vague phrase: it gives a label ("late 80s", "recent", "highly rated"),
and `to_range` turns it into an interval with the field's table from the dataset config. Explicit numbers
("between 1990 and 1995", "after 2000", "at least 7") are parsed here too. A label that is neither in the table nor a number
phrase gives None: the caller keeps the constraint soft and logs a WARNING.

The same table gives the user side its labels (`label_for`): the simulated user says "late 1980s" or
"well rated" instead of the target's exact year or rating, and every label it is given converts to an interval that
holds the target's value.

Fields: `range_fields` in the dataset config, {field: spec} (default release_year only, with no labels but decades
and numbers). every number that depends on the data is in the spec; the code keeps only the conversion.
  step, widenings  the relaxation steps (utils.constraints.relax): each side widens by `step`, `widenings` times
                   (default 2), then the constraint becomes soft
  hard             false makes the field's ranges soft whatever the user says (default true)
  release_year     (the year field) old_before: "old" / "classic" means before this year; recent_years: "recent"
                   means the last n years of the catalogue. Without them those labels are unknown (soft + WARNING)
  labels           a rating-like field: {band: [lo, hi]} (null = open end), in order; the parser may use the band
                   names (and the synonyms in RATING_SYNONYMS), and the user side gets the first band that holds the
                   value (label_for)
  scale            [lo, hi] of the field: explicit numbers outside it are not read as values; "7/10" uses hi
  min_votes, count_field  a value whose count_field (e.g. vote_count) is below min_votes is missing: it does not
                   satisfy a hard range, and the user side gets no label for it. Without both: no count check
"""
import math
import re

from utils.llm_calls import ConfigError

DEFAULT_RANGE_FIELDS = {'release_year': {'step': 3, 'widenings': 2}}
YEAR_FIELD = 'release_year'             # the year field (the year_range filter of utils.retrieval.filters)

_DECADE_WORDS = {'twenties': 20, 'thirties': 30, 'forties': 40, 'fifties': 50, 'sixties': 60, 'seventies': 70,
                 'eighties': 80, 'nineties': 90}
_PART = {'early': (0, 3), 'mid': (4, 6), 'late': (7, 9), None: (0, 9)}
_NUM = r'(\d+(?:\.\d+)?)'

# other words for a band (English); a synonym counts only when its band is in the field's `labels`
RATING_SYNONYMS = {
    'high rating': 'highly rated', 'top rated': 'highly rated', 'critically acclaimed': 'highly rated',
    'well reviewed': 'highly rated',
    'good rating': 'well rated', 'good ratings': 'well rated', 'decent rating': 'well rated',
    'mid rated': 'average rating', 'mediocre': 'average rating',
    'badly rated': 'low rated', 'poorly rated': 'low rated', 'bad reviews': 'low rated',
}
YEAR_WORD_LABELS = {'recent': 'recent', 'new': 'recent', 'newer': 'recent', 'modern': 'recent',
                    'recent years': 'recent', 'old': 'old', 'older': 'old', 'classic': 'old', 'vintage': 'old'}


def _pair(value, what):
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ConfigError(f"Config error: range_fields {what} must be [lo, hi], got {value!r}. Please reconfigure.")
    return tuple(None if v is None else float(v) for v in value)


def range_fields(config):
    """{field: spec} of the dataset's range fields (release_year when unset; see the module docstring). spec:
    step, widenings, hard (default true: whether the field's ranges may be hard constraints at all, with a
    restriction word; false makes every range on it soft), old_before, recent_years, labels ({band: (lo,
    hi)}), scale ((lo, hi)), min_votes, count_field (None when not set), zero_is_missing (default false: true makes
    a value of 0 missing everywhere — no label, no exact pattern, outside every range, not in the span; tier 2
    batch 4), exact_affixes ({prefix: [...], suffix: [...]}: the words around an exact value,
    e.g. H&M's price "$", "dollars"; tier 2 batch 4, #51)."""
    fields = config.get('range_fields') or DEFAULT_RANGE_FIELDS
    out = {}
    for field, spec in fields.items():
        spec = dict(spec or {})
        labels = {str(k).strip().lower(): _pair(v, f"{field}.labels.{k}") for k, v in (spec.get('labels') or {}).items()}
        zero = spec.get('zero_is_missing', False)
        if not isinstance(zero, bool):
            raise ConfigError(f"Config error: range_fields {field}.zero_is_missing must be true or false, got "
                              f"{zero!r}. Please reconfigure.")
        affixes = spec.get('exact_affixes') or {}
        if not isinstance(affixes, dict) or set(affixes) - {'prefix', 'suffix'} or not all(
                isinstance(v, list) and all(isinstance(x, str) for x in v) for v in affixes.values()):
            raise ConfigError(f"Config error: range_fields {field}.exact_affixes must be {{prefix: [..], suffix: [..]}} "
                              f"(lists of strings), got {affixes!r}. Please reconfigure.")
        out[field] = {'step': float(spec.get('step', 1)), 'widenings': int(spec.get('widenings', 2)),
                      'zero_is_missing': zero,
                      'exact_affixes': {'prefix': list(affixes.get('prefix') or []),
                                        'suffix': list(affixes.get('suffix') or [])},
                      'hard': bool(spec.get('hard', True)),
                      'old_before': None if spec.get('old_before') is None else int(spec['old_before']),
                      'recent_years': None if spec.get('recent_years') is None else int(spec['recent_years']),
                      'labels': labels, 'scale': _pair(spec.get('scale'), f"{field}.scale"),
                      'min_votes': None if spec.get('min_votes') is None else float(spec['min_votes']),
                      'count_field': spec.get('count_field') or None}
    return out


def field_spec(config, field):
    """The range spec of one field (range_fields), or {} when it is not a range field."""
    return range_fields(config).get(field, {}) if config is not None else {}


def is_year(field):
    return field == YEAR_FIELD


def _too_few_votes(item, spec):
    """True when the spec has min_votes and count_field and the item's count is missing or below min_votes."""
    if not spec or spec.get('min_votes') is None or not spec.get('count_field'):
        return False
    votes = item.get(spec['count_field']) if item is not None else None
    try:
        return votes is None or math.isnan(float(votes)) or float(votes) < spec['min_votes']
    except (TypeError, ValueError):
        return True


def _norm(label):
    text = str(label or '').strip().lower()
    text = re.sub(r"[‘’']", '', text)
    text = re.sub(r'\bthe\b', '', text)
    text = re.sub(r'(?<=[a-z])-(?=[a-z0-9])', ' ', text)          # mid-80s, top-rated
    return re.sub(r'\s+', ' ', text).strip(' .,!')


def _decade(text):
    """'80s' / '1980s' / 'late 80s' / 'early nineties' -> (lo, hi), else None."""
    m = re.fullmatch(r'(early|mid|late)? ?(?:(\d{4})s|(\d{2})s|(' + '|'.join(_DECADE_WORDS) + r'))', text)
    if not m:
        return None
    part, four, two, word = m.groups()
    if four:
        d = int(four)
        if d % 10:
            return None
    else:
        d2 = int(two) if two else _DECADE_WORDS[word]
        d = (2000 if d2 < 30 else 1900) + d2
    a, b = _PART[part]
    return d + a, d + b


def _year_numbers(text):
    """Explicit year phrases -> (lo, hi), else None."""
    y = r'(1[89]\d\d|20\d\d)'
    for pattern, f in (
            (rf'(?:between|from)? ?{y} ?(?:and|to|-|–|until) ?{y}', lambda a, b: (min(a, b), max(a, b))),
            (rf'(?:after|post) ?{y}', lambda a: (a + 1, None)),
            (rf'(?:since|from|starting) ?{y} ?(?:on|onwards|onward|or later|and later)?', lambda a: (a, None)),
            (rf'{y} ?(?:or later|and later|onwards|or newer)', lambda a: (a, None)),
            (rf'(?:before|pre) ?{y}', lambda a: (None, a - 1)),
            (rf'(?:until|up to|no later than|by) ?{y}', lambda a: (None, a)),
            (rf'{y} ?(?:or earlier|or older)', lambda a: (None, a)),
            (rf'(?:around|about|circa|roughly|in|from)? ?{y}', lambda a: (a - 2, a + 2)),
    ):
        m = re.fullmatch(pattern, text)
        if m:
            return f(*[int(g) for g in m.groups()])
    return None


def _fmt(x):
    return str(int(x)) if float(x) == int(x) else str(x)


def _rating_numbers(text, scale=None):
    """Explicit number phrases -> (lo, hi), else None. scale (lo, hi): numbers outside it are not values, and
    "7/10" / "7 out of 10" use its hi."""
    out_of = rf'(?: ?/ ?{re.escape(_fmt(scale[1]))}| out of {re.escape(_fmt(scale[1]))})?' if scale else ''
    for pattern, f in (
            (rf'(?:between|from)? ?{_NUM} ?(?:and|to|-|–) ?{_NUM}', lambda a, b: (min(a, b), max(a, b))),
            (rf'(?:at least|above|over|more than|minimum|min|no less than) ?{_NUM}', lambda a: (a, None)),
            (rf'{_NUM} ?(?:\+|or more|or higher|or above|and up)', lambda a: (a, None)),
            (rf'(?:at most|under|below|less than|no more than|max|maximum) ?{_NUM}', lambda a: (None, a)),
            (rf'{_NUM} ?(?:or less|or lower|or below)', lambda a: (None, a)),
            (rf'(?:around|about|roughly|circa)? ?{_NUM}{out_of}', lambda a: (a - 0.5, a + 0.5)),
    ):
        m = re.fullmatch(pattern, text)
        if m:
            nums = [float(g) for g in m.groups()]
            if not scale or all(scale[0] <= n <= scale[1] for n in nums):
                return f(*nums)
            return None
    return None


def to_range(field, label, span=None, spec=None):
    """(lo, hi, kind) for a label of a range field — kind 'label' (the field's table, spec) or 'number' (an
    explicit phrase) — or None for an unknown label. span: the field's [min, max] in the catalogue ("recent" counts
    back from its max; open ends are not filled in). spec: the field's range spec (range_fields); without it only
    decades and explicit numbers are known."""
    spec = spec or {}
    text = _norm(label)
    if not text:
        return None
    if is_year(field):
        if text in YEAR_WORD_LABELS:
            if YEAR_WORD_LABELS[text] == 'old':
                return (None, spec['old_before'] - 1, 'label') if spec.get('old_before') is not None else None
            if not span or spec.get('recent_years') is None:
                return None
            return int(span[1]) - spec['recent_years'] + 1, None, 'label'
        d = _decade(text)
        if d:
            return d[0], d[1], 'label'
        r = _year_numbers(text)
        return (r[0], r[1], 'number') if r else None
    bands = spec.get('labels') or {}
    band = text if text in bands else RATING_SYNONYMS.get(text)
    if band in bands:
        lo, hi = bands[band]
        return lo, hi, 'label'
    if not bands and not re.search(r'\d', text):
        return None                                                 # a field without labels: explicit numbers only
    r = _rating_numbers(text, spec.get('scale'))
    return (r[0], r[1], 'number') if r else None


def labels(field, spec=None):
    """The labels the parser may use for a range field (for the field schema): decades and, when the spec sets
    them, recent / old for the year field; the band names of a field with labels (sorted)."""
    spec = spec or {}
    if is_year(field):
        return (['80s', 'early 80s', 'mid 80s', 'late 80s', '1990s']
                + (['recent'] if spec.get('recent_years') is not None else [])
                + (['old'] if spec.get('old_before') is not None else []))
    return sorted(spec.get('labels') or {})


def value_of(item, field, config):
    """The item's value of a range field as a number, or None when missing — a value with fewer than the field's
    min_votes in its count_field counts as missing."""
    v = item.get(field)
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    if math.isnan(v):
        return None
    spec = field_spec(config, field)
    if _too_few_votes(item, spec) or (v == 0 and spec.get('zero_is_missing')):
        return None
    return v


def contains(rng, v):
    lo, hi = rng
    return v is not None and (lo is None or v >= lo) and (hi is None or v <= hi)


def label_for(field, value, config, votes=None):
    """The user side's label for the target's value: the decade part for a year ("late 1980s"), the first
    band of the field's labels that holds the value ("highly rated"); None when the value is missing, when votes
    (the item's count_field) is below the field's min_votes, or when the field has no labels. Every label converts
    back (to_range) to an interval that holds the value."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(v):
        return None
    if is_year(field):
        y = int(v)
        d, r = y - y % 10, y % 10
        part = 'early' if r <= 3 else 'mid' if r <= 6 else 'late'
        return f'{part} {d}s'
    spec = field_spec(config, field)
    if v == 0 and spec.get('zero_is_missing'):           # tier 2 batch 4 (#59): 0 is no value
        return None
    if votes is not None and spec.get('count_field') and _too_few_votes({spec['count_field']: votes}, spec):
        return None
    for band, rng in (spec.get('labels') or {}).items():
        if contains(rng, v):
            return band
    return None


def mask_exact(text, row, config):
    """A user-side text with the target's exact values of the range fields that have exact_affixes (H&M's price)
    replaced by their labels ("$49.99" -> "higher-end"; tier 2 batch 4, #51, second review C2). Other fields (the
    year, the rating) are left as they are."""
    if not isinstance(text, str) or row is None:
        return text
    for field, pattern in exact_patterns(row, config):
        spec = field_spec(config, field)
        affixes = spec.get('exact_affixes') or {}
        if not (affixes.get('prefix') or affixes.get('suffix')):
            continue
        votes = row.get(spec['count_field']) if spec.get('count_field') else None
        label = label_for(field, row.get(field), config, votes=votes)
        text = pattern.sub(label or 'that', text)
    return text


def user_value(field, row, config):
    """What the simulated user may know of a target value: for a range field its label (label_for; None
    for a missing value or one with too few votes), for any other field the value itself — a text with the exact
    price in it gets the price's label instead (mask_exact; tier 2 batch 4, #51)."""
    value = row.get(field) if row is not None else None
    spec = field_spec(config, field)
    if not spec:
        return mask_exact(value, row, config)
    votes = row.get(spec['count_field']) if spec.get('count_field') and row is not None else None
    return label_for(field, value, config, votes=votes)


def _number_forms(v):
    """The ways a value may be written (tier 2 batch 4, #51): as in the data (up to two decimals, '49.99'), and
    when it has decimals, the integer part ('49') and the rounded integer ('50')."""
    exact = f'{v:.2f}'.rstrip('0').rstrip('.')
    forms = [exact]
    if v != int(v):
        forms += [str(int(v)), str(int(round(v)))]
    return list(dict.fromkeys(forms))


def exact_patterns(row, config):
    """[(field, regex)] of the target's exact range values a user line must not say: its year ("1989")
    and its rating ("5.8", or "7/10" for a whole number). Tier 2 batch 4 (#51): every other range field (e.g. H&M's
    price) by _number_forms — the value as in the data (bare, or with a prefix / suffix of its exact_affixes), and
    the integer and rounded forms only next to an affix ("$50", "49 dollars"; a bare "50" is too common to be a
    price)."""
    out = []
    if row is None:
        return out
    for field in range_fields(config):
        try:
            v = float(row.get(field))
        except (TypeError, ValueError):
            continue
        if math.isnan(v) or (v == 0 and field_spec(config, field).get('zero_is_missing')):
            continue
        if is_year(field):
            out.append((field, re.compile(rf"(?<!\d){int(v)}(?!\d|['’]?s\b)")))   # "1980s" is a decade
        else:
            spec = field_spec(config, field)
            scale = spec.get('scale')
            affixes = spec.get('exact_affixes') or {}
            if scale or not (affixes.get('prefix') or affixes.get('suffix')):
                alts = [re.escape(f'{v:.1f}')]          # a rating: unchanged
                if v == int(v) and scale:
                    alts.append(rf'{int(v)}\s*(?:/|out of)\s*{re.escape(_fmt(scale[1]))}')
                out.append((field, re.compile(rf'(?<![\d.])(?:{"|".join(alts)})(?![\d])', re.I)))
                continue
            forms = _number_forms(v)
            pre = '|'.join(re.escape(p) for p in affixes.get('prefix') or []) or '(?!)'
            suf = '|'.join(re.escape(x) for x in affixes.get('suffix') or []) or '(?!)'
            alts = [re.escape(forms[0])] if v != int(v) else []           # as in the data, bare (with decimals)
            for f in forms:
                alts += [rf'(?:{pre})\s*{re.escape(f)}', rf'{re.escape(f)}\s*(?:{suf})\b']
            out.append((field, re.compile(rf'(?<![\d.])(?:{"|".join(alts)})(?![\d])', re.I)))
    return out


# an Arabic number in an answer, a decade excepted ("1980s", "80s", "'80s"; tier 2 batch 4, E4 / second review C3)
DIGITS = re.compile(r"(?<![\w'’])(?!(?:\d{2}|\d{4})['’]?s\b)\d[\d,.]*")


def has_digits(text):
    """True when the text holds an Arabic number other than a decade (the strict rule for offline attributes)."""
    return bool(text) and bool(DIGITS.search(str(text)))


def exact_hits(text, patterns):
    """The fields whose exact value the text says."""
    return [field for field, p in patterns if text and p.search(str(text))]


# ── optional generation (1.8, M5): what a user line says of a range value ─────────────────

_MENTION_WORDS = {**_DECADE_WORDS, 'noughties': 0, 'aughts': 0}
_MENTION = re.compile(r"\b(?:(early|mid|late)[\s-]+)?(?:['’]?(\d{2})s|(\d{4})s|(" + '|'.join(_MENTION_WORDS) +
                      r"))\b|\b(1[89]\d\d|20[0-2]\d)\b(?!s)", re.I)


def mentioned_years(text):
    """The periods a sentence names, as (lo, hi): a decade with its part ("late 80s", "the early 2000s",
    "nineties", "noughties") or a single year ("1994"). [] when it names none."""
    out = []
    for m in _MENTION.finditer(text or ''):
        part, two, four, word, year = m.groups()
        if year:
            out.append((int(year), int(year)))
            continue
        part = part.lower() if part else None
        if four:
            d = int(four)
            if d % 10:
                continue
        else:
            d2 = int(two) if two else _MENTION_WORDS[word.lower()]
            d = (2000 if d2 < 30 else 1900) + d2
        a, b = _PART[part]
        out.append((d + a, d + b))
    return out


def rating_direction(text, rules):
    """high / mild / mid / low / unclear of a sentence about a rating level, by the dataset's word rules
    (range_direction.<field>: mid, strip, rules — the rules of the development validation record): `mid` first;
    then, with `strip` removed (the attribute's own name, "average rating"), the first of `rules` ([direction,
    pattern] in order) that matches."""
    t = text or ''
    if rules.get('mid') and re.search(rules['mid'], t, re.I):
        return 'mid'
    if rules.get('strip'):
        t = re.sub(rules['strip'], '', t, flags=re.I)
    for direction, pattern in rules.get('rules') or ():
        if re.search(pattern, t, re.I):
            return direction
    return 'unclear'
