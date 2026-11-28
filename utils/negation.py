"""
utils.negation — the simulated user does not negate the target's own attributes (the root of ).

The parser never sees the target (design principle 1), so it turns "no horror" into a hard not_in constraint even
when the target is a horror film, and the target is filtered out. The check sits on the user side, which knows the
target: an answer or a rejection that negates one of the target's own values of a field that can be a hard
constraint (the category field and the 'enum' attributes of the field schema: genres, original_language,
spoken_languages, production_countries) is generated once more; when the new line negates a target value too, a
generic line without attributes is used instead, as the title check replaces a closing line. Hits, rewrites that
pass and fallbacks are logged and counted (run summary 'target_negation').

Negations: "no X", "not X", "never X", "nothing (with) X", "without X", "avoid(ing) X", "anything but X", "except X",
"don't want / like / need X", with up to three words in between ("not a horror movie", "no sci-fi or action"), within
one clause (a comma or a full stop ends it). Not negations: "not just X", "not only X", "not purely X", "not too X",
"more than just X", "less X". Values match case-insensitively as whole words, with an optional plural (s, es, y ->
ies). Years are not checked (numeric ranges are ). (#42): a value is also found by the
dataset's genre_variants that map to it ("no sci-fi" negates Science Fiction, "nothing romantic" Romance).

Rejection reasons (confirmation review 11-02, R4; `rejection_conflicts`): a reason with a reason given by
the chat model is also checked for turning down what the user wants, the target's own genre or era:
  (a) genre: "not a / an X", "rather than (a / an) X", "instead of (a / an) X", "too X", "less X" (the patterns
      rejection_genre_conflict_patterns of the prompts file; X a value of the target's category field or a
      genre_variants word of one, plural allowed; "not just / not only X" means "not only" and does not count);
      only for a dataset with genre_variants (imdb_ext; not H&M);
  (b) era: one sentence with a phrase of the target's time (its year, its decade "1980s" / "80s" / "'80s" /
      "eighties", with early / mid / late, the range_fields label of release_year) and an avoiding phrase
      (rejection_era_avoid_patterns: too old, too dated, outdated, too new / recent / modern, more modern, avoid,
      stuck in, period piece, not from, wrong era...); the time phrase is left out when it is what the user asks
      for: right before a want phrase (rejection_era_want_patterns: "... the early 2000s timeframe I need") or right
      after "too old for" etc.; only when range_fields has release_year.
Only the user side runs it, with the target facts the user side already has (Eq. 2); the recommender does not execute this check.
"""
import re

_NEGATOR = (r"(?:\b(?:no|not|never|nothing|without|avoid|avoiding|except|anything\s+but)\b"
            r"|n't\s+(?:want|like|need)\b)")
# "not just X", "not too X": the word right after the negator makes it a qualifier, not an exclusion
_QUALIFIER = r"(?:just|only|purely|too|merely|simply|overly|necessarily|sure|exactly|entirely)\b"
# up to three words in between; "but" / "rather" / "instead" turn back to what is wanted ("not comedy but horror")
_GAP = r"(?:\s+(?!(?:but|rather|instead|yet)\b)[\w'-]+){0,3}?"


def _value_pattern(value):
    words = r'\s+'.join(re.escape(w) for w in value.split())
    if re.search(r'[^aeiou]y$', value, re.I):                 # comedy -> comedies
        words = rf"(?:{words}|{words[:-1]}ies)"
    return re.compile(_NEGATOR + rf"(?!\s+{_QUALIFIER})" + _GAP + rf"\s+{words}(?:s|es)?\b", re.I)


def target_values(item_row, schema, variants=None):
    """{field: [the target's values]} for the fields of the schema that can be hard and list their values (the
    category field and 'enum' attributes); release_year is left out. {} without a target row. variants (the
    dataset's genre_variants, {variant: genre words}) are kept under '_variants' for negated (B3)."""
    out = {}
    if item_row is None:
        return out
    if variants:
        out['_variants'] = {str(k).lower(): str(v).lower() for k, v in variants.items()}
    for field, spec in (schema or {}).items():
        if not spec.get('hard') or 'values' not in spec or field not in item_row.index:
            continue
        cell = item_row.get(field)
        if not isinstance(cell, str):
            continue
        values = [v.strip() for v in cell.replace('|', ',').split(',') if v.strip()]
        if values:
            out[field] = values
    return out


def negated(text, values):
    """[(field, value)] of the target values that `text` negates."""
    if not text or not values:
        return []
    variants = values.get('_variants') or {}
    out = []
    for field, vals in values.items():
        if field == '_variants':
            continue
        for v in vals:
            forms = [v] + [k for k, g in variants.items() if g == v.lower()]
            if any(_value_pattern(f).search(text) for f in forms):
                out.append((field, v))
    return out


# ── rejection reasons that turn down what the user wants (11-02 R4) ─────────────────────────────────────────────

_DECADE_WORDS = {1920: 'twenties', 1930: 'thirties', 1940: 'forties', 1950: 'fifties', 1960: 'sixties',
                 1970: 'seventies', 1980: 'eighties', 1990: 'nineties'}


def _era_pattern(year):
    """A regex for the phrases of the target's time: the year; the decade as 1980s / 80s / '80s / eighties, with an
    optional early / mid / late (and "the"), hyphen or space."""
    d = year - year % 10
    short = f"{d % 100:02d}"
    decade = [rf"{d}'?s", rf"'?{short}'?s"] + ([_DECADE_WORDS[d]] if d in _DECADE_WORDS else [])
    if d >= 2000:
        decade.append(rf"(?:20)?{short[0]}0s")         # "2000s"
    part = r"(?:(?:early|mid|late)[- ]?)?"
    return re.compile(rf"(?<![\w'])(?:{year}\b|{part}(?:{'|'.join(decade)})\b)", re.I)


def rejection_conflicts(text, item_row, config):
    """[(rule, what)] of a rejection reason that turns down the target's genre (rule 'a') or era (rule 'b'); [] when
    the text does not, or when the dataset has neither genre_variants nor range_fields.release_year."""
    from utils.utils import load_prompts
    if not text or item_row is None:
        return []
    prompts = load_prompts(config)
    out = []
    variants = config.get('genre_variants') or {}
    col = config.get('col_category')
    if variants and col and col in item_row.index and isinstance(item_row.get(col), str):
        genres = [v.strip() for v in item_row.get(col).replace('|', ',').split(',') if v.strip()]
        for g in genres:
            forms = [g] + [k for k, v in variants.items() if str(v).lower() == g.lower()]
            for f in forms:
                word = r'\s+'.join(re.escape(w) for w in str(f).split())
                if re.search(r'[^aeiou]y$', str(f), re.I):
                    word = rf"(?:{word}|{word[:-1]}ies)"
                for p in prompts.get('rejection_genre_conflict_patterns') or []:
                    if re.search(p.replace('{X}', rf"{word}(?:s|es)?\b"), text, re.I):
                        out.append(('a', g))
                        break
                if out and out[-1] == ('a', g):
                    break
    if (config.get('range_fields') or {}).get('release_year') and 'release_year' in item_row.index:
        try:
            year = int(float(item_row.get('release_year')))
        except (TypeError, ValueError):
            year = None
        if year:
            era = _era_pattern(year)
            avoid = [re.compile(p, re.I) for p in prompts.get('rejection_era_avoid_patterns') or []]
            want = [re.compile(p, re.I) for p in prompts.get('rejection_era_want_patterns') or []]
            for sentence in re.split(r'(?<=[.!?;])\s+', text):
                if not any(a.search(sentence) for a in avoid):
                    continue
                for m in era.finditer(sentence):
                    after, before = sentence[m.end():], sentence[:m.start()]
                    if any(w.match(after) for w in want):        # "... the early 2000s timeframe I need"
                        continue
                    if re.search(r"\b(?:for|than)\s+(?:the\s+|that\s+|my\s+|a\s+)?$", before):   # "too old for the 80s"
                        continue
                    out.append(('b', m.group(0)))
                    break
    return out
