"""
utils.names — recommender lines must not name people the item information does not have.

By the paper's formula (2) the recommender sees only the dialogue and the catalogue. A generated line that names a
person — an actor, a director, a character — who is not in the information it was given  is made up. The chitchat_* / closing / explanation prompts say so; after generation a
line is checked: a suspected name is a run of two or more capitalised words, at the start of a sentence too ("David Spade was great"); common words do not count, so "Great Pick" is not one, and a single capitalised word
is never one ("David loves it"); it is allowed when it occurs (ignoring case) in the allowed text —
the metadata of the item the line is about and the catalogue's titles and listed values (genres, languages,
countries, companies). A line with an unknown name is generated once more; when that one has one too, the caller
falls back (a template, or no chit-chat line). Counted in the run summary ('name_check').
"""
import re

_WORD = re.compile(r"[A-Za-z][A-Za-z'’.\-]*|[.!?;:…—–\"“”]")
_SENTENCE_END = set('.!?;:…—–"“”')
COMMON = {w.lower() for w in """I I'm I'll I've I'd The A An And But Or So Yes No Oh Ah Hmm Okay OK Well Great Nice
Perfect Enjoy Glad Hope Thanks Thank Sure Wow Awesome Happy Fair Noted Alright Right Got Here There This That These
Those It It's My Your You We Our Not Have Had Let Let's What Why How When Where Who Which If Just Sounds Love Good Fun
Movie Film Show Story Pick Choice Watch Classic Drama Comedy Horror Thriller Romance Action
With Like Since For From In On At As About After Before Of To By Starring Featuring Also Plus Then Even Maybe""".split()}


def suspect_names(text):
    """Runs of two or more capitalised words of the text (a sentence's first word included), without
    common words. A run of three or more that opens a sentence loses its first word ("Starring Tom Hanks" ->
    "Tom Hanks"): an ordinary word there is capitalised too."""
    out, run, start, run_at_start = [], [], True, False

    def close():
        names = run[1:] if run_at_start and len(run) >= 3 else run
        if len(names) >= 2:
            out.append(' '.join(names))

    for tok in _WORD.findall(str(text or '')):
        if tok in _SENTENCE_END:
            close()
            run, start = [], True
            continue
        word = re.sub(r"['’]s$", '', tok.rstrip('.'))          # "David Spade's" -> "David Spade"
        capital = word[:1].isupper() and word.lower().strip("'’") not in COMMON
        if capital:
            if not run:
                run_at_start = start
            run.append(word)
        else:
            close()
            run = []
        start = False
    close()
    return out


def unknown_names(text, allowed):
    """The suspected names of the text that the allowed text does not contain (case ignored)."""
    allowed = str(allowed or '').lower()
    return [n for n in suspect_names(text) if n.lower() not in allowed]


def item_text(*items):
    """The metadata of items (dicts or rows) as one text: every value."""
    parts = []
    for it in items:
        if it is None:
            continue
        values = it.values() if hasattr(it, 'values') and callable(it.values) else it
        parts += [str(v) for v in values if v is not None]
    return ' | '.join(parts)


def catalogue_text(backend, config):
    """The catalogue's titles and listed values (category, attributes) as one lowercase text, cached on the
    backend. '' without a backend."""
    if backend is None:
        return ''
    from utils.retrieval.backend import lazy

    def build():
        keys = [config.get('col_title'), config.get('col_category')] + list((config.get('item_attributes') or {}))
        values = set()
        for it in backend.items:
            for k in keys:
                v = it.get(k) if k else None
                if isinstance(v, str) and len(v) < 200:
                    values.add(v)
        return ' | '.join(sorted(values)).lower()
    return lazy(backend, 'name_check_text', build)
