"""
The cleanup of LLM-written dialogue lines (11-03 Cohere trial review, D4 and its supplement).

Applied when a recommender or user turn is written to the dialogue file (simulator.write_chat_to_file), after every
check of the line has run (the title and name checks read quoted and italic spans, so they see the text as the model
wrote it). The fixed text of a turn (templates and variant pool lines: llm_calls.note_fixed_text, registered when they
are drawn or filled) is left as it is; only the rest of the turn is cleaned. In order:

  1. quote_normalized         curly quotes and apostrophes made straight: “ ” → ", ‘ ’ → ' (That’s → That's)
  2. markdown_stripped        Markdown emphasis removed, the words kept: **x**, *x*, __x__, _x_
  3. quote_unwrapped          a pair of quotes around the whole line removed
  4. quote_unbalanced_removed an odd number of double quotes: the one left over when they are paired left to
                              right (the last) removed, no word removed
  5. quote_nontitle_removed   a pair of double quotes around words that are not a catalogue title (the dataset's
                              col_title: imdb_ext film titles, H&M product names; compared without leading or trailing
                              punctuation, ignoring case) removed, the words kept; a catalogue title keeps its quotes

Each kind is counted once per changed line (llm_calls.note_cleanup, site '<role>_line'). Deterministic: the same
line, catalogue and fixed text always give the same result.
The chat history the later prompts see keeps the text as the model wrote it (the checks and the recordings rely on it).
"""
import re
import threading

_lock = threading.Lock()
_TITLES = {}                      # dataset -> {normalized catalogue title}

_CURLY = {'“': '"', '”': '"', '„': '"', '‟': '"', '‘': "'", '’': "'", '‚': "'",
          '‛': "'"}
_CURLY_RE = re.compile('[' + ''.join(_CURLY) + ']')
_BOLD = re.compile(r'(\*\*|__)(?=\S)(.+?)(?<=\S)\1')
_ITALIC_STAR = re.compile(r'(?<![\w*])\*(?=[^\s*])([^*\n]+?)(?<=[^\s*])\*(?![\w*])')
_ITALIC_UNDER = re.compile(r'(?<![\w_])_(?=[^\s_])([^_\n]+?)(?<=[^\s_])_(?![\w_])')
_EDGE_PUNCT = ' \t.,!?;:\'"()[]'


def norm_title(text):
    return str(text or '').strip(_EDGE_PUNCT).lower()


def set_titles(config, titles):
    """The dataset's catalogue titles (col_title), set once per run (quick_start, as plot.set_genre_words)."""
    with _lock:
        _TITLES[config.get('dataset')] = {norm_title(t) for t in titles if str(t or '').strip()}


def titles(config):
    return _TITLES.get(config.get('dataset'), set())


def longest_first(text):
    """Sort key: longest first, the same length in text order; a set sorted by length alone keeps its hash order
    (PYTHONHASHSEED) among the same lengths (T25)."""
    return -len(text), text


def _mask(text, protected):
    """The text with each protected substring (fixed text) replaced by a marker; (text, restore)."""
    keep = []
    for p in sorted({p for p in protected if p and p in text}, key=longest_first):
        token = f'\x00{len(keep)}\x00'
        if p in text:
            text = text.replace(p, token)
            keep.append((token, p))

    def restore(t):
        for token, p in keep:
            t = t.replace(token, p)
        return t
    return text, restore


def _unbalanced(text):
    """With an odd number of double quotes, the one left over when they are paired left to right (the last) is
    removed; the words stay."""
    idx = [i for i, ch in enumerate(text) if ch == '"']
    if len(idx) % 2 == 0:
        return text
    return text[:idx[-1]] + text[idx[-1] + 1:]


def clean_line(text, catalogue_titles=(), protected=()):
    """(cleaned text, {kind: 1}) of one dialogue line (see the module docstring)."""
    counts = {}
    if not text:
        return text, counts
    body, restore = _mask(str(text), protected)
    new = _CURLY_RE.sub(lambda m: _CURLY[m.group(0)], body)
    if new != body:
        counts['quote_normalized'] = 1
    body = new
    new = _ITALIC_UNDER.sub(r'\1', _ITALIC_STAR.sub(r'\1', _BOLD.sub(r'\2', body)))
    if new != body:
        counts['markdown_stripped'] = 1
    body = new
    stripped = body.strip()
    for q in ('"', "'"):
        if len(stripped) >= 2 and stripped[0] == q and stripped[-1] == q and q not in stripped[1:-1] \
                and '\x00' not in stripped:
            body = stripped[1:-1].strip()
            counts['quote_unwrapped'] = 1
            break
    new = _unbalanced(body)
    if new != body:
        counts['quote_unbalanced_removed'] = 1
    body = new
    titles_set = set(catalogue_titles)

    def pair(m):
        inner = m.group(1)
        if '\x00' in inner or norm_title(inner) in titles_set:
            return m.group(0)
        counts['quote_nontitle_removed'] = 1
        return inner
    body = re.sub(r'"([^"\n]+)"', pair, body)
    return restore(body), counts


def unwrap_quotes(text):
    """Remove one matching pair of outer quotes while preserving quotes inside the line.

    Unpaired quotes and title quotes at the end of an otherwise unquoted sentence
    are retained. Leading and trailing whitespace is stripped."""
    t = str(text or '').strip()
    for q in ('"', "'", '“”', '‘’'):
        a, b = (q, q) if len(q) == 1 else (q[0], q[1])
        if len(t) >= 2 and t[0] == a and t[-1] == b and a not in t[1:-1] and b not in t[1:-1]:
            return t[1:-1].strip()
    return t
