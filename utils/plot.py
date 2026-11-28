"""Manage the target-conditioned facets revealed by the simulated seeker.

In discovery mode, the text facet expresses a general theme or premise rather
than a remembered plot detail. premise_tags obtains short tags from the target
text or configured offline files. Tags containing names, numbers or only genre
words are rejected. A template drawn from plot_premise_templates turns accepted
tags into an utterance; a failing leakage check yields no usable text facet.

Free-mode facets include text, category, era and language, as configured by
free_user_facets. A seeded conversation stream selects each facet at most once.
When no facet remains, the seeker restates known preferences and then uses a
no-more-preferences response. Static and adaptive modes can use the corresponding
no-preference answer when premise tags are unavailable.

The fragment helpers support known-item expressions: select a sentence or clause,
paraphrase it, and reject title, proper-name, year and shared n-gram leakage.
They do not supply the text facet of discovery mode. plot_mode=full instead
permits the configured full-text response path. Dataset-specific text_end_pattern
can remove structured tails before selecting fragments.

The plot_premise, plot_paraphrase and facets run-summary fields record the
associated generation, validation and fallback events.
"""
import json
import random
import re

from utils import llm_calls
from utils.llm_calls import ConfigError

SITE = 'plot_paraphrase'
TAGS_SITE = 'plot_premise_tags'
TAGS_MARKER = 'JSON list of 1 or 2'     # in plot_premise_tags_prompt: the only user-side prompt with the text (#40)
MAX_TAG_WORDS = 3
_TITLE_STOP = {'a', 'an', 'the', 'of', 'and', 'in', 'on', 'at', 'to', 'for', 'with', 'from', 'by', 'my', 'your',
               'his', 'her', 'its', 'our', 'their', 'is', 'it', 'i', 'you', 'we', 'me', 'or', 'no', 'not'}
TEXT_FACETS = ('plot', 'description')     # the text-fragment facet, by its dataset's name
FACETS = TEXT_FACETS + ('category', 'era', 'language')
DEFAULT_FACETS = ['plot', 'category']    # free_user_facets unset (the list is set per dataset)
DEFAULT_MAX_WORDS = 25
DEFAULT_NGRAM = 4
PLOT_MODES = ('fragment', 'full')
_SENTENCE = re.compile(r'(?<=[.!?])\s+(?=[A-Z"\'(])')
_CLAUSE = re.compile(r'\s*(?:;|\s[—–-]\s|,\s(?=(?:and|but|while|when|until|where|who|which|as)\b))\s*')
# a one-sentence text without a usable clause is cut before these subordinating conjunctions (no comma
# needed); "as" not after such / so / as / known / well / same / soon / long..., nor before well / if / though / a result
_CONJUNCTIONS = ('when', 'while', 'after', 'as', 'until', 'before', 'because', 'once', 'since', 'unless')
_NOT_AS_AFTER = {'such', 'so', 'as', 'known', 'well', 'same', 'just', 'twice', 'much', 'many', 'long', 'soon'}
_NOT_AS_BEFORE = ('well', 'if', 'though', 'a result', 'much as', 'many as', 'far as')   # 'as soon as' is cut
_NUMBER = re.compile(r'\d{4,}')
_YEAR = re.compile(r'\b(1[89]\d\d|20\d\d)s?\b')
_WORD = re.compile(r"[a-z0-9]+")
# capitalised words that are not names (sentence openers already excluded)
_COMMON = {'a', 'an', 'the', 'i', 'he', 'she', 'it', 'they', 'we', 'you', 'his', 'her', 'their', 'when', 'after',
           'before', 'while', 'as', 'in', 'on', 'at', 'but', 'and', 'or', 'with', 'from', 'this', 'that', 'there',
           'one', 'two', 'three', 'mr', 'mrs', 'ms', 'dr', 'american', 'english', 'british', 'french', 'german',
           'christmas', 'god', 'war', 'world', 'ii', 'new'}


def plot_mode(config):
    mode = str(config.get('plot_mode') or 'fragment').strip().lower()
    if mode not in PLOT_MODES:
        raise ConfigError(f"Config error: 'plot_mode' must be fragment or full, got '{config.get('plot_mode')}'. "
                          f"Please reconfigure.")
    return mode


def check_plot_config(config):
    """At the start of a run: unknown plot_mode / facets and a genre_variants that is not a mapping of strings
    are configuration errors."""
    plot_mode(config)
    unknown = [f for f in facet_names(config) if f not in FACETS]
    if unknown:
        raise ConfigError(f"Config error: 'free_user_facets' may only list {', '.join(FACETS)}, got {unknown}. "
                          f"Please reconfigure.")
    variants = config.get('genre_variants')
    if variants is not None and (not isinstance(variants, dict)
                                 or not all(isinstance(k, str) and isinstance(v, str) for k, v in variants.items())):
        raise ConfigError(f"Config error: 'genre_variants' must map words to genre words (strings), got "
                          f"{variants!r}. Please reconfigure.")


def facet_names(config):
    value = config.get('free_user_facets')
    return [str(f).strip().lower() for f in (value if value else DEFAULT_FACETS)]


def is_text_facet(facet):
    return facet in TEXT_FACETS


def text_facet_name(config):
    """The dataset's name of the text facet: the first of TEXT_FACETS in free_user_facets, else 'plot'."""
    return next((f for f in facet_names(config) if f in TEXT_FACETS), 'plot')


def item_text(config, row):
    """The item's text (col_details) for fragments: cut where text_end_pattern (dataset config, a regex) first
    matches, so a structured tail (H&M's "Art. No.:...") is left out; None without a text."""
    text = _value(row, config.get('col_details'))
    pattern = config.get('text_end_pattern')
    if text and pattern:
        m = re.search(pattern, text)
        if m:
            text = text[:m.start()].rstrip() or None
    return text


def text_terms(config):
    """{'detail', 'whole'} of the activity's group of text_facet_terms (phrase templates): how the
    paraphrase prompt names the text ("its story" / "its description") and what the user must not do with it."""
    from utils.opening import activity
    from utils.utils import load_phrases
    groups = load_phrases(config, 'text_facet_terms') or {}
    act = activity(config) if config is not None else 'general'
    return groups.get(act) or groups.get('general') or {'detail': 'it', 'whole': 'describe all of it'}


def premise_terms(config):
    """{'kind', 'tag_examples', 'genre_examples', 'join', 'question'} of the activity's group of text_premise_terms
    (phrase templates; discovery): what the tags name ("story" / "style"), examples of tags (themes or premises),
    examples of what they must not be (genre names), how two tags are joined, and how the recommender's question
    names the text facet."""
    from utils.opening import activity
    from utils.utils import load_phrases
    groups = load_phrases(config, 'text_premise_terms') or {}
    act = activity(config) if config is not None else 'general'
    return groups.get(act) or groups.get('general') or {
        'kind': 'style', 'tag_examples': '"casual", "winter layering"', 'genre_examples': '"category names"',
        'join': ' and '}


def check_tags(reply, text, title):
    """(tags, reasons) of a tag reply: tags (lowercase) when it is a JSON list of 1-2 strings, each of 1 to
    MAX_TAG_WORDS words with no digit, no capitalised word after the first, no proper noun of the text and not
    naming the title (title_overlap); otherwise [] and the reasons (format / words / number / proper_noun / title)."""
    from utils.json_reply import first_json
    try:
        items, trailing = first_json(reply, '[')      # 11-03 D1: the first JSON list; text after it is ignored
        if trailing:
            llm_calls.note_cleanup('parse_trailing_text', TAGS_SITE)
    except ValueError:
        items = None
    if not isinstance(items, list) or not 1 <= len(items) <= 2 or \
            not all(isinstance(t, str) and t.strip() for t in items):
        return [], ['format']
    names = proper_nouns(text)
    reasons = []
    for tag in items:
        words = re.findall(r"[A-Za-z0-9][A-Za-z0-9'’-]*", tag)
        lower = {w.lower() for w in words}
        if not words or len(words) > MAX_TAG_WORDS:
            reasons.append('words')
        if re.search(r'\d', tag):
            reasons.append('number')
        if any(w[:1].isupper() for w in words[1:]) or lower & names:
            reasons.append('proper_noun')
        if title_overlap(tag, title):
            reasons.append('title')
    if reasons:
        return [], sorted(set(reasons))
    return [t.strip().lower() for t in items], []


def _content_words(text):
    """The words of text without the title stop words, in order (lowercase)."""
    return [w for w in _tokens(text) if w not in _TITLE_STOP]


def title_overlap(tag, title):
    """True when a tag names the title: its content words are all the content words of the
    title (a one-word title: that word), or it holds two or more consecutive content words of the title. Sharing one
    content word only ("war" for Man of War, "time travel" for Time Bandits) does not count."""
    tag_words, title_words = _content_words(tag), _content_words(title)
    if not tag_words or not title_words:
        return False
    if set(tag_words) == set(title_words):
        return True
    tag_pairs = set(zip(tag_words, tag_words[1:]))
    return any(pair in tag_pairs for pair in zip(title_words, title_words[1:]))


_GENRE_WORDS = {}      # (dataset, premise_genre_field) -> the catalogue's genre words, set at start-up (set_genre_words)


def genre_words(values):
    """The genre words of a catalogue column: every genre name that occurs (comma / | /; / slash separated),
    lowercase, split into words, stop words left out ("Science Fiction" -> science, fiction)."""
    words = set()
    for value in values:
        if value is None or (isinstance(value, float) and value != value):
            continue
        for name in re.split(r'[,|;/]', str(value)):
            words.update(_content_words(name))
    return frozenset(words)


def set_genre_words(config, df_items):
    """At start-up (quick_start): the genre words of premise_genre_field (a dataset key)
    from the loaded items, kept for premise_tags; None when the key is unset (no genre-name check)."""
    field = config.get('premise_genre_field')
    if not field:
        return None
    if field not in df_items.columns:
        raise ConfigError(f"Config error: premise_genre_field '{field}' is not a column of the items. "
                          f"Please reconfigure.")
    words = genre_words(df_items[field])
    _GENRE_WORDS[(config.get('dataset'), field)] = words
    return words


def is_genre_tag(tag, words, variants=None):
    """True when every content word of the tag (lowercase, stop words left out, after mapping the variants of
    genre_variants, e.g. romantic -> romance, sci-fi -> science fiction) is a genre word: the tag only names
    genres ("action", "horror comedy", "romantic comedy"); one other word keeps it ("sports drama", "time travel")."""
    text = str(tag).lower()
    for variant in sorted(variants or {}, key=len, reverse=True):
        text = re.sub(r'(?<![a-z0-9])' + re.escape(str(variant).lower()) + r'(?![a-z0-9])',
                      str(variants[variant]).lower(), text)
    content = _content_words(text)
    return bool(content) and all(w in words for w in content)


def _drop_genre_tags(config, tags):
    """premise_tags: the tags without the genre names (each dropped tag counted: tags_genre_dropped); the tags
    unchanged when premise_genre_field is unset."""
    field = config.get('premise_genre_field')
    if not field:
        return tags
    words = _GENRE_WORDS.get((config.get('dataset'), field))
    if words is None:
        raise ConfigError(f"Config error: the genre words of premise_genre_field '{field}' were not loaded "
                          f"(plot.set_genre_words at start-up).")
    kept = [t for t in tags if not is_genre_tag(t, words, config.get('genre_variants'))]
    for _ in range(len(tags) - len(kept)):
        llm_calls.note_premise('tags_genre_dropped')
    return kept


CHECK_TAGS_VERSION = 2       # check_tags (2: the title rule of 2026-11-01); recorded in the tags file's meta
GENRE_RULE_VERSION = 1       # is_genre_tag (2026-11-01); recorded in the tags file's meta


def premise_tags(config, client_chat, facets):
    """The target's genre tags (step 1 of the premise; discovery): one call reads the whole text (facets.check_text)
    and returns 1-2 general tags (check_tags), retried once; [] when none passes, the text is empty or the call
    failed. Extracted once per conversation (kept on facets); the request holds no mode, so with the seed of the
    conversation's key it is the same in the three modes (rng_key_includes_mode false). Tags that only name genres
    (is_genre_tag; premise_genre_field set) are dropped one by one, without a retry; none left: no tags. Counted:
    tags_extracted, tags_rejected (by reason), tags_genre_dropped, genre_only, no_tags."""
    if facets.tags is not None:
        return facets.tags
    from utils.target_files import lookup, path_of
    if path_of(config, 'premise_tags_file') is not None:
        # the tags file (first review, decision 5; tier 2 batch 3): written offline by profile_model for every
        # target, with check_tags and the genre-name rule applied; no call here
        facets.tags = list(lookup(config, 'premise_tags_file', _value(facets.row, config.get('col_itemid'))) or [])
        llm_calls.note_premise('tags_from_file')
        if not facets.tags:
            llm_calls.note_premise('no_tags')
        return facets.tags
    from utils.utils import P
    from utils.opening import item_noun
    from utils.profiles import profile_model
    text = facets.check_text or ''
    facets.tags = []
    if not text.strip():
        return facets.tags
    rng = _rng(config, 'premise_tags')
    terms = premise_terms(config)
    for attempt in (0, 1):
        prompt = P(config, 'plot_premise_tags_prompt', item_noun=item_noun(config), text=text,
                   kind=terms['kind'], tag_examples=terms['tag_examples'],
                   genre_examples=terms.get('genre_examples') or '"genre names"',
                   tag_banned_words=terms.get('tag_banned_words') or 'theme or premise')
        if attempt:
            prompt += '\n' + P(config, 'plot_premise_tags_retry')
        try:
            # profile_model (first review, decision 5a): the tags are the target's, not the chat model's behaviour
            response = llm_calls.chat(client_chat, TAGS_SITE, model=profile_model(config),
                                      messages=[{'role': 'user', 'content': prompt}],
                                      temperature=0.0, max_tokens=40, seed=rng.randrange(2 ** 31))
            reply = (response.choices[0].message.content or '').strip()
        except Exception as e:
            llm_calls.fallback(TAGS_SITE, e, None, config)
            reply = ''
        tags, reasons = check_tags(reply, text, facets.title)
        if tags:
            # genre names are dropped one by one, without a retry
            tags = _drop_genre_tags(config, tags)
            if not tags:
                llm_calls.note_premise('genre_only')
                llm_calls.note_premise('no_tags')
                return facets.tags
            llm_calls.note_premise('tags_extracted')
            facets.tags = tags
            return tags
        llm_calls.note_premise('tags_rejected', reasons, kind='tag_reason')
    llm_calls.note_premise('no_tags')
    return facets.tags


def indefinite_article(phrase):
    """'an' before a phrase whose first letter is a vowel (a, e, i, o, u), else 'a' (the sentence patterns of the
    premise; by the tag's first letter only)."""
    first = next((ch for ch in str(phrase).lower() if ch.isalpha()), '')
    return 'an' if first in 'aeiou' else 'a'


def fill_premise(pattern, tags, join=' and '):
    """A sentence pattern of plot_premise_templates filled with the tags: {tags} (one tag, or two joined by join),
    {a} / {A} the indefinite article for them (indefinite_article; {A} at the start of a sentence)."""
    phrase = (join or ' and ').join(tags)
    article = indefinite_article(phrase)
    return pattern.format(tags=phrase, a=article, A=article.capitalize())


def premise(config, client_chat, facets):
    """discovery (two steps since the fix of 2026-10-31): the user's taste at the level of
    the theme or premise, made from the target's genre tags only (premise_tags): a sentence pattern of
    plot_premise_templates (drawn with the conversation's stream) filled with the tags (fill_premise), used as it is
    (no rephrasing since 2026-11-01) after the plot lines' check (leaks). None when the target has no tags (or no
    text) or the filled pattern fails the check: static / adaptive answer "no particular requirement for the story",
    free takes the next facet. Counted: asked, kept, no_preference (reasons: no_text / no_tags / the check's)."""
    from utils.utils import phrase_group
    text = facets.check_text or ''
    llm_calls.note_premise('asked')
    if not text.strip():
        llm_calls.note_premise('no_preference', ['no_text'])
        return None
    tags = premise_tags(config, client_chat, facets)
    if not tags:
        llm_calls.note_premise('no_preference', ['no_tags'])
        return None
    facets.plot_draws += 1
    rng = _rng(config, f'premise|{facets.plot_draws}')
    patterns = phrase_group(config, 'plot_premise_templates') or ['I would like something {tags}.']
    line = fill_premise(llm_calls.draw_template(config, 'plot_premise_templates', patterns, stream=rng)[1], tags,
                        premise_terms(config).get('join'))
    n = int(config.get('plot_check_ngram') or DEFAULT_NGRAM)
    reasons = leaks(line, text, facets.title, n)
    if not reasons:
        llm_calls.note_premise('kept')
        return line
    llm_calls.note_premise('no_preference', reasons)
    return None


def skip_first_sentence(config):
    """plot_skip_first_sentence (default true): leave out the first sentence of a longer text."""
    value = config.get('plot_skip_first_sentence')
    return True if value is None else bool(value)


def is_plot_attribute(config, attribute):
    """True for an attribute (a YAML key or an LLM-proposed name) that asks about the plot: it matches the dataset's
    plot_attribute_pattern (unset: no attribute is a plot attribute)."""
    pattern = config.get('plot_attribute_pattern')
    return bool(pattern) and bool(re.search(pattern, str(attribute), re.I))


def _rng(config, purpose):
    """A new generator per purpose (each purpose is drawn once per conversation; utils.opening._rng)."""
    return random.Random(f"{config.get('seed')}|{llm_calls.rng_key(config)}|{purpose}")


def fragments(text, max_words=DEFAULT_MAX_WORDS, skip_first=False):
    """The text cut into sentences; a sentence longer than max_words words is cut further into clauses (at ';',
    a dash, or ', and / but / while / when /...'). Empty pieces and pieces of fewer than 4 words are left out.
    skip_first (plot_skip_first_sentence): a text of two or more sentences gives no piece of its first sentence,
    which usually sums up the whole story; one whose other sentences give no piece keeps it. A one-sentence text
     is cut into clauses and gives the clauses after the first (of 4 words or more); without one it is cut
    before a subordinating conjunction (when, while, after, as, until, before, because,...) and gives the
    parts after the first (of 4 words or more); when it cannot be cut either way, it gives no piece: the plot facet
    is not offered (free takes another facet, static / adaptive answer with plot_forgotten_replies)."""
    sentences = [s for s in _SENTENCE.split(str(text or '').strip()) if s.strip()]
    if skip_first and len(sentences) > 1:
        rest = fragments(' '.join(sentences[1:]), max_words)
        if rest:
            return rest
    if skip_first and len(sentences) == 1:
        clauses = [p.strip(' ,;') for p in _CLAUSE.split(sentences[0]) if p]
        out = [c for c in clauses[1:] if len(c.split()) >= 4]
        if not out:
            out = [c for c in conjunction_parts(sentences[0])[1:] if len(c.split()) >= 4]
        return out
    out = []
    for sentence in sentences:
        pieces = [sentence]
        if len(sentence.split()) > max_words:
            pieces = [p for p in _CLAUSE.split(sentence) if p]
        out += [p.strip(' ,;') for p in pieces if len(p.split()) >= 4]
    return out


def conjunction_parts(sentence):
    """The sentence cut before each subordinating conjunction of _CONJUNCTIONS (lowercase, not the first word):
    "A man wakes up when his house is on fire" -> ["A man wakes up", "when his house is on fire"]."""
    words = str(sentence or '').split()
    cuts = []
    for i in range(1, len(words)):
        w = words[i].lower().strip('"\'(')
        if w not in _CONJUNCTIONS or words[i] != words[i].lower():
            continue
        if w == 'as':
            prev = words[i - 1].lower().strip(',;')
            rest = ' '.join(words[i + 1:i + 3]).lower()
            if prev in _NOT_AS_AFTER or any(rest == b or rest.startswith(b + ' ') for b in _NOT_AS_BEFORE):
                continue
        cuts.append(i)
    parts, start = [], 0
    for i in cuts:
        parts.append(' '.join(words[start:i]))
        start = i
    parts.append(' '.join(words[start:]))
    return [p.strip(' ,;') for p in parts if p.strip(' ,;')]


def _tokens(text):
    return _WORD.findall(str(text).lower().replace("'", '').replace('’', ''))


def ngrams(text, n):
    t = _tokens(text)
    return {tuple(t[i:i + n]) for i in range(len(t) - n + 1)}


def proper_nouns(text):
    """Capitalised words of the text that are not the first word of a sentence and not common words: names of
    people and places (lowercase)."""
    names = set()
    for sentence in _SENTENCE.split(str(text or '')):
        words = re.findall(r"[A-Za-z][A-Za-z'’-]*", sentence)
        for w in words[1:]:
            base = re.sub(r"['’]s$", '', w)
            if base[:1].isupper() and base.lower() not in _COMMON and len(base) > 1:
                names.add(base.lower())
    return names


def leaks(line, text, title, n=DEFAULT_NGRAM):
    """Why a user line gives the target away (empty when it does not): 'ngram' (shares a word n-gram with the
    text), 'proper_noun' (a capitalised word of the text that is not a sentence's first word nor a common word,
    written capitalised in the line), 'title', 'year', 'number' (four or more digits that are not a year: an item
    number)."""
    reasons = []
    if ngrams(line, n) & ngrams(text, n):
        reasons.append('ngram')
    # a name counts when the line writes it capitalised too ("Long Island", not "a long time")
    capitalised = {re.sub(r"['’]s$", '', w).lower() for w in re.findall(r"[A-Z][A-Za-z'’-]*", str(line))}
    if capitalised & proper_nouns(text):
        reasons.append('proper_noun')
    t = _tokens(title)
    if t and ' '.join(t) in ' '.join(_tokens(line)):
        reasons.append('title')
    if _YEAR.search(str(line)):
        reasons.append('year')
    if any(not _YEAR.fullmatch(n) for n in _NUMBER.findall(str(line))):
        reasons.append('number')
    return reasons


def paraphrase(config, client_chat, fragment, text, title, draw):
    """The user's vague, half-remembered mention of one plot fragment, or None when it still gives the target away
    after one rewrite (or the call failed). Counted: paraphrased, rewritten, kept / switched."""
    from utils.utils import P, phrase_group
    from utils.opening import item_noun
    rng = _rng(config, f'plot|{draw}')
    openers = phrase_group(config, 'plot_vague_openers') or ["I don't quite remember, but I think"]
    terms = text_terms(config)
    n = int(config.get('plot_check_ngram') or DEFAULT_NGRAM)
    llm_calls.note_plot('paraphrased')
    for attempt in (0, 1):
        prompt = P(config, 'plot_paraphrase_prompt', role_user=config.get('role_user', 'user'),
                   item_noun=item_noun(config), fragment=fragment, opener=rng.choice(openers),
                   detail_kind=terms['detail'], whole_kind=terms['whole'].format(item_noun=item_noun(config)))
        if attempt:
            prompt += '\n' + P(config, 'plot_paraphrase_retry')
        try:
            response = llm_calls.chat(client_chat, SITE, model=config['chat_model'],
                                      messages=[{'role': 'user', 'content': prompt}],
                                      temperature=0.8, max_tokens=60, seed=rng.randrange(2 ** 31))
            from utils.text_cleanup import unwrap_quotes
            line = unwrap_quotes(response.choices[0].message.content or '')   # 11-03 D4
        except Exception as e:
            llm_calls.fallback(SITE, e, None, config)
            line = ''
        reasons = leaks(line, text, title, n) if line else ['empty']
        if not reasons:
            llm_calls.note_plot('kept')
            return line
        if attempt == 0:
            llm_calls.note_plot('rewritten', reasons)
    llm_calls.note_plot('switched', reasons)
    return None


class Facets:
    """The facets one conversation reveals: drawn in a fixed order, one per answer turn, never twice."""

    def __init__(self, config, item_row, title, opening_category=None):
        self.config, self.row, self.title = config, item_row, title
        self.text = item_text(config, item_row)                     # fragments: the free part (text_end_pattern)
        self.check_text = _value(item_row, config.get('col_details')) or self.text   # checks: the whole text
        self.max_words = int(config.get('plot_fragment_max_words') or DEFAULT_MAX_WORDS)
        self.plot_pieces = fragments(self.text, self.max_words, skip_first=skip_first_sentence(config))
        self.opening_category = opening_category
        names = [f for f in facet_names(config) if self.available(f)]
        _rng(config, 'facets').shuffle(names)
        self.order, self.used, self.revealed, self.counted = names, [], [], set()
        self.current, self.plot_draws = None, 0
        self.tags = None                                            # premise_tags: once per conversation
        self.restated = False           # free: all facets said and restated once (then free_user_nothing_more, P3)
        self.nothing_more = False       # free: the user said there is nothing more to add (11-02 R3: no more questions)
        self.noun = _noun(config)

    def available(self, facet):
        if is_text_facet(facet):              # discovery: the premise is read from the whole text
            return bool(str(self.check_text or '').strip())
        return bool(self.facet_text(facet))

    def facet_text(self, facet):
        """What the user may say about a non-plot facet (None without a value)."""
        if facet == 'category':
            v = _value(self.row, self.config.get('col_category'))
            return f"The {_noun(self.config)} belongs to: {v}." if v else None
        if facet == 'era':                    # the decade part, never the exact year
            from utils.ranges import label_for
            label = label_for('release_year', _value(self.row, 'release_year'), self.config)
            return f"The {_noun(self.config)} is from the {label}." if label else None
        if facet == 'language':
            from utils.utils import target_language_name
            named = target_language_name(self.config, self.row)
            if named is not None:             # (free_target_language_field): the item's own language
                return f"Original language of the {_noun(self.config)}: {named}." if named else None
            v = _value(self.row, 'spoken_languages') or _value(self.row, 'original_language')
            return f"Language: {v.split(',')[0].strip()}." if v else None
        return None

    def next_turn(self):
        """The new facet of this answer turn (None when all are used)."""
        left = [f for f in self.order if f not in self.used]
        self.current = left[0] if left else None
        if self.current:
            self.used.append(self.current)
        return self.current

    def switch(self):
        """The plot facet failed: the next unused facet replaces it in this turn."""
        return self.next_turn()

    def fragment(self):
        """A plot fragment for this turn: drawn with the seed, the task and the draw number."""
        self.plot_draws += 1
        return _rng(self.config, f'fragment|{self.plot_draws}').choice(self.plot_pieces)

    def context(self, new_text=None):
        """The target context of the free-mode system prompt: what the user already said (the opening category and
        the facets revealed before) and the new facet."""
        parts = []
        if self.opening_category:
            parts.append(f"The user asked for: {self.opening_category}.")
        parts += self.revealed
        if new_text:
            parts.append(new_text)
        return ' '.join(parts)

    def reveal(self, facet, text):
        if facet not in self.counted:          # a rewrite of the same turn (utils.negation) is not a new reveal
            self.counted.add(facet)
            llm_calls.note_facet(facet)
        if text and text not in self.revealed:
            self.revealed.append(text)


def _value(row, key):
    if row is None or not key or key not in getattr(row, 'index', []):
        return None
    v = row.get(key)
    if v is None or (isinstance(v, float) and v != v) or str(v).strip().lower() in ('', 'nan', 'none'):
        return None
    return str(v).strip()


def _noun(config):
    from utils.opening import item_noun
    return item_noun(config)
