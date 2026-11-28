"""Generate attribute questions that acknowledge the user's preceding answer.

One call (site attribute_question_ack, its request seeds use a separate stream). Its
input is the recommender's side only (paper Eq. 2): the dialogue so far and the attribute's natural-language name; no
target, no catalogue value. Right after a rejection the 1.1 reaction (utils.reaction) already takes it up, so the line
is the question only (attribute_question_plain_prompt).

The line is checked (problem); a failing line is made once more with attribute_question_ack_retry, then the pool's
question (the caller's fallback, the line the run would have used without Q(a)) is used. Counted in the run summary
(rc2_checks.attribute_question_ack: checked, rewritten, kept, fallback, reasons).

After the second pilot (round2_pilot2, "full b1"):
only a list of three or more in the question is a listing ("X or Y" passes); the take-up counts other names of a value
(value_aliases, genre_variants), a common stem and ack_take_up_equivalents as the same word, and a short value such as
"US" is kept; naming what the user said in other words is not leading; a copied run of value words and a title or
name the user said are allowed; the rewrite request quotes the line, gives the reason and keeps the take-up
(attribute_question_ack_retry_v2).

After the third pilot (round2_pilot3): the words
before the question must not promise what the recommender will pick or find (promise: reaction_promise_patterns and
ack_promise_patterns).

After the sixth pilot (round2_pilot5): the line
takes the user's line up only after an answer about a field that is not a catalogue field (take_up; a catalogue
value, a pass or the opening request gets the question alone, counted no_take_up); a take-up gets a speaking intent and
the overused wording to avoid (rec_line.variety_notes); the question asks the user's taste in everyday words
(attribute_question_wording_note_v5; wording: a fact question or a rare word is rewritten).
"""
import re

from utils import llm_calls, ranges
from utils.dialogue import to_messages
from utils.text_cleanup import longest_first

SITE = 'attribute_question_ack'
MAX_WORDS = 25
ACK_MAX_WORDS = 12        # the part before the question (night)
COPIED_RUN = 3            # words in a row copied from the user's last line
COPIED_RUN_V4 = 6         # after the fifth pilot (round2_pilot4): the shortest copy that fails (the take-up names what
                          # the user said; a copy of their whole clause, or a take-up with no word of its own, fails)
PASS_ACTS = ('pass',)


def enabled(config):
    """question_mode llm_ack (adaptive only: the caller asks only there)."""
    mode = str(config.get('question_mode') or 'pool').strip().lower()
    if mode not in ('pool', 'llm_ack'):
        raise llm_calls.ConfigError(f"Config error: 'question_mode' must be pool or llm_ack; got "
                                    f"{config.get('question_mode')!r}. Please reconfigure.")
    return mode == 'llm_ack'


def _last_user(chat_history):
    for m in reversed(chat_history or ()):
        if m.get('role') == 'user':
            return m
    return None


def _split(text):
    """(the part before the question, the question): the question is the last sentence, ending with '?'."""
    text = str(text or '').strip()
    parts = re.split(r'(?<=[.!?])\s+', text)
    return ' '.join(parts[:-1]).strip(), (parts[-1] if parts else '')


def _tokens(text):
    return re.findall(r"[a-z0-9']+", str(text or '').lower().replace('’', "'"))


def _alias_groups(config):
    """The groups of names of one value (dataset config value_aliases: a value and its aliases; genre_variants: an
    adjective and its kind), longest first: US / USA / American / United States of America, animated / animation."""
    groups = [{str(c), *map(str, a or ())} for values in (config.get('value_aliases') or {}).values()
              for c, a in (values or {}).items()]
    groups += [{str(k), str(v)} for k, v in (config.get('genre_variants') or {}).items()]
    return [sorted((x for x in g if x.strip()), key=longest_first) for g in groups]


def _named_groups(config, text):
    """The alias groups the text names, each name matched as a whole (an all-capital name such as "US" with its case,
    so that "us" is not the country)."""
    found = set()
    for k, names in enumerate(_alias_groups(config)):
        for n in names:
            if re.search(r'(?<!\w)' + re.escape(n) + r'(?!\w)', str(text or ''), 0 if n.isupper() else re.I):
                found.add(k)
                break
    return found


def _stem(w):
    for suf in ('ingly', 'ing', 'ed', 'es', 'ian', 'ans', 'an', 's', 'e', 'a'):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            return w[:-len(suf)]
    return w


def said_text(config, user_text, backend=None):
    """The user's words plus the other names of what they said (value_aliases, genre_variants) and the catalogue
    value words sharing a stem of at least 6 letters with one of their words ("adventurous" -> Adventure), so that
    naming what they said in other words is not a leading value."""
    from utils.rec_line import _field_words
    words = set(_tokens(user_text))
    groups = _alias_groups(config)
    extra = {n for k in _named_groups(config, user_text) for n in groups[k]}
    for values in _field_words(config, backend).values():
        for v in values:
            for t in _tokens(v):
                if len(t) >= 6 and any(len(w) >= 6 and w[:6] == t[:6] for w in words):
                    extra.add(t)
    return f"{user_text} {' '.join(sorted(extra))}"


def echo_v4(config, before, user_line, backend=None):
    """After the fifth pilot (round2_pilot4): the take-up is meant to
    name what the user said, so a short copy of their words passes ("A big city setting sounds perfect."); it fails
    when it copies COPIED_RUN_V4 words or more of their line in a row, or when it is a fragment of their line with
    no content word of its own (COPIED_RUN words or more copied, every content word the user's: "English language
    films.", "Horror sounds good to me."); "English only." (no run copied) and "<what they said> it is." (the form of
    the user decision of 11-08, "Late 2000s it is.") pass."""
    from utils.reaction import _words
    copied = copied_run(before, user_line, COPIED_RUN_V4)
    if copied and not value_run(config, copied, backend):
        return 'echo', copied
    copied = copied_run(before, user_line)
    mine = _words(before)
    if copied and not value_run(config, copied, backend) and mine and mine <= _words(user_line) and \
            not re.search(r"\bit\s+is\W*$", before.strip(), re.I):
        return 'echo', ' '.join(_tokens(before))
    return None


def takes_up(config, before, user_line, prefix=False):
    """The part before the question shares a content word with the user's line, counting another name of the same
    value (value_aliases, genre_variants; "US" too, though shorter than a content word), a common stem (Canada /
    Canadian, prove / proving) and the words of one ack_take_up_equivalents group (prompts file: "reviews" /
    "ratings") as the same."""
    from utils.reaction import _words
    from utils.utils import load_prompts
    mine, theirs = _words(before), _words(user_line)
    if mine & theirs or _named_groups(config, before) & _named_groups(config, user_line):
        return True
    if {_stem(w) for w in mine} & ({_stem(w) for w in theirs} | theirs):
        return True
    if prefix and any(len(a) >= 5 and len(b) >= 5 and a[:5] == b[:5] for a in mine for b in theirs):
        return True                     # after the fifth pilot: a common start of five letters (moral / morality)
    for group in load_prompts(config).get('ack_take_up_equivalents') or []:
        hit = lambda t: any(re.search(p, t or '', re.I) for p in group)
        if hit(before) and hit(user_line):
            return True
    return False


def value_run(config, run, backend=None):
    """A copied run made only of catalogue value words, one-word names of a value (value_aliases, genre_variants),
    ack_value_run_words (prompts file: "the", "or", "late", "era",...), decades and the dataset's item noun ("a family
    feature", "the mid 80s", "European or British") names what the user asked for; it is not a copied sentence."""
    from utils.rec_line import _field_words
    from utils.utils import load_prompts
    words = {t for values in _field_words(config, backend).values() for v in values for t in _tokens(v)}
    words |= {n.lower() for g in _alias_groups(config) for n in g if len(_tokens(n)) == 1}
    words |= {t for x in load_prompts(config).get('ack_value_run_words') or [] for t in _tokens(x)}
    noun = _tokens(config.get('item_noun') or '')
    words |= set(noun) | {f"{w}s" for w in noun}
    return all(w in words or re.fullmatch(r"\d+s?", w) for w in str(run).split())


def leading_values(config, text, user_text, backend=None):
    """The catalogue values (a kind, a language, a country, a period) the question names that the user has not
    said: the recommender must not put a value in the user's mouth (plan C.1, the "leading" check)."""
    from utils.rec_line import _field_words, _named
    low, said = str(text or '').lower().replace('’', "'"), str(user_text or '').lower().replace('’', "'")
    adjectives = {str(k).lower() for k in config.get('genre_variants') or {}}
    found = []
    for words in _field_words(config, backend).values():
        for w in words:
            if w.lower() in adjectives:          # "dramatic", "historical": a manner of speaking, not a value
                continue
            if _named(low, w.lower(), negations=False) and not _named(said, w.lower(), negations=False):
                found.append(w)
    told = set(ranges.mentioned_years(user_text or ''))
    found += [f'{a}-{b}' for a, b in ranges.mentioned_years(text or '') if (a, b) not in told]
    return sorted(set(found))


def copied_run(text, source, n=COPIED_RUN):
    """The first run of n words of the text (lowercase, letters, digits, apostrophes) that is also in the source, or
    None."""
    split = lambda t: re.findall(r"[a-z0-9']+", str(t or '').lower().replace('’', "'"))
    words, plain = split(text), ' ' + ' '.join(split(source)) + ' '
    for k in range(len(words) - n + 1):
        if f" {' '.join(words[k:k + n])} " in plain:
            return ' '.join(words[k:k + n])
    return None


def _first_problem(config, text):
    """simulator._question_problem; after the second pilot its listing rule is LISTING_3PLUS on the question only."""
    from utils.line_checks import KNOWN_ITEM, LISTING_3PLUS
    from utils.rec_line import pilot2
    from utils.simulator import _question_problem
    if not pilot2(config):
        return _question_problem(config, text), ''
    from utils.utils import load_prompts
    if any(re.search(p, text.strip(), re.I) for p in load_prompts(config).get('attribute_question_meta_patterns') or []):
        return 'meta', ''
    m = LISTING_3PLUS.search(_split(text)[1])
    if m:
        return 'listing', m.group(0)
    return ('discovery' if KNOWN_ITEM.search(text) else None), ''


def problem(config, text, chat_history, used, backend=None, plain=False):
    """(reason, detail) of the first failed check, else None (after the second pilot, round2_pilot2: "full b1", see
    the module text)."""
    from utils.names import catalogue_text, unknown_names
    from utils.profiles import titles_allowed
    from utils.reaction import _words
    from utils.rec_line import _patterns, opening, pilot2, pilot3
    if not text or not text.strip():
        return 'empty', ''
    found = _first_problem(config, text)
    if found[0]:
        return found
    for p in _patterns(config, 'rec_wording_meta_patterns'):
        m = re.search(p, text, re.I)
        if m:
            return 'meta', m.group(0)
    v2 = pilot2(config)
    user_text = ' '.join(m.get('content') or '' for m in chat_history or () if m.get('role') == 'user')
    said_titles = ()
    if v2 and backend is not None:               # a title the user said is theirs, not one the recommender names
        from utils.profiles import mentioned_titles
        said_titles = tuple(mentioned_titles(user_text, backend, config))
    if not titles_allowed(text, None, backend, config, extra=said_titles):
        return 'title', ''
    known = (catalogue_text(backend, config) + (f' {user_text}' if v2 else '')) if backend is not None else ''
    from utils.rec_line import _plain_values, pilot4
    v4 = pilot4(config)
    if backend is not None and unknown_names(_plain_values(text, backend, config, countries=True) if v4 else text,
                                             known):        # Names already supplied by the user are allowed; value matching ignores case.
        return 'name', ''
    leading = leading_values(config, text, said_text(config, user_text, backend) if v2 else user_text, backend)
    if leading:
        return 'leading', ', '.join(leading)
    before, question = _split(text)
    if len(text.split()) > MAX_WORDS or text.count('?') != 1 or not question.rstrip('"\' ').endswith('?'):
        return 'form', ''
    last = _last_user(chat_history)
    if not plain and last is not None and last.get('act') not in PASS_ACTS:
        line = last.get('content') or ''
        if not (takes_up(config, before, line, prefix=v4) if v2 else _words(before) & _words(line)):
            return 'not_engaged', (line if v2 else '')
        # (night): not R2's thresholds (a take-up names what the user just said, "Late 2000s it
        # is."), but no run of COPIED_RUN words copied from the user's line and at most ACK_MAX_WORDS words
        if v4:                          # after the fifth pilot: echo_v4
            found = echo_v4(config, before, line, backend)
            if found:
                return found
        else:
            copied = copied_run(before, line)
            if copied and not (v2 and value_run(config, copied, backend)):
                return 'echo', copied
        if len(before.split()) > ACK_MAX_WORDS:
            return 'ack_long', ''
    if pilot3(config):                  # after the third pilot: the take-up promises nothing ("I will pick...")
        found = promise(config, before)
        if found:
            return 'promise', found
    from utils.rec_line import pilot5
    if pilot5(config):                  # after the sixth pilot: it asks the user's taste, in everyday words
        found = wording(config, question)
        if found:
            return found
    first = opening(text)
    if first and any(opening(u) == first for u in used):
        return 'opening', first
    return None


def wording(config, question):
    """After the sixth pilot (round2_pilot5): ('fact_question', words) when the question asks a fact about a film
    instead of the user's taste (attribute_question_fact_patterns: "When was this film released?"), ('rare_word',
    word) when it uses a word the prompts file lists as rare (attribute_question_rare_words: "tongue"); else None."""
    from utils.rec_line import _patterns
    plain = str(question or '').replace('’', "'")
    for p in _patterns(config, 'attribute_question_fact_patterns'):
        m = re.search(p, plain, re.I)
        if m:
            return 'fact_question', m.group(0).strip()
    for w in _patterns(config, 'attribute_question_rare_words'):
        m = re.search(rf'\b{re.escape(w)}\b', plain, re.I)
        if m:
            return 'rare_word', m.group(0)
    return None


def take_up(config, chat_history, after_rejection=False, value_answer=False):
    """Whether the line begins by taking up the user's last line. Right after a rejection never (the reaction does).
    After the sixth pilot (round2_pilot5) only when that line is worth a response: an answer (not a pass) to a
    question about an attribute that is not a catalogue field (value_answer False: story, setting, tone, journey);
    a catalogue value ("English only.") or a pass gets the question alone."""
    if after_rejection:
        return False
    from utils.rec_line import pilot5
    if not pilot5(config):
        return True
    last = _last_user(chat_history)
    return not value_answer and last is not None and last.get('act') == 'answer'


def promise(config, text):
    """After the third pilot (round2_pilot3): the words of the text that promise what the recommender will pick or
    find (reaction_promise_patterns, ack_promise_patterns; prompts file), else None."""
    from utils.rec_line import _patterns
    plain = str(text or '').replace('’', "'")
    for p in _patterns(config, 'reaction_promise_patterns') + _patterns(config, 'ack_promise_patterns'):
        m = re.search(p, plain, re.I)
        if m:
            return m.group(0).strip()
    return None


def _problem_text(config, reason, detail):
    from utils.rec_line import pilot2, pilot3
    from utils.utils import load_prompts
    prompts = load_prompts(config)
    texts = dict(prompts.get('attribute_question_ack_problems') or {})
    if pilot2(config):
        texts.update(prompts.get('attribute_question_ack_problems_v2') or {})
    if pilot3(config):
        texts.update(prompts.get('attribute_question_ack_problems_v3') or {})
    from utils.rec_line import pilot4
    if pilot4(config):
        texts.update(prompts.get('attribute_question_ack_problems_v4') or {})
    from utils.rec_line import pilot5
    if pilot5(config):
        texts.update(prompts.get('attribute_question_ack_problems_v5') or {})
    return str(texts.get(reason) or texts.get('other') or reason).format(detail=detail)


def generate(config, client_chat, chat_history, attribute, item_type, used, plain=False, retry=None, notes=()):
    """One call: the line. notes: after the sixth pilot the question-wording note and, with a take-up, the speaking
    intent and the overused wording (drawn once by question, the rewrites keep them)."""
    from utils.utils import P, _ensure_complete, unwrap_quotes
    last = _last_user(chat_history)
    key = 'attribute_question_plain_prompt' if plain else 'attribute_question_ack_prompt'
    prompt = P(config, key, attribute=attribute, item_type=item_type,
               last_user_line=(last.get('content') if last else '') or '',
               used_lines='\n'.join(f'- {u}' for u in used) or '- (none yet)')
    for note in notes or ():
        prompt = f'{prompt}\n{note}'
    if retry:
        prompt = f'{prompt}\n{retry}'
    messages = [{'role': 'system', 'content': P(config, 'attribute_question_ack_system',
                                                role_bot=config.get('role_bot', 'recommender'))}]
    messages += to_messages(chat_history) + [{'role': 'user', 'content': prompt}]
    try:
        response = llm_calls.chat(client_chat, SITE, model=config['chat_model'], messages=messages, temperature=0.7,
                                  max_tokens=70)
        return _ensure_complete(unwrap_quotes(response.choices[0].message.content.strip()))
    except Exception as e:
        return llm_calls.fallback(SITE, e, '', config)


def question(config, client_chat, chat_history, attribute, item_type, fallback, backend=None, after_rejection=False,
             value_answer=False):
    """The checked question (str), or fallback — the pool's question — after a rewrite that still fails.
    value_answer: the user's last line answered a question about a catalogue field (read after the sixth pilot only,
    take_up)."""
    from utils.rec_line import pilot5, used_lines, variety_notes
    from utils.utils import P
    used = used_lines(chat_history)
    plain = not take_up(config, chat_history, after_rejection, value_answer)
    notes = []
    if pilot5(config):                  # after the sixth pilot
        if plain and not after_rejection:
            llm_calls.note_rc2(SITE, 'no_take_up')
        notes = [P(config, 'attribute_question_wording_note_v5', attribute=attribute, item_type=item_type)]
        notes += [] if plain else variety_notes(config, 'qa_ack')
    kw = dict(plain=plain, notes=notes) if pilot5(config) else dict(plain=plain)
    text = generate(config, client_chat, chat_history, attribute, item_type, used, **kw)
    llm_calls.note_rc2(SITE, 'checked')
    found = problem(config, text, chat_history, used, backend, plain=plain)
    if not found:
        return text
    llm_calls.note_rc2(SITE, 'rewritten', [found[0]])
    from utils.rec_line import pilot2
    if pilot2(config):                  # after the second pilot: the line quoted, the take-up kept
        key = 'attribute_question_plain_retry_v2' if plain else 'attribute_question_ack_retry_v2'
        retry = P(config, key, line=text, problem=_problem_text(config, *found))
    else:
        retry = P(config, 'attribute_question_ack_retry', problem=_problem_text(config, *found))
    from utils.rec_line import retry_with_attempts, rewrites
    tries = [(text, _problem_text(config, *found))]
    for k in range(rewrites(config)):
        if k:                       # after the fifth pilot: a second rewrite quotes both lines and their reasons
            llm_calls.note_rc2(SITE, 'rewritten_again', [found[0]])
            retry = retry_with_attempts(config, 'attribute_question_plain_retry_v4' if plain else
                                        'attribute_question_ack_retry_v4', tries)
        text = generate(config, client_chat, chat_history, attribute, item_type, used, retry=retry, **kw)
        found = problem(config, text, chat_history, used, backend, plain=plain)
        if not found:
            llm_calls.note_rc2(SITE, 'kept')
            return text
        tries.append((text, _problem_text(config, *found)))
    llm_calls.note_rc2(SITE, 'fallback', [found[0]])
    return fallback()
