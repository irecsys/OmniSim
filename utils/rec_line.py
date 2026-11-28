"""Generate and validate recommendation lines using the configured chat model.

One call (site generate_recommendation_line) writes the whole recommendation turn: the title and, when a reason is
wanted (the rec_explanation draw; after a rejection with rec_reason_after_rejection), why it suits the user, from the
item's catalogue values (and, with rec_reason_requirements, the user's stated requirements it meets or not); after a
rejection with rejection_reaction it begins with a short reaction to it. It replaces the built-in template sentence
(rec_single_templates) and the separate explanation call.

The line is checked (problem); a failing line is made once more with rec_line_retry, then the caller's fallback (the
template-based fallback: the template sentence and, when a reason was wanted, the template explanation) is used. Counted in the run summary
(rc2_checks.generate_recommendation_line). The recommender sees only the dialogue and the catalogue (paper Eq. 2).
"""
import os
import re

from utils import llm_calls, ranges
from utils.dialogue import to_messages, without_chit_tag
from utils.text_cleanup import longest_first

SITE = 'generate_recommendation_line'
MAX_WORDS, MAX_SENTENCES = 45, 2
_SENTENCE_END = re.compile(r"[.!?]+(?=\s|$)")


def enabled(config):
    return str(config.get('rec_line_mode') or 'template').strip().lower() == 'llm' and int(config.get('rec_top_n', 1)) == 1


def used_lines(chat_history, n=8):
    """The recommender's lines of this conversation so far (the last n), without the chit-chat tag."""
    lines = [without_chit_tag(m.get('content') or '') for m in chat_history or () if m.get('role') == 'assistant']
    return [l for l in lines if l.strip()][-n:]


def _title_re(title):
    return r'(?<!\w)' + re.escape(str(title)) + r'(?!\w)'


def masked(text, titles):
    """The text with each of the titles (whole words, ignoring case, with the quotes or markdown around it) replaced
    by "it", longest first: the other-title, name and form checks look at the rest (pilot fix F1: "Human" in "Human
    Traffic", "Independence Day" in "Independence Day: Resurgence", "Donovan Echo" in "Donovan's Echo", the full stop
    of "vs." are not other titles, names or sentence ends)."""
    for t in sorted({str(t) for t in titles if t}, key=longest_first):
        text = re.sub(r'["“”«»*_]*' + _title_re(t) + r'["“”«»*_]*', 'it', str(text or ''), flags=re.I)
    return str(text or '')


def _strip_title(text, title):
    return re.sub(re.escape(str(title)), ' ', str(text or ''), flags=re.I) if title else str(text or '')


def opening(text, title=None):
    """The first two words (lowercase, letters only) of a line, the title left out."""
    words = re.findall(r"[a-z']+", _strip_title(text, title).lower().replace('’', "'"))
    return ' '.join(words[:2])


def _patterns(config, key):
    from utils.utils import load_prompts
    return [p for p in (load_prompts(config).get(key) or []) if isinstance(p, str) and p]


def _plain_values(text, backend, config, countries=False):
    """The catalogue's category values and value_names names written in lowercase ("US Western" -> "US western"):
    the name check does not take a genre or a language for part of a person's name (pilot fix F1). countries (after
    the fifth pilot, round2_pilot4): the production countries too ("Norway, Denmark" is not a name)."""
    words = set(_category_values(backend, config)) if backend is not None else set()
    words |= {str(n) for names in (config.get('value_names') or {}).values() for n in names.values()}
    if countries:
        words |= _country_names(backend, config)
    for w in sorted(words, key=len, reverse=True):
        text = re.sub(r'(?<!\w)' + re.escape(w) + r'(?!\w)', w.lower(), text, flags=re.I)
    return text


def _category_values(backend, config):
    from utils.retrieval.backend import lazy
    cat = config['col_category']
    return lazy(backend, 'rc2_category_values', lambda: sorted(
        {v.strip() for it in backend.items for v in str(it.get(cat) or '').split(',') if v.strip()}))


# pilot fix F1: a kind or a language named as one the item does NOT have ("in German rather than English", "without
# the mystery or romance elements") is not given to the item
_NEGATED = r"\b(?:without|no|not|never|isn't|aren't|wasn't|rather than|instead of|free of|avoid\w*|skip\w*)\b[^.!?;]{0,30}"


def _named(low, word, negations=True, negated=_NEGATED):
    """The word (lowercase, whole word, with a plural ending) is named in the lowercase text other than negated
    (negations False: named at all, negated or not). negated: the pattern of what comes before a negated word
    (_NEGATED; _NEGATED_T25 with fact_check_contrast)."""
    pattern = r'\b' + re.escape(word) + r'(?:s|es)?\b'
    return any(not (negations and re.search(negated + r'$', low[:m.start()].replace('’', "'")))
               for m in re.finditer(pattern, low))


# T25 A4 (fact_check_contrast, default false):
# the fact check also leaves a value alone after these negations, contrasts and concessions: "doesn't have the
# comedy", "though it lacks the comedy", "misses the mystery angle", "non-English dialogue", "since you don't want a
# drama", "distinct from grounded dramas", "instead of the 70s", "rather than the 80s"
_NEGATED_T25 = (r"\b(?:without|no|not|never|isn't|aren't|wasn't|weren't|doesn't|don't|didn't|does not|do not|"
                r"did not|lacks?|lacking|miss(?:es|ing)?|non|rather than|instead of|other than|unlike|distinct from|"
                r"free of|avoid\w*|skip\w*)\b[^.!?;]{0,30}")
# and a period dismissed right after it (the last item's or the user's point, not the item's): "the 50s vibe wasn't
# the right track", "1959 is way too old"
_DISMISSED = re.compile(r"^(?:\s+(?:vibe|era|feel|setting|period|style|stuff|thing|one|ones|pick|picks|movies?|"
                        r"films?))?\s+(?:(?:is|was|are|were)(?:n't|\s+not)\b|(?:is|was|are|were)\s+"
                        r"(?:(?:way|far|much|just|a bit|a little)\s+)?too\s+(?:old|new|recent|early|late|modern|"
                        r"dated)\b)", re.I)


def _contrasted(text, start, end):
    """T25 A4: the span text[start:end] (a period) follows a negation or contrast, or is dismissed right after."""
    t = str(text or '').replace('’', "'")
    return bool(re.search(_NEGATED_T25 + r'$', t[:start].lower()) or _DISMISSED.match(t[end:]))


def _periods(text):
    """(lo, hi, start, end) of each period the text names (ranges.mentioned_years, one mention at a time)."""
    return [(a, b, m.start(), m.end()) for m in ranges._MENTION.finditer(text or '')
            for a, b in ranges.mentioned_years(m.group(0))]


_CONCESSION = re.compile(r"\b(though|but|not|a bit|slightly|a little|than|instead|rather|n't)\b", re.I)


def fact_problem(config, text, item, backend, conceded=(), negations=True):
    """A quality the line gives the item that its catalogue values do not show: a period that does not hold its year,
    a category value it does not have, a value_names name (a language) other than its own. `conceded`: words of the
    user's requirements the item does not meet, which the line may name with a concession (plan 1.3). negations
    False: a kind or language named in a negation counts too (the development validation record counts the difference).
    T25 A4 (fact_check_contrast, default false): more negations, contrasts and concessions (_NEGATED_T25), and for
    periods also one dismissed right after it (_DISMISSED); off, the check when the option is disabled."""
    low = (text or '').lower()
    conceded = {str(w).lower() for w in conceded} if _CONCESSION.search(text or '') else set()
    contrast = bool(config.get('fact_check_contrast')) and negations
    negated = _NEGATED_T25 if contrast else _NEGATED
    year = ranges.value_of(item, 'release_year', config) if 'release_year' in item else None
    if year is not None and contrast:
        for a, b, start, end in _periods(text):
            if not a <= year <= b and not _conceded(low, conceded, (a, b)) and not _contrasted(text, start, end):
                return 'fact_year', f'{a}-{b}'
    elif year is not None:
        for a, b in ranges.mentioned_years(text):
            if not a <= year <= b and not _conceded(low, conceded, (a, b)):
                return 'fact_year', f'{a}-{b}'
    cat = config['col_category']
    have = {v.strip().lower() for v in str(item.get(cat) or '').split(',') if v.strip()}
    skip = {str(v).lower() for v in ((config.get('fact_check_skip_values') or {}).get(cat) or [])}
    if backend is not None:
        for value in _category_values(backend, config):
            v = value.lower()
            if v in have or v in skip:
                continue
            if _named(low, v, negations, negated) and v not in conceded:
                return 'fact_category', value
    for field, names in (config.get('value_names') or {}).items():
        own = names.get(str(item.get(field) or '').strip())
        for name in sorted(set(names.values()), key=str):        # T25: not in hash order (PYTHONHASHSEED)
            if own and str(name).lower() != str(own).lower() and _named(low, str(name).lower(), negations, negated):
                return 'fact_name', name
    return None


def _conceded(low, conceded, period):
    """A period the line names with a concession, for a requirement the item does not meet (plan 1.3): it meets
    the period of one of those requirements."""
    a, b = period
    return any(not (b < lo or a > hi) for w in conceded for lo, hi in ranges.mentioned_years(w))


def problem(config, text, title, item, used, backend=None, profile=None, extra_titles=(), conceded=(), unmet=(),
            rejection=None):
    """(reason, detail) of the first failed check, else None (plan 1.4, table of checks). After the fifth pilot
    (round2_pilot4): a catalogue value ("from India", "the United States of America") is not another title or a
    name, and in the reaction before the title (`rejection`: the user's rejection) the values and periods the user
    said are their point, not claims about the item (without_values, said_masked)."""
    p4 = pilot4(config)
    from utils.names import catalogue_text, item_text, unknown_names
    from utils.profiles import titles_allowed
    from utils.simulator import repeats_reason
    if not text or not text.strip():
        return 'empty', ''
    if len(re.findall(_title_re(title), text, re.I)) != 1:           # whole words: "V" is not every v
        return 'title', 'the title must be named exactly once'
    rest = masked(text, (title,) + tuple(extra_titles))
    if not titles_allowed(without_values(config, rest, backend) if p4 else rest, profile, backend, config,
                          extra=(title,) + tuple(extra_titles), determiners=True):
        return 'other_title', 'another title'
    if backend is not None:
        allowed = item_text(item) + ' | ' + ' | '.join(extra_titles) + ' | ' + catalogue_text(backend, config)
        names = unknown_names(_plain_values(rest, backend, config, countries=p4), allowed)
        if names:
            return 'name', ', '.join(sorted(names))
    if len(rest.split()) > MAX_WORDS or len(_SENTENCE_END.findall(rest.strip())) > MAX_SENTENCES or \
            re.search(r'^\s*[-*•]|\n\s*[-*•]|\*\*|#', text):
        return 'form', 'too long or not plain text'
    for p in _patterns(config, 'rec_line_overclaim_patterns'):
        if re.search(p, text, re.I):
            return 'overclaim', p
    for p in _patterns(config, 'rec_line_banned_patterns'):
        if re.search(p, text, re.I):
            return 'banned', p
    first = opening(text, title)
    if first and any(opening(u, title) == first for u in used):
        return 'opening', first
    if repeats_reason(_strip_title(text, title), [_strip_title(u, title) for u in used]):
        return 'repeat', ''
    bare = _strip_title(said_masked(config, text, title, rejection, backend) if p4 and rejection else text, title)
    for t in extra_titles:
        bare = _strip_title(bare, t)
    return claim_problem(bare, unmet) or fact_problem(config, bare, item, backend, conceded)


def claim_problem(text, unmet=()):
    """plan 1.3: the line names a requirement the item does not meet (its label, e.g. "highly rated", "late 80s")
    without a concession: ('unmet_claim', label), else None."""
    if _CONCESSION.search(text or ''):
        return None
    for label in unmet:
        if label and re.search(r'\b' + re.escape(str(label)) + r'\b', text or '', re.I):
            return 'unmet_claim', str(label)
    return None


_PROBLEM_TEXT = {'empty': 'it was empty', 'title': 'it must name "{title}" exactly once',
                 'other_title': 'it named another title; name only "{title}"',
                 'name': 'it named a person ({detail})', 'form': 'keep it to one or two short plain sentences',
                 'overclaim': 'do not promise that it fits', 'banned': 'it used a stock phrase; say it your own way',
                 'opening': 'it opened like an earlier line ("{detail}"); open differently',
                 'repeat': 'it repeats what you already said', 'fact_year': 'it gave the item a period it is not from',
                 'fact_category': 'it gave the item a kind it does not have ({detail})',
                 'fact_name': 'it gave the item a language it does not have ({detail})',
                 'unmet_claim': 'it claimed "{detail}", which the item does not have',
                 'not_engaged': 'begin by referring to what the user just said',
                 'promise': 'the reaction said what you will look for or switch to; only respond to what the user '
                            'said, then recommend',
                 'similar_to': 'say what the two share instead of the words "similar to"'}


def pattern_phrase(pattern):
    """The words a rec_line_banned_patterns pattern stands for ("\\bfits the bill\\b" -> "fits the bill"; a gap
    ".{0,80}" -> "..."), else None when it is not plain words."""
    text = re.sub(r'\\b|\^\\W\*|^\^|\$$', '', pattern)
    text = re.sub(r'\.(?:\{\d*,?\d*\}|[*+])', ' ... ', text)
    text = re.sub(r'\bi\b', 'I', ' '.join(text.split()))
    return None if re.search(r'[\\()\[\]{}|?*+^$]', text) else text


def banned_phrases(config):
    """The stock phrases of rec_line_banned_patterns (the prompts file, the list the check uses), quoted, for
    rec_line_banned_note."""
    phrases = (pattern_phrase(p) for p in _patterns(config, 'rec_line_banned_patterns'))
    return ', '.join(f'"{p}"' for p in phrases if p)


def generate(config, client_chat, item, chat_history, title, reason=True, reason_text=None, reaction=None,
             history_note=None, retry=None, notes=()):
    """One call: the recommendation line. reason_text: the reason block (rec_line_reason_block filled), else the
    plain block; reaction: the user's rejection just before (rec_line_after_rejection_block); history_note: a line
    allowing the similar liked title; retry: the rewrite note; notes: the round-2 notes (round2_notes; none with the
    round-2 switches off). '' when the call fails (counted fallback)."""
    from utils.utils import P, _ensure_complete, item_facts, item_summary, unwrap_quotes
    used = used_lines(chat_history)
    facts = item_summary(config, item)
    if reason:
        block = reason_text or P(config, reason_block_key(config), met='the item information above', unmet='-')
        if history_note:
            block = f'{block}\n{history_note}'
    else:
        block = P(config, 'rec_line_no_reason_block')
    react = P(config, 'rec_line_after_rejection_block', rejection=reaction) if reaction else ''
    if config.get('rec_line_shape_check') and pilot2(config):     # round 2, R1 after the second pilot
        prompt = P(config, 'rec_line_prompt_r1', title=title, reason_block=block, reaction_block=react,
                   item_fact_lines='\n'.join(f'- {f}' for f in item_facts(config, item)) or '- (none)',
                   used_lines='\n'.join(f'- {u}' for u in used) or '- (none yet)')
    else:
        prompt = P(config, 'rec_line_prompt', title=title, item_facts=facts, reason_block=block,
                   reaction_block=react, used_lines='\n'.join(f'- {u}' for u in used) or '- (none yet)')
    if config.get('rec_line_banned_in_prompt'):          # review of the pilot fixes: the stock phrases are named
        prompt = f"{prompt}\n{P(config, 'rec_line_banned_note', phrases=banned_phrases(config))}"
    for note in notes or ():
        prompt = f'{prompt}\n{note}'
    if retry:
        prompt = f'{prompt}\n{retry}'
    messages = [{'role': 'system', 'content': P(config, 'rec_line_system', role_bot=config.get('role_bot', 'recommender'))}]
    messages += to_messages(chat_history[-6:]) if chat_history else []
    messages.append({'role': 'user', 'content': prompt})
    try:
        response = llm_calls.chat(client_chat, SITE, model=config['chat_model'], messages=messages,
                                  temperature=temperature(config, 'rec_line', config.get('temp_rec_explain', 0.7)),
                                  max_tokens=90)
        return _ensure_complete(unwrap_quotes(response.choices[0].message.content.strip()))
    except Exception as e:
        return llm_calls.fallback(SITE, e, '', config)


def line(config, client_chat, item, chat_history, fallback, backend=None, profile=None, reason=True,
         reason_text=None, reaction=None, history_title=None, conceded=(), unmet=(), asked_fields=(), unmet_years=()):
    """The checked recommendation line (str), or fallback — the template-based fallback — after a rewrite that still fails.
    Round 2 (each behind its switch): asked_fields, the fields of the user's active constraints (R1); unmet_years,
    the year ranges the item does not meet (R3)."""
    from utils.utils import P
    title = str(item[config['col_title']])
    from utils.utils import history_note_key
    note = P(config, history_note_key(config), title=history_title) if (reason and history_title) else None
    extra = (history_title,) if history_title else ()
    used = used_lines(chat_history)
    notes = round2_notes(config, chat_history, backend, asked_fields, unmet_years, bool(reaction))
    if pilot5(config):          # after the sixth pilot: drawn once per line, the rewrites keep them
        notes += variety_notes(config, 'rec_line') + (variety_notes(config, 'rejection_reaction') if reaction else [])
    kw = dict(reason=reason, reason_text=reason_text, reaction=reaction, history_note=note, notes=notes)
    shapes = earlier_skeletons(config, chat_history, backend) if config.get('rec_line_shape_check') else ()

    said_titles = ()
    if pilot4(config) and backend is not None:   # a "title" the user said is their word ("North America")
        from utils.profiles import mentioned_titles
        said_titles = tuple(mentioned_titles(' '.join(m.get('content') or '' for m in chat_history or ()
                                                      if m.get('role') == 'user'), backend, config))

    def check(text):
        found = problem(config, text, title, item, used, backend, profile, extra + said_titles, conceded, unmet,
                        rejection=reaction if pilot4(config) else None)
        if not found and note and config.get('rec_history_note_varied') and re.search(r'\bsimilar to\b', text or '',
                                                                                    re.I):
            found = 'similar_to', ''                  # 1.5: the varied wording, not "similar to"
        if not found and reaction:                 # 1.1: the reaction refers to the rejection's point
            from utils.reaction import engages, last_shown, promises
            if not engages(config, _strip_title(text, title), reaction, last_shown(chat_history)):
                found = 'not_engaged', ''
            elif promises(config, reaction_part(text, title)):   # pilot fix F2: no promise of the next step
                found = 'promise', promises(config, reaction_part(text, title))
        if not found and config.get('rec_wording_check'):          # round 2, R3
            found = wording_problem(config, text, item, unmet_years)
        if not found and reaction and config.get('reaction_echo_check'):   # round 2, R2
            from utils.reaction import echo_check, last_shown, user_voice
            found = echo_check(config, reaction_part(text, title), reaction, backend, last_shown(chat_history))
            if not found and pilot3(config):       # after the third pilot: not in the user's voice
                found = user_voice(config, reaction_part(text, title))
        if not found and config.get('rec_line_shape_check'):       # round 2, R1
            found = shape_problem(config, text, title, backend, shapes, asked_fields, extra)
        return found
    tidy = config.get('rec_line_shape_check') and pilot2(config)    # after the second pilot: '" T"' -> '"T"'
    text = generate(config, client_chat, item, chat_history, title, **kw)
    text = tidy_title_quotes(text, title) if tidy else text
    llm_calls.note_rc2(SITE, 'checked')
    found = check(text)
    if not found:
        return text
    llm_calls.note_rc2(SITE, 'rewritten', [found[0]])
    said = problem_text(config, found[0], found[1], title, text)
    retry = P(config, 'rec_line_retry_v2', line=text, problem=said) if quoted_retry(config) else \
        P(config, 'rec_line_retry', problem=said)
    tries = [(text, said)]
    for k in range(rewrites(config)):
        if k:                       # after the fifth pilot: a second rewrite quotes both lines and their reasons
            llm_calls.note_rc2(SITE, 'rewritten_again', [found[0]])
            retry = retry_with_attempts(config, 'rec_line_retry_v4', tries)
        text = generate(config, client_chat, item, chat_history, title, retry=retry, **kw)
        text = tidy_title_quotes(text, title) if tidy else text
        found = check(text)
        if not found:
            llm_calls.note_rc2(SITE, 'kept')
            return text
        tries.append((text, problem_text(config, found[0], found[1], title, text)))
    llm_calls.note_rc2(SITE, 'fallback', [found[0]])
    return fallback()


def tidy_title_quotes(text, title):
    """'" Estranged"' -> '"Estranged"': spaces inside the quotes around the title (R1 after the second pilot; the
    model's reply had them)."""
    return re.sub(r'["“]\s*(' + _title_re(title) + r')\s*["”]', lambda m: f'"{m.group(1)}"', str(text or ''),
                  flags=re.I)


def reaction_part(text, title):
    """The part of a line after a rejection before the title (its reaction); the whole line when it has no title."""
    m = re.search(_title_re(title), str(text or ''), re.I)
    return str(text or '')[:m.start()] if m else str(text or '')


def requirements(config, cset, item):
    """plan 1.3 (rec_reason_requirements): (met, unmet, conceded, unmet_labels) for the reason: the user's stated
    requirements (the parser's active constraints, utils.constraint_match) the item meets and does not meet, as
    phrases; conceded: the words the line may name with a concession (fact check); unmet_labels: what it must not
    claim."""
    from utils.constraint_match import describe, match
    m = match(cset.active(), item, config)
    names = lambda e: [e['label']] if e.get('label') else [str(v) for v in (e['value'] if isinstance(
        e['value'], (list, tuple)) else [e['value']])]
    met = '; '.join(describe(e, config) for e in m['met']) or 'nothing they asked for is known yet'
    unmet = '; '.join(describe(e, config) for e in m['unmet'] if e['op'] != 'not_in') or '-'
    conceded = [w for e in m['unmet'] for w in names(e)]
    labels = [e['label'] for e in m['unmet'] if e.get('label')]
    return met, unmet, conceded, labels, m


# ---------------------------------------------------------------- fields and skeleton
# B.1 (R1) and F.1: the attribute fields a line names and the shape
# (skeleton) of a recommendation line. the development validation record measures with the same functions.

def _country_names(backend, config):
    """The names of the production countries: value_aliases.production_countries (keys and aliases) and the
    catalogue's own values."""
    names = set()
    for key, aliases in ((config.get('value_aliases') or {}).get('production_countries') or {}).items():
        names.add(str(key))
        names.update(str(a) for a in aliases or ())
    if backend is not None:
        from utils.retrieval.backend import lazy
        names.update(lazy(backend, 'rc2_country_values', lambda: sorted(
            {v.strip() for it in backend.items for v in str(it.get('production_countries') or '').split(',')
             if v.strip()})))
    return {n for n in names if n}


def _field_words(config, backend):
    """{field: [names]} of the fields with a closed set of values: the category column (its values and
    genre_variants), every value_names field, the production countries."""
    cat = config.get('col_category')
    out = {}
    if cat:
        words = set(_category_values(backend, config)) if backend is not None else set()
        words |= {str(k) for k in (config.get('genre_variants') or {})}
        out[cat] = words
    for field, names in (config.get('value_names') or {}).items():
        out[field] = {str(n) for n in names.values()}
    out['production_countries'] = _country_names(backend, config)
    return {f: sorted({w for w in ws if w}, key=longest_first) for f, ws in out.items() if ws}


def mentioned_fields(config, text, backend=None):
    """The attribute fields the text names (R1): the year field when it names a period (ranges.mentioned_years), a
    closed field when it names one of its values other than negated ("not a comedy"), the rating field when one of
    the prompts file's rec_line_field_patterns.<field> matches. A sorted list."""
    low = str(text or '').lower().replace('’', "'")
    found = set()
    if ranges.mentioned_years(text or ''):
        found.add(ranges.YEAR_FIELD)
    for field, words in _field_words(config, backend).items():
        if any(_named(low, w.lower()) for w in words):
            found.add(field)
    from utils.utils import load_prompts
    for field, patterns in (load_prompts(config).get('rec_line_field_patterns') or {}).items():
        if any(re.search(p, text or '', re.I) for p in patterns or ()):
            found.add(field)
    return sorted(found)


_SKELETON_TOKEN = re.compile(r"<[toya]>|[a-z0-9']+")


def skeleton(config, text, title, backend=None, other_titles=()):
    """The shape of a recommendation line (R1, plan B.1): in the first sentence that names the title, the title as
    <t>, other titles as <o>, periods as <y> and the values of the closed fields as <a> (a run of them as one); then
    at most two tokens before <t>, <t> and at most three after it. None when no sentence names the title.
    "Beyond is a 2014 sci-fi drama that..." -> "<t> is a <y> <a>"."""
    sentence = next((s for s in re.split(r'(?<=[.!?])\s+', str(text or '')) if re.search(_title_re(title), s, re.I)),
                    None)
    if sentence is None:
        return None
    s = re.sub(_title_re(title), ' <t> ', sentence, flags=re.I)
    for t in sorted({str(t) for t in other_titles if t}, key=longest_first):
        s = re.sub(_title_re(t), ' <o> ', s, flags=re.I)
    s = ranges._MENTION.sub(' <y> ', s)
    for words in _field_words(config, backend).values():
        for w in words:
            s = re.sub(r'(?<![\w<])' + re.escape(w) + r'(?:s|es)?(?![\w>])', ' <a> ', s, flags=re.I)
    tokens = []
    for tok in _SKELETON_TOKEN.findall(s.lower().replace('’', "'")):
        if not (tok == '<a>' and tokens and tokens[-1] == '<a>'):
            tokens.append(tok)
    if '<t>' not in tokens:
        return None
    k = tokens.index('<t>')
    return ' '.join(tokens[max(0, k - 2):k + 4])


# ---------------------------------------------------------------- R1 and R3 checks
# B.1 (rec_line_shape_check) and B.3 (rec_wording_check). The switches are
# read only here and in line; off, nothing below runs and the prompt is the one of the.

def _title_sentence(text, title):
    return next((s for s in re.split(r'(?<=[.!?])\s+', str(text or '')) if re.search(_title_re(title), s, re.I)), '')


def earlier_skeletons(config, chat_history, backend=None):
    """The skeletons of the recommender's earlier recommendation lines of this conversation (the title of each: the
    first quoted span of the turn, as utils.simulator._recommended_titles reads them)."""
    from utils.profiles import _QUOTED
    out = []
    for m in chat_history or ():
        if m.get('role') != 'assistant' or m.get('act') != 'recommend':
            continue
        text = without_chit_tag(m.get('content') or '')
        q = _QUOTED.search(text)
        s = skeleton(config, text, q.group(1).strip(), backend) if q else None
        if s:
            out.append(s)
    return out


_IS_A_SKELETON = re.compile(r"^<t> (?:is|was|'s) an?\b")


def shape_problem(config, text, title, backend=None, used_skeletons=(), asked_fields=(), extra_titles=()):
    """R1 (rec_line_shape_check): (reason, detail) of the first failed check, else None. Counted from the sentence
    that names the title on (the reaction part before it is the 1.1 reaction):
      title_is_a      the sentence begins with the title and "is a" / "is an" (also was / 's)
      too_many_fields more than rec_line_max_fields fields named (1 when the user has named none yet)
      unasked_field   a field the user has not asked about (asked_fields: the fields of the parser's active
                      constraints); when the user has named none yet, one of the year or the category is allowed
      same_shape      the skeleton of an earlier recommendation line of this conversation"""
    sentence = _title_sentence(text, title)
    if re.match(r'^\W*["“]?' + _title_re(title) + r'["”]?\s+(?:is|was|\'s)\s+an?\b', sentence, re.I):
        # after the fifth pilot, rec_line_title_is_a_once (default false): only a second "<title> is a" line fails
        if not (pilot4(config) and config.get('rec_line_title_is_a_once') and
                not any(_IS_A_SKELETON.match(s or '') for s in used_skeletons or ())):
            return 'title_is_a', ''
    part = str(text or '')[str(text or '').find(sentence):] if sentence else str(text or '')
    found = mentioned_fields(config, masked(part, (title,) + tuple(extra_titles)), backend)
    asked = set(asked_fields or ())
    limit = int(config.get('rec_line_max_fields', 2)) if asked else 1
    basic = {ranges.YEAR_FIELD, config.get('col_category')}
    # after the fifth pilot (round2_pilot4): the year or the kind is a basic fact the line may give even when the user
    # has asked about other things (still within the limit): "a comedy from 1999" for a user who asked for a comedy
    allowed = (asked | basic if pilot4(config) else asked) if asked else basic
    if len(found) > limit:
        return 'too_many_fields', ', '.join(found)
    unasked = [f for f in found if f not in allowed]
    if unasked:
        return 'unasked_field', ', '.join(unasked)
    shape = skeleton(config, text, title, backend, extra_titles)
    if shape and shape in set(used_skeletons or ()):
        return 'same_shape', shape
    return None


def wording_problem(config, text, item=None, unmet_years=()):
    """R3 (rec_wording_check): ('meta', word) for one of rec_wording_meta_patterns ("criteria", "requirement"), or
    ('small_gap', phrase) for one of rec_line_small_gap_patterns ("a bit later") while the item's year is more than
    small_gap_years (dataset config) outside every unmet year range (unmet_years: [(lo, hi)]), else None."""
    for p in _patterns(config, 'rec_wording_meta_patterns'):
        m = re.search(p, text or '', re.I)
        if m:
            return 'meta', m.group(0)
    gap = config.get('small_gap_years')
    year = ranges.value_of(item, ranges.YEAR_FIELD, config) if item is not None and ranges.YEAR_FIELD in item else None
    if gap is None or year is None or not unmet_years:
        return None
    off = min(0 if lo <= year <= hi else min(abs(year - lo), abs(year - hi)) for lo, hi in unmet_years)
    if off <= float(gap):
        return None
    extra = _patterns(config, 'rec_line_small_gap_patterns_v2') if pilot2(config) else []
    for p in _patterns(config, 'rec_line_small_gap_patterns') + extra:
        m = re.search(p, text or '', re.I)
        if m:
            return 'small_gap', m.group(0)
    return None


def problem_text(config, reason, detail, title, line=None):
    """The rewrite note of a failed check: the 's _PROBLEM_TEXT, or the prompts file's
    rec_line_shape_problems / rec_wording_problems / reaction_echo_problem for the round-2 checks. After the second
    pilot (quoted_retry): every reason from the prompts file (rec_line_problems, reaction_echo_problems_v2), a pattern
    detail given as the words of the line it matched."""
    from utils.utils import load_prompts
    prompts = load_prompts(config)
    if quoted_retry(config):
        detail = matched(detail, line)
        if pilot4(config) and reason in (prompts.get('rec_line_shape_problems_v4') or {}):
            if reason in ('unasked_field', 'too_many_fields'):
                names = {**(config.get('item_attributes') or {}), ranges.YEAR_FIELD: 'year'}
                detail = ', '.join(str(names.get(f.strip(), f.strip())) for f in str(detail).split(','))
            return str(prompts['rec_line_shape_problems_v4'][reason]).format(
                detail=detail, max_fields=config.get('rec_line_max_fields', 2), title=title)
        if reason in ('echo', 'echo_long'):
            return str((prompts.get('reaction_echo_problems_v2') or {}).get(reason) or reason).format(
                detail=detail, max_words=config.get('reaction_echo_max_words', 16))
        text = (prompts.get('rec_line_problems') or {}).get(reason)
        if text:
            return str(text).format(title=title, detail=detail)
    if reason in _PROBLEM_TEXT:
        return _PROBLEM_TEXT[reason].format(title=title, detail=detail)
    if reason == 'echo':
        return str(prompts.get('reaction_echo_problem') or '').format(detail=detail)
    for key in ('rec_line_shape_problems', 'rec_wording_problems'):
        text = (prompts.get(key) or {}).get(reason)
        if text:
            return str(text).format(detail=detail, max_fields=config.get('rec_line_max_fields', 2), title=title)
    return reason


def round2_notes(config, chat_history, backend=None, asked_fields=(), gap_years=None, reaction=False):
    """The notes the round-2 switches add to rec_line_prompt (shape, wording, echo after a rejection), in order."""
    from utils.utils import P
    notes = []
    if config.get('rec_line_shape_check'):
        shapes = earlier_skeletons(config, chat_history, backend)
        key = 'rec_line_shape_note' if asked_fields else 'rec_line_shape_note_no_fields'
        notes.append(P(config, key, max_fields=config.get('rec_line_max_fields', 2),
                       earlier_shapes='; '.join(f'"{s}"' for s in shapes) or 'none yet'))
    if config.get('rec_wording_check'):
        notes.append(P(config, 'rec_wording_note'))
        if gap_years and config.get('small_gap_years') is not None:
            notes.append(P(config, 'rec_line_gap_note', years=config.get('small_gap_years')))
    if reaction and config.get('reaction_echo_check'):
        notes.append(echo_note(config))
    return notes


def echo_note(config):
    """R2's note in the reaction prompt and in rec_line_prompt after a rejection: reaction_echo_note, after the second
    pilot reaction_echo_note_v2, after the third reaction_echo_note_v3 (no example words to copy)."""
    from utils.utils import P
    if pilot3(config):
        return P(config, 'reaction_echo_note_v3', max_words=config.get('reaction_echo_max_words', 16))
    return P(config, 'reaction_echo_note_v2' if pilot2(config) else 'reaction_echo_note')


# ---------------------------------------------------------------- after the second pilot
# (before the experiment; accepted changes):
# round2_pilot2 (default true) is read only where a round-2 switch is on, so G0 (the baseline settings) and default generation
# are unchanged; false = the basic wording checks.

def pilot2(config):
    """round2_pilot2: the changes after the second pilot (where a round-2 switch is on)."""
    return bool(config.get('round2_pilot2', True))


# after the third pilot: round2_pilot3
# (default true, with round2_pilot2), read only where a round-2 switch is on; false = the round-2 behaviour of a02286f.

def pilot3(config):
    """round2_pilot3: the changes after the third pilot (where a round-2 switch is on)."""
    return pilot2(config) and bool(config.get('round2_pilot3', True))


def pilot4(config):
    """round2_pilot4: the changes after the fifth pilot (11-10). True only where a round-2 switch is on (round2_on):
    some of them sit in checks template-based generation also uses (the recommendation line's problem, its rewrites)."""
    return pilot3(config) and bool(config.get('round2_pilot4', True)) and round2_on(config)


def pilot5(config):
    """round2_pilot5: the changes after the sixth pilot (11-10, the wording repeated across conversations). True only
    where a round-2 switch is on (pilot4 holds round2_on); false = the behaviour of 541e20b."""
    return pilot4(config) and bool(config.get('round2_pilot5', True))


def variety(config):
    """round2_variety (after the seventh pilot, 11-10): 0 = basic wording, 1 = level 1 (more intents, the longer overused list,
    round2_variety_note_v1), 2 = level 2 (level 1 + style examples), 3 = level 3 (level 2 + higher temperatures). Read only with pilot5
    (round 2 only), else 0."""
    return int(config.get('round2_variety', 0) or 0) if pilot5(config) else 0


def _site_list(config, key, site, v1_key):
    """The list of a prompts-file key for `site`; with level 1 or later the level 1 key's list when it has one for the site."""
    from utils.utils import load_prompts
    prompts = load_prompts(config)
    if variety(config) >= 1 and (prompts.get(v1_key) or {}).get(site):
        return [str(x) for x in prompts[v1_key][site] if x]
    return [str(x) for x in ((prompts.get(key) or {}).get(site) or ()) if x]


def intent_note(config, site):
    """After the sixth pilot: the speaking-intent note of one call at `site` (rec_line, rejection_reaction, qa_ack):
    an intent of round2_intents.<site> (prompts file; what to do, never the words; level 1: round2_intents_v1) drawn with
    llm_calls.bag_draw from the stream round2_intent:<site>, in round2_intent_note. None when pilot5 is off or the
    site has no intents."""
    from utils.utils import P
    intents = _site_list(config, 'round2_intents', site, 'round2_intents_v1')
    if not pilot5(config) or not intents:
        return None
    return P(config, 'round2_intent_note', intent=intents[llm_calls.bag_draw(config, f'round2_intent:{site}',
                                                                              len(intents))])


def overused_note(config, site):
    """After the sixth pilot: the note naming the wording that many conversations of the pilot used at `site`
    (round2_overused.<site>, prompts file; level 1: round2_overused_v1; to avoid, in the prompt only, not a check). None
    when off or empty."""
    from utils.utils import P
    phrases = _site_list(config, 'round2_overused', site, 'round2_overused_v1')
    if not pilot5(config) or not phrases:
        return None
    return P(config, 'round2_overused_note', phrases=', '.join(f'"{p}"' for p in phrases))


def variety_note(config, site):
    """level 1 or later: round2_variety_note_v1.<site> (how a person would say it), else None."""
    from utils.utils import load_prompts
    if variety(config) < 1:
        return None
    note = (load_prompts(config).get('round2_variety_note_v1') or {}).get(site)
    return str(note) if note else None


_STYLE = {}


def style_examples(config):
    """{site: [lines]} of round2_style_examples_file (level 2; prepared offline). A missing file
    is an error: a level 2 / level 3 run never goes on without its examples (the driver refuses to start too)."""
    import yaml
    path = str(config.get('round2_style_examples_file') or '')
    full = path if os.path.isabs(path) else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                         path)
    if full not in _STYLE:
        if not path or not os.path.exists(full):
            raise FileNotFoundError(f'round2_style_examples_file {path!r} is missing (round2_variety >= 2): '
                                    f'set it to the bundled configs/prompts/round2_style_examples.yaml or a compatible prepared pool')
        with open(full, encoding='utf-8') as f:
            data = yaml.safe_load(f) or {}
        _STYLE[full] = {k: [str(x) for x in v if x] for k, v in data.items() if k != 'meta' and isinstance(v, list)}
    return _STYLE[full]


def style_note(config, site):
    """level 2 or later: two different lines of the style examples of `site` in round2_style_note, drawn with
    llm_calls.bag_draw from the stream round2_style:<site> (without replacement within a conversation), else None."""
    from utils.utils import P
    if variety(config) < 2:
        return None
    lines = style_examples(config).get(site) or []
    if len(lines) < 2:
        return None
    first = llm_calls.bag_draw(config, f'round2_style:{site}', len(lines))
    second = llm_calls.bag_draw(config, f'round2_style:{site}', len(lines))
    if second == first:                                     # a new round of the bag began with the same line
        second = llm_calls.bag_draw(config, f'round2_style:{site}', len(lines))
    return P(config, 'round2_style_note', first=lines[first], second=lines[second])


def variety_notes(config, site):
    """[intent note, overused note, level 1 note, level 2 style note] of one call at `site`, the ones that apply (none when
    pilot5 is off; the last two only with round2_variety)."""
    notes = [intent_note(config, site), overused_note(config, site), variety_note(config, site)]
    if site in ('rec_line', 'rejection_reaction'):
        notes.append(style_note(config, site))
    return [n for n in notes if n]


def temperature(config, site, default):
    """level 3: the higher temperature of the recommendation line / the rejection reaction
    (round2_v3_rec_line_temperature, round2_v3_reaction_temperature), else `default` (the value before)."""
    key = {'rec_line': 'round2_v3_rec_line_temperature', 'rejection_reaction': 'round2_v3_reaction_temperature'}[site]
    if variety(config) >= 3 and config.get(key) is not None:
        return float(config.get(key))
    return default


def rewrites(config):
    """How many rewrites a failed recommendation line or Q(a) line gets: 1, after the fifth pilot (round2_pilot4)
    round2_max_rewrites (2)."""
    return max(1, int(config.get('round2_max_rewrites', 2))) if pilot4(config) else 1


def retry_with_attempts(config, key, tries):
    """The rewrite request after more than one failed line (after the fifth pilot): every earlier line with the reason
    it was not used ({attempts})."""
    from utils.utils import P
    return P(config, key, attempts='\n'.join(f'{k + 1}. "{line}": {why}' for k, (line, why) in enumerate(tries)))


def without_values(config, text, backend=None):
    """The text with the names of the catalogue values (closed fields, countries, their other names) blanked: a
    title that is also a value name ("India", "America", "South") is the value there (after the fifth pilot)."""
    from utils.reaction import _value_names
    for rx, _ in _value_names(config, backend):
        text = rx.sub(lambda m: ' ' * len(m.group(0)), str(text or ''))
    return str(text or '')


def said_masked(config, text, title, rejection, backend=None):
    """The line with, in its reaction before the title, the catalogue values and periods the rejection also names
    blanked: there they say back the user's point ("Less drama and more of a thriller."), they are not claims about
    the item; the part from the title on is unchanged (after the fifth pilot)."""
    from utils.reaction import _value_names, named_values
    head = reaction_part(text, title)
    if not head or head == str(text or ''):
        return str(text or '')
    said = named_values(config, rejection, backend)[0]
    for rx, gid in _value_names(config, backend):
        if gid in said:
            head = rx.sub(lambda m: ' ' * len(m.group(0)), head)
    periods = set(ranges.mentioned_years(rejection or ''))
    head = ranges._MENTION.sub(lambda m: ' ' * len(m.group(0)) if set(ranges.mentioned_years(m.group(0))) <= periods
                               else m.group(0), head)
    return head + str(text)[len(reaction_part(text, title)):]


def round2_on(config):
    """A round-2 switch is on: R1-R3 or question_mode llm_ack (G1-G3; disabled for template-only generation)."""
    return bool(config.get('rec_line_shape_check') or config.get('reaction_echo_check') or
                config.get('rec_wording_check') or
                str(config.get('question_mode') or 'pool').strip().lower() == 'llm_ack')


def quoted_retry(config):
    """The rewrite request of the recommendation line and of the reaction quotes the rejected line and gives the
    reason from the prompts file (rec_line_retry_v2, rejection_reaction_retry_v2): round2_pilot2 with one of R1-R3 on."""
    return pilot2(config) and bool(config.get('rec_line_shape_check') or config.get('reaction_echo_check') or
                                   config.get('rec_wording_check'))


def reason_block_key(config):
    """rec_line_reason_block, or with R3 on after the second pilot rec_line_reason_block_r3 (its example does not
    call a year "a bit later", which R3 stops)."""
    return 'rec_line_reason_block_r3' if config.get('rec_wording_check') and pilot2(config) else \
        'rec_line_reason_block'


def matched(detail, line):
    """A check's detail that is a pattern (overclaim, banned, promise) as the words of the line it matches; else the
    detail."""
    if line and detail and re.search(r'[\\()\[\]|?*+]', str(detail)):
        try:
            m = re.search(str(detail), str(line).replace('’', "'"), re.I)
        except re.error:
            m = None
        if m and m.group(0).strip():
            return m.group(0).strip()
    return detail
