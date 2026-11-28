"""Generate reactions to rejected recommendations and accepted target items.

- rejection_reaction: a question right after a rejection begins with a short reaction written by the chat model (site
  generate_rejection_reaction) instead of a rejection_acknowledgements phrase. M1: always (rejection_reaction_ratio
  1.0; below 1 a draw of the stream rejection_reaction decides); the template draws (chit_chat, rejection_ack) are still
  made so the streams stay aligned. With rec_line_mode llm a recommendation right after a rejection begins with the
  reaction in the recommendation line itself (utils.rec_line), and the follow_up chit-chat is not called.
- acceptance_reaction: the closing after an acceptance uses chitchat_closing_item_v2 (plain, ties the title to what
  the user asked for) with checks; the call is the same one (generate_bot_closing_success).

Inputs: the dialogue and the catalogue values of the item just shown (paper Eq. 2), never the target. Checked;
a failing line is made once more, then the template-based fallback line is used; counted in the run summary (rc2_checks).
After the sixth pilot (round2_pilot5, round 2 only) the reaction before a question gets a speaking intent and the
overused wording to avoid (rec_line.variety_notes), the same for its rewrite.
"""
import re

from utils import llm_calls
from utils.dialogue import to_messages

SITE = 'generate_rejection_reaction'
MIN_WORDS, MAX_WORDS = 3, 15
CLOSING_MAX_WORDS = 25


def ratio_draw(config):
    """M1: whether this rejection gets a reaction (always at the default ratio 1.0; no draw then)."""
    ratio = float(config.get('rejection_reaction_ratio', 1.0))
    return ratio >= 1.0 or llm_calls.rng(config, 'rejection_reaction').random() < ratio


def _patterns(config, key):
    from utils.utils import load_prompts
    return [p for p in (load_prompts(config).get(key) or []) if isinstance(p, str) and p]


def _words(text):
    from utils.simulator import _reason_words
    return {w for w in _reason_words(text) if len(w) >= 3}


def rejection_with_reason(config, text):
    """The rejection is a reason written by the chat model, not one of the user_rejections templates."""
    from utils.utils import fill_phrase, phrase_group
    norm = lambda t: re.sub(r'[^a-z0-9]+', ' ', str(t or '').lower()).strip()
    from utils import user_variants
    templates = {norm(fill_phrase(config, t)) for t in user_variants.pool(
        config, 'user_rejections', phrase_group(config, 'user_rejections') or [])}
    return norm(text) not in templates


def engages(config, line, rejection, shown):
    """The line refers to the rejection's point: a content word shared with an LLM rejection reason or with the item
    just shown; any line for a template rejection (it has no point to refer to)."""
    if not rejection_with_reason(config, rejection):
        return True
    return bool(_words(line) & (_words(rejection) | _words(shown)))


def echo_problem(config, text, rejection):
    """round 2, R2 (reaction_echo_check; B.2): ('echo', detail) when the
    reaction says the user's rejection back: more than reaction_echo_max_shared of its content words (_words) are the
    rejection's, or more than reaction_echo_max_share of them (null, the default: not in effect), or three words in a row are copied from it; else None."""
    mine, theirs = _words(text), _words(rejection)
    shared = mine & theirs
    share = config.get('reaction_echo_max_share')
    if len(shared) > int(config.get('reaction_echo_max_shared', 2)) or \
            (share is not None and mine and len(shared) / len(mine) > float(share)):
        return 'echo', ', '.join(sorted(shared))
    words = re.findall(r"[a-z0-9']+", str(text or '').lower().replace('’', "'"))
    plain = ' ' + ' '.join(re.findall(r"[a-z0-9']+", str(rejection or '').lower().replace('’', "'"))) + ' '
    for k in range(len(words) - 2):
        if f" {' '.join(words[k:k + 3])} " in plain:
            return 'echo', ' '.join(words[k:k + 3])
    return None


def echo_problem_v2(config, text, rejection, backend=None):
    """R2 after the second pilot (round2_pilot2; "e2_16"): a reaction may name what the user asked
    for in their own words (catalogue values, periods, the item noun: ack_question.value_run); it fails when it is
    longer than reaction_echo_max_words (16), shares more than reaction_echo_max_shared (2) other content words with
    the rejection, names more than reaction_echo_max_values (2) of the rejection's catalogue values (a list of them
    restates the reason), or copies three words in a row that are not all value words; else None."""
    from utils.ack_question import _tokens, copied_run, value_run
    from utils.rec_line import _field_words
    words = str(text or '').split()
    if len(words) > int(config.get('reaction_echo_max_words', 16)):
        return 'echo_long', str(len(words))
    values = {t for vs in _field_words(config, backend).values() for v in vs for t in _tokens(v)}
    shared = {w for w in _words(text) & _words(rejection) if not value_run(config, w, backend)}
    if len(shared) > int(config.get('reaction_echo_max_shared', 2)):
        return 'echo', ', '.join(sorted(shared))
    said = set(_tokens(text)) & set(_tokens(rejection)) & values
    if len(said) > int(config.get('reaction_echo_max_values', 2)):
        return 'echo', ', '.join(sorted(said))
    mine = _tokens(text)
    for k in range(len(mine) - 2):
        run = ' '.join(mine[k:k + 3])
        if copied_run(run, rejection) and not value_run(config, run, backend):
            return 'echo', run
    return None


def _value_names(config, backend=None):
    """[(regex, value id)] of the catalogue values (rec_line._field_words) and their other names (value_aliases,
    genre_variants), longest first; the names of one value share its id, so "Sci-Fi" or "science fiction" is one
    value however many words it has. An all-capital name ("US") is matched with its case."""
    from utils.ack_question import _alias_groups
    from utils.rec_line import _field_words
    ids, spelled = {}, {}
    for field, values in _field_words(config, backend).items():
        for v in values:
            ids.setdefault(v.lower(), f'{field}:{v.lower()}')
            spelled.setdefault(v.lower(), v)
    variants = {str(k).lower() for k in config.get('genre_variants') or {}}
    for group in _alias_groups(config):
        known = [ids[n.lower()] for n in sorted(group, key=lambda n: n.lower() in variants) if n.lower() in ids]
        gid = known[0] if known else f'alias:{group[0].lower()}'
        for n in group:
            ids[n.lower()] = gid
            if n.isupper() or n.lower() not in spelled:
                spelled[n.lower()] = n
    out = []
    for low, gid in ids.items():
        name = spelled[low]
        words = re.findall(r"[A-Za-z0-9']+", name.replace('’', "'"))
        if words:
            rx = r"(?<![\w'])" + r'[\s\-]+'.join(map(re.escape, words)) + r"(?![\w'])"
            out.append((len(low), re.compile(rx, 0 if name.isupper() else re.I), gid))
    return [(rx, gid) for _, rx, gid in sorted(out, key=lambda x: -x[0])]


def named_values(config, text, backend=None):
    """(value ids, words) of the catalogue values the text names, each counted once (longest name first, names do
    not overlap), and the words of those names."""
    rest, ids, words = str(text or '').replace('’', "'"), set(), set()
    from utils.ack_question import _tokens
    for rx, gid in _value_names(config, backend):
        for m in rx.finditer(rest):
            ids.add(gid)
            words |= set(_tokens(m.group(0)))
        rest = rx.sub(lambda m: ' ' * len(m.group(0)), rest)
    return ids, words


def _field_name_words(config, text):
    """The words of the text that name a field without a closed set of values (rec_line_field_patterns: "audience
    score", "highly rated"): naming the field the user asked about is naming what they asked for."""
    from utils.ack_question import _tokens
    from utils.utils import load_prompts
    words = set()
    for patterns in (load_prompts(config).get('rec_line_field_patterns') or {}).values():
        for p in patterns or ():
            for m in re.finditer(p, str(text or ''), re.I):
                words |= set(_tokens(m.group(0)))
    return words


def echo_problem_v3(config, text, rejection, backend=None, shown=None):
    """R2 after the third pilot (round2_pilot3):
    e2_16 (echo_problem_v2) with the corrections found on the pilot's reactions. A catalogue value counts once however
    many words its name has ("sci-fi" is one value), and its other names are the same value; a value named after a
    contrast word (reaction_contrast_patterns: "rather than", "instead of", "not") that the item just shown has
    (`shown`, its catalogue summary) is the contrast ("rather than a drama"), not a restated want, and does not
    count; the words of a field the user named ("audience score") count as naming what they asked for, like the
    values; a run of three words copied in a row fails only when at least two of them are neither value words nor
    function words (the common words and reaction_echo_function_words: "from the late 2000s" names a period, "too slow
    and atmospheric" says the complaint back); and, since those corrections let the user's own clause through, more
    than reaction_echo_max_copied words copied in a row, whatever they are, fail ("Ah, something more in the action
    or science fiction realm.": nine). Fails: longer than
    reaction_echo_max_words; a copy longer than reaction_echo_max_copied; more than reaction_echo_max_shared other
    content words shared with the rejection; more than reaction_echo_max_values of the rejection's values; such a
    copied run; else None."""
    from utils.ack_question import _tokens, copied_run, value_run
    from utils.simulator import _REPEAT_STOP
    from utils.utils import load_prompts
    words = str(text or '').split()
    if len(words) > int(config.get('reaction_echo_max_words', 16)):
        return 'echo_long', str(len(words))
    from utils.rec_line import pilot4
    p4 = pilot4(config)
    function = set(_REPEAT_STOP) | {t for w in load_prompts(config).get('reaction_echo_function_words') or []
                                    for t in _tokens(w)}
    mine_ids, mine_value_words = named_values(config, text, backend)
    fields = _field_name_words(config, text) & _field_name_words(config, rejection)
    valueish = lambda w: w in mine_value_words or w in fields or value_run(config, w, backend)
    n_copied = int(config.get('reaction_echo_max_copied', 7)) + 1
    copied = copied_run(text, rejection, n_copied)
    # after the fifth pilot (round2_pilot4): a long copy made only of values, field words and function words names
    # what the user asked for ("a highly rated drama from the early 90s"); it is not their clause said back. The
    # whole copied run is judged ("... science fiction realm": realm)
    if copied and p4:
        copied = next((run for run in copied_runs(text, rejection, n_copied)
                       if not all(valueish(w) or w in function for w in run.split())), None)
    if copied:
        return 'echo', copied
    theirs_ids = named_values(config, rejection, backend)[0]
    shown_ids = set()
    if shown:
        hits = [m for p in _patterns(config, 'reaction_contrast_patterns') for m in [re.search(p, str(text), re.I)] if m]
        if hits:
            after = str(text)[min(m.start() for m in hits):]
            shown_ids = named_values(config, after, backend)[0] & named_values(config, shown, backend)[0]
    shared = {w for w in _words(text) & _words(rejection) if not valueish(w) and not (p4 and w in function)}
    if len(shared) > int(config.get('reaction_echo_max_shared', 2)):
        return 'echo', ', '.join(sorted(shared))
    said = (mine_ids & theirs_ids) - shown_ids
    if len(said) > int(config.get('reaction_echo_max_values', 2)):
        return 'echo', ', '.join(sorted(gid.split(':', 1)[1] for gid in said))
    mine, plain = _tokens(text), ' ' + ' '.join(_tokens(rejection)) + ' '
    for k in range(len(mine) - 2):
        run = mine[k:k + 3]
        if f" {' '.join(run)} " in plain and sum(not (valueish(w) or w in function) for w in run) >= 2:
            return 'echo', ' '.join(run)
    return None


def copied_runs(text, source, n):
    """The longest runs (n words or more) of the text's words (lowercase, letters, digits, apostrophes) that the
    source has in the same order."""
    split = lambda t: re.findall(r"[a-z0-9']+", str(t or '').lower().replace('’', "'"))
    words, plain = split(text), ' ' + ' '.join(split(source)) + ' '
    runs, k = [], 0
    while k <= len(words) - n:
        if f" {' '.join(words[k:k + n])} " in plain:
            end = k + n
            while end < len(words) and f" {' '.join(words[k:end + 1])} " in plain:
                end += 1
            runs.append(' '.join(words[k:end]))
            k = end
        else:
            k += 1
    return runs


def echo_check(config, text, rejection, backend=None, shown=None):
    """R2 (reaction_echo_check): echo_problem_v3 after the third pilot (round2_pilot3; `shown`: the catalogue summary
    of the item just shown), echo_problem_v2 after the second (round2_pilot2), else echo_problem (11-08)."""
    from utils.rec_line import pilot2, pilot3
    if pilot3(config):
        return echo_problem_v3(config, text, rejection, backend, shown)
    if pilot2(config):
        return echo_problem_v2(config, text, rejection, backend)
    return echo_problem(config, text, rejection)


def user_voice(config, text):
    """R2 after the third pilot: ('user_voice', words) when the reaction says the user's need in the user's voice ("I
    wanted an animated film,..."; reaction_user_voice_patterns, prompts file), else None."""
    plain = str(text or '').replace('’', "'")
    for p in _patterns(config, 'reaction_user_voice_patterns'):
        m = re.search(p, plain, re.I)
        if m:
            return 'user_voice', m.group(0).strip(' ,;:.!—–-')
    return None


def promises(config, text):
    """The reaction_promise_patterns pattern the text matches (it says what the recommender will look for or switch
    to next: "I'll pivot to...", "Shifting gears to..."; pilot fix F2), else None. Curly apostrophes count as
    straight ones."""
    plain = str(text or '').replace('’', "'")
    for p in _patterns(config, 'reaction_promise_patterns'):
        if re.search(p, plain, re.I):
            return p
    return None


def last_shown(chat_history):
    """The catalogue summary of the item shown in the last recommendation (kept on that turn), else its text."""
    for m in reversed(chat_history or ()):
        if m.get('role') == 'assistant' and m.get('act') == 'recommend':
            return m.get('shown') or m.get('content') or ''
    return ''


def problem(config, text, rejection, shown, used, backend=None, profile=None):
    """(reason, detail) of the first failed check of a reaction before a question, else None."""
    from utils.names import catalogue_text, unknown_names
    from utils.profiles import titles_allowed
    from utils.rec_line import opening
    from utils.simulator import repeats_reason
    if not text or not text.strip():
        return 'empty', ''
    n = len(text.split())
    if n < MIN_WORDS or n > MAX_WORDS or '?' in text or len(re.findall(r'[.!]+(?=\s|$)', text.strip())) > 1:
        return 'form', 'one short sentence, no question'
    if not titles_allowed(text, None, backend, config):
        return 'title', 'a title'
    if backend is not None and unknown_names(text, catalogue_text(backend, config)):
        return 'name', 'a person'
    first = (text.strip().split() or [''])[0].lower().strip('.,!-—')
    for p in _patterns(config, 'rejection_reaction_banned_openers'):
        if re.match(p, text.strip(), re.I):
            return 'banned', first
    # T25 A1 (reaction_overclaim_own, default false): the reaction's own promise patterns
    # (rejection_reaction_overclaim_patterns: no "definitely", which in a reaction stresses that the last item was
    # wrong, 6.3); off, the recommendation line's patterns when the option is disabled
    key = 'rejection_reaction_overclaim_patterns' if config.get('reaction_overclaim_own') else \
        'rec_line_overclaim_patterns'
    for p in _patterns(config, key):
        if re.search(p, text, re.I):
            return 'overclaim', p
    if promises(config, text):
        return 'promise', promises(config, text)
    if opening(text) and any(opening(u) == opening(text) for u in used):
        return 'opening', opening(text)
    if repeats_reason(text, used):
        return 'repeat', ''
    if not engages(config, text, rejection, shown):
        return 'not_engaged', ''
    if config.get('reaction_echo_check'):                       # round 2, R2
        from utils.rec_line import pilot3
        found = echo_check(config, text, rejection, backend, shown) or \
            (user_voice(config, text) if pilot3(config) else None)
        if found:
            return found
    if config.get('rec_wording_check'):                         # round 2, R3 (the meta words only)
        from utils.rec_line import wording_problem
        found = wording_problem(config, text)
        if found:
            return found
    return None


_PROBLEM_TEXT = {'empty': 'it was empty', 'form': 'write one short sentence of 3-15 words, with no question',
                 'title': 'it named a title', 'name': 'it named a person',
                 'banned': 'it opened with a stock word ("{detail}")', 'overclaim': 'do not promise anything',
                 'promise': 'it said what you will look for or switch to next; only respond to what the user said',
                 'opening': 'it opened like an earlier line ("{detail}")', 'repeat': 'it repeats what you said before',
                 'not_engaged': 'it did not refer to what the user said'}


def _problem_text(config, reason, detail, line=None):
    """The rewrite note of a failed reaction check (the round-2 reasons from the prompts file; after the second pilot,
    rec_line.quoted_retry, every reason: rejection_reaction_problems)."""
    from utils.rec_line import matched, problem_text, quoted_retry
    if quoted_retry(config):
        from utils.utils import load_prompts
        text = (load_prompts(config).get('rejection_reaction_problems') or {}).get(reason)
        if text:
            return str(text).format(detail=matched(detail, line))
        return problem_text(config, reason, detail, '', line)
    if reason in _PROBLEM_TEXT:
        return _PROBLEM_TEXT[reason].format(detail=detail)
    return problem_text(config, reason, detail, '')


def generate(config, client_chat, chat_history, rejection, shown, used, retry=None, notes=()):
    """One call: the reaction. notes: after the sixth pilot the speaking intent and the overused wording
    (rec_line.variety_notes; drawn once by the caller, the rewrite keeps them)."""
    from utils.utils import P, _ensure_complete, unwrap_quotes
    from utils.rec_line import echo_note, pilot2, pilot3, temperature
    # R2 on (round2_pilot2): rejection_reaction_prompt_r2, the user's own key word, not other words;
    # after the third pilot (round2_pilot3) rejection_reaction_prompt_r3: no sentence to copy, openings varied
    r2 = config.get('reaction_echo_check')
    key = 'rejection_reaction_prompt_r3' if r2 and pilot3(config) else \
        'rejection_reaction_prompt_r2' if r2 and pilot2(config) else 'rejection_reaction_prompt'
    prompt = P(config, key, rejection=rejection, shown_facts=shown,
               used_lines='\n'.join(f'- {u}' for u in used) or '- (none yet)')
    if r2:                                                      # round 2, R2
        prompt = f"{prompt}\n{echo_note(config)}"
    if config.get('rec_wording_check'):                         # round 2, R3
        prompt = f"{prompt}\n{P(config, 'rec_wording_note')}"
    for note in notes or ():
        prompt = f'{prompt}\n{note}'
    if retry:
        prompt = f'{prompt}\n{retry}'
    messages = [{'role': 'system', 'content': P(config, 'rejection_reaction_system',
                                                role_bot=config.get('role_bot', 'recommender'))}]
    messages += to_messages(chat_history[-6:]) + [{'role': 'user', 'content': prompt}]
    try:
        response = llm_calls.chat(client_chat, SITE, model=config['chat_model'], messages=messages,
                                  temperature=temperature(config, 'rejection_reaction',
                                                          config.get('temp_chitchat', 1.2)), max_tokens=40)
        return _ensure_complete(unwrap_quotes(response.choices[0].message.content.strip()))
    except Exception as e:
        return llm_calls.fallback(SITE, e, '', config)


def before_question(config, client_chat, chat_history, fallback, backend=None, profile=None):
    """The checked reaction to the rejection just before (a question follows), or fallback — a
    rejection_acknowledgements phrase, the template-based fallback line — after a rewrite that still fails."""
    from utils.rec_line import used_lines
    from utils.utils import P
    rejection = chat_history[-1].get('content') or ''
    shown, used = last_shown(chat_history), used_lines(chat_history)
    from utils.rec_line import pilot5, variety_notes
    kw = dict(notes=variety_notes(config, 'rejection_reaction')) if pilot5(config) else {}
    text = generate(config, client_chat, chat_history, rejection, shown, used, **kw)
    llm_calls.note_rc2(SITE, 'checked')
    found = problem(config, text, rejection, shown, used, backend, profile)
    if not found:
        return text
    llm_calls.note_rc2(SITE, 'rewritten', [found[0]])
    from utils.rec_line import quoted_retry, retry_with_attempts
    retry = P(config, 'rejection_reaction_retry_v2', line=text, problem=_problem_text(config, *found, text)) if \
        quoted_retry(config) else P(config, 'rejection_reaction_retry', problem=_problem_text(config, *found))
    tries = [(text, _problem_text(config, *found, text))]
    for k in range(rewrites(config)):
        if k:   # T25 B2: a further rewrite quotes every earlier reaction with the reason it was not used
            llm_calls.note_rc2(SITE, 'rewritten_again', [found[0]])
            retry = retry_with_attempts(config, 'rejection_reaction_retry_v4', tries)
        text = generate(config, client_chat, chat_history, rejection, shown, used, retry=retry, **kw)
        found = problem(config, text, rejection, shown, used, backend, profile)
        if not found:
            llm_calls.note_rc2(SITE, 'kept')
            return text
        tries.append((text, _problem_text(config, *found, text)))
    llm_calls.note_rc2(SITE, 'fallback', [found[0]])
    return fallback()


def check_t25(config):
    """T25 switches: reaction_overclaim_own and fact_check_contrast true or false,
    rejection_reaction_max_rewrites an integer of at least 1; anything else is a config error at start-up."""
    for key in ('reaction_overclaim_own', 'fact_check_contrast'):
        value = config.get(key, False)
        if not isinstance(value, bool):
            raise ValueError(f'{key} must be true or false, got {value!r}')
    n = config.get('rejection_reaction_max_rewrites', 1)
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError(f'rejection_reaction_max_rewrites must be an integer of at least 1, got {n!r}')


def rewrites(config):
    """T25 B2: how many rewrites a failed reaction gets, rejection_reaction_max_rewrites
    (system.yaml default 1, the reaction when the option is disabled; the quality preset 2)."""
    return max(1, int(config.get('rejection_reaction_max_rewrites', 1)))


def closing_problem(config, text, title, used):
    """(reason, detail) of a failed check of the acceptance closing (acceptance_reaction), else None; the title checks
    stay those of default behavior (in the simulator)."""
    from utils.simulator import repeats_reason
    if not text or len(text.split()) > CLOSING_MAX_WORDS:
        return 'form', 'at most 25 words'
    for p in _patterns(config, 'closing_flowery_patterns'):
        if re.search(p, text, re.I):
            return 'flowery', p
    if repeats_reason(text, used):
        return 'repeat', ''
    return None
