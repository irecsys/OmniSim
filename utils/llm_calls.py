"""
utils.llm_calls — the single entry point for chat / embedding calls of the dialogue run.

Every call site calls ``chat(client, site, **kwargs)`` / ``embed(client, site, **kwargs)`` instead of
``client.chat.completions.create(**kwargs)`` / ``client.embeddings.create(**kwargs)``. The kwargs, the return
value and the exceptions are exactly those of the client; the wrapper only counts, per call site, the calls and
the errors (into the record of the current conversation, or of the run when no conversation is active).
An error is marked with ``exc.omnisim_llm_site`` and re-raised unchanged.

The places that replace a failed call by fallback content call ``fallback(site, exc, value, config)``: one
WARNING (secrets masked), one count, and the fallback value is returned.

Conversations: ``simulate_free`` / ``simulate_adaptive`` are wrapped by ``@conversation``, which starts a fresh
record in the worker thread, and in ``finally`` merges it exactly once into the active ``RunSummary``. A
conversation stopped by an LLM / embedding error keeps its partial transcript as ``<tmp name>.aborted`` with a
``System: <ABORTED>...`` line. A saved conversation with fallbacks ends with a ``System: <FALLBACK>...`` line.

Run: ``run_simulation`` creates a ``RunSummary`` (``activate_run``); it is written to
``{outputs_folder}/{dataset}/{mode}/run_summary_{run_ts}.json`` and gives run.py its exit code (see RunSummary.exit_code).
Counted fallbacks alone do not make that exit code nonzero; inspect the summary counters.

Truncated replies: every chat reply's ``finish_reason`` is counted per site. ``length`` (cut off by max_tokens) logs a
WARNING and the call is made once more with twice the site's max_tokens; a second ``length`` raises ReplyTruncated,
which takes the site's usual error path (fallback content, or the conversation stops), so cut-off text never enters
the dialogue. A response without finish_reason (recorded or fake responses, the ThetaEdgeCloud client) counts as
'none' and is used as it is.

Dialogue call sites use these wrappers so errors and usage reach the run summary.
"""
import datetime
import functools
import inspect
import json
import logging
import os
import random
import re
import threading
from collections import Counter

logger = logging.getLogger(__name__)

# call site -> what it is; the names are the keys of the per-site counts
SITES = {
    # chat calls with fallback content (the 10 LLM fallbacks)
    'generate_chit_chat':                 'utils.generate_chit_chat',
    'generate_rejection_explanation':     'utils.generate_rejection_explanation',
    'generate_recommendation_explanation': 'utils.generate_recommendation_explanation',
    'generate_recommendation_line':       'rec_line.generate, the recommendation line with its reason (rc2 1.4)',
    'generate_rejection_reaction':        'reaction.generate, the reaction before a question after a rejection (rc2 1.1)',
    'generate_bot_closing_failed':        'utils.generate_bot_closing_failed',
    'generate_bot_closing_success':       'utils.generate_bot_closing_success (names the accepted item)',
    'rephrase_phrase':                    'utils.rephrase_phrase',
    'free_user_short_reply':              'utils.generate_user_responses_free_mode, short reply',
    'free_user_details_reply':            'utils.generate_user_responses_free_mode, detailed reply',
    'attribute_question':                 'simulator.simulate_adaptive, attribute question (static / adaptive)',
    'attribute_question_ack':             'ack_question.generate, the attribute question written from the dialogue '
                                          '(adaptive, question_mode llm_ack; rc2 round 2 Q(a))',
    'profile_likes_long':                 'profiles.describe, long-term preference description',
    'profile_likes_short':                'profiles.describe, short-term preference description',
    'parse_search_request':               'constraints.parse_search_request (constraints and query keywords)',
    'opening_category':                   'opening.category_from_text, tier-2 opening category (profile_model)',
    'plot_paraphrase':                    'plot.paraphrase, the user\'s vague mention of one plot fragment (a check '
                                          'failure or an error gives up the plot facet for the turn; kept for '
                                          'v2.3, not called in v2.1)',
    'plot_premise_tags':                  'plot.premise_tags, the target\'s 1-2 genre tags read from its whole text '
                                          '(discovery, step 1; a check failure or an error: retried once, then no '
                                          'tags)',
    # chat calls without fallback (an error stops the conversation)
    'opening_request':                    'opening.opening_request, the user\'s first turn (a check failure uses a '
                                          'template, an error stops the conversation)',
    'extract_candidate_attributes':       'utils.extract_attributes_for_asking, candidates (adaptive)',
    'filter_attributes':                  'utils.extract_attributes_for_asking, filter (adaptive)',
    'extract_attribute_value':            'utils.extract_attribute_value',
    'rephrase_attribute':                 'utils.rephrase_attribute_to_natural_language',
    'startup_check':                      'quick_start.run_simulation, connection test',
    # offline, not the dialogue run (the matching offline resources described in data/imdb_ext/README.md, profile_model; an error stops the script)
    'offline_attributes':                 'build_offline_files attributes, one item type\'s offline attributes',
    'offline_attribute_values':           'build_offline_files values, one target\'s offline attribute values',
    'offline_attributes_judge':           'build_offline_files judge, one item type\'s duplicates and display names',
    'offline_attributes_within':          'build_offline_files within, one item type\'s own duplicates and ranking',
    'phrase_variants':                    'build_phrase_variants, the variants of a phrase template (fifth batch B7)',
    'opening_request_pool':               'build_opening_requests, the first turns of one category (fifth batch B9)',
    'attribute_question_pool':            'build_attribute_questions, the questions about one attribute (fifth batch B11)',
    'pool_screen':                        'screen_phrase_pools, the LLM screen of up to 30 pool lines (fifth-batch review P2)',
    'style_examples':                     'build_style_examples, the style examples of the recommendation line and the '
                                          'rejection reaction (rc2 round 2 V2, after the seventh pilot)',
    # embedding calls (no fallback)
    'query_embedding':                    'simulator, query embedding before each retrieval',
    'question_pool_embedding':            'simulator._question_pool, attribute_order discriminative (tier 2 C4)',
}

_SECRET_ENV = ('AZURE_KEY', 'OPENAI_KEY', 'THETA_KEY', 'DEEPSEEK_KEY', 'GEMINI_KEY')
_extra_secret_env = set()                 # names added by register_secret_env (chat_api_key_env)
_SECRET_PATTERNS = [
    re.compile(r'(?i)\bbearer\s+[^\s\'",;]+'),
    re.compile(r'(?i)\b(api[-_]?key|access[-_]?token|token|authorization|key)\b(\s*[=:]\s*)[^\s\'",;&]+'),
    re.compile(r'\bsk-[A-Za-z0-9_\-]{6,}'),
]
MAX_MESSAGE = 300


def sanitize(message) -> str:
    """The text of an exception on one line, with keys masked (mask_secrets) and cut to MAX_MESSAGE characters."""
    text = mask_secrets(' '.join(str(message).split()))
    return text if len(text) <= MAX_MESSAGE else text[:MAX_MESSAGE - 3] + '...'


def register_secret_env(name):
    """Masks the value of one more environment variable from now on (the key named by chat_api_key_env)."""
    _extra_secret_env.add(name)


def mask_secrets(text) -> str:
    """Masks 'Bearer …', 'api-key=…' / 'key: …' style pairs, 'sk-…' tokens, and the values of the key environment
    variables (read from os.environ only to compare; never logged or written). Keeps line breaks (tracebacks)."""
    text = str(text)
    for name in _SECRET_ENV + tuple(sorted(_extra_secret_env)):
        value = os.environ.get(name)
        if value and len(value) >= 6:
            text = text.replace(value, '***')
    text = _SECRET_PATTERNS[0].sub('Bearer ***', text)
    text = _SECRET_PATTERNS[1].sub(lambda m: f'{m.group(1)}{m.group(2)}***', text)
    text = _SECRET_PATTERNS[2].sub('sk-***', text)
    return text


class ConfigError(ValueError):
    """A configuration error: run_simulation stops with status aborted at 'config' and exit code 3;
    run.py exits with 3 too when the error comes before the run summary exists (or with --build-index)."""


class RunAborted(Exception):
    """Stops run_simulation before any conversation is dispatched (stage: 'config' | 'startup_check' | 'profiles';
    'config': a configuration error found at the start)."""

    def __init__(self, stage, error, file=None):
        super().__init__(f'{stage}: {type(error).__name__}: {sanitize(error)}')
        self.stage = stage
        self.error = error
        self.file = file                  # 'profiles': the profile cache file, for the run summary


ON_LLM_ERROR = ('fallback', 'fail')


class ReplyTruncated(Exception):
    """A chat reply cut off by max_tokens (finish_reason 'length') again after the retry with twice the max_tokens,
    or cut off at a site that sets no max_tokens (nothing to double). Raised from chat, so it takes the site's
    error path like any failed call."""

    def __init__(self, site, max_tokens):
        super().__init__(f"the reply was cut off by max_tokens (finish_reason 'length', max_tokens={max_tokens})")
        self.site = site
        self.max_tokens = max_tokens


class LLMCallFailed(Exception):
    """on_llm_error: fail — raised by fallback instead of returning fallback text; stops the conversation."""

    def __init__(self, site, original):
        super().__init__(f'{site}: {type(original).__name__}: {sanitize(original)}')
        self.site = site
        self.original = original
        self.omnisim_llm_site = site      # an LLM error for is_llm_error / the conversation scope


def check_on_llm_error(config):
    """Return the validated fallback or fail policy; raise ConfigError for other values."""
    value = str(config.get('on_llm_error') or 'fallback').strip().lower()
    if value not in ON_LLM_ERROR:
        raise ConfigError(f"Config error: 'on_llm_error' must be one of {', '.join(ON_LLM_ERROR)}, "
                          f"got {config.get('on_llm_error')!r}.")
    return value


def _error_type(exc):
    """The type name reported for an error (the original one for LLMCallFailed)."""
    return type(exc.original).__name__ if isinstance(exc, LLMCallFailed) else type(exc).__name__


class Record:
    """Calls, errors and fallbacks of one conversation (or of the run, outside any conversation)."""

    def __init__(self, strategy=None, user_id=None, item_id=None):
        self.lock = threading.Lock()
        self.strategy, self.user_id, self.item_id = strategy, user_id, item_id
        self.identity = None              # llm_calls.identity_key of the conversation (set by @conversation)
        self.calls = Counter()            # site -> logical calls (one chat / embed, including failed ones)
        self.errors = Counter()           # (site, error type) -> errors
        self.retries = Counter()          # (site, HTTP status) -> client-side retries inside one logical call
        self.fallbacks = Counter()        # site -> fallback values used
        self.fallback_log = []            # [(site, error type)] in order
        self.fallback_kinds = Counter()   # (site, 'service' | 'content') -> fallbacks by cause (error_kind; item 6)
        self.finish_reasons = Counter()   # (site, finish_reason or 'none') -> chat replies, retries included
        self.truncated = Counter()        # site -> calls whose reply was cut off by max_tokens (finish_reason length)
        self.truncation_retry_ok = Counter()   # site -> of those, the retry with twice max_tokens was complete
        self.cleanup = Counter()          # (kind, site) -> output cleanup and robustness events (note_cleanup; 11-03)
        self.fixed = set()                # templates and variant-pool lines drawn or filled (note_fixed_text; 11-03 D4)
        self.thinking = Counter()         # (site, 'retried' | 'recovered' | 'failed'): unclosed <think> replies
        self.first_error = None           # (site, error type, sanitized message)
        self.tmp_file = None
        self.final_file = None
        self.succeed = None
        self.stopped_by_round_limit = False
        self.stopped_by_exhaustion = False  # ended by max_rec_after_exhaustion (attributes_exhausted; B7)
        self.target_not_found = False     # target item not in df_items (note_target_not_found)
        self.target_rated_not_held_out = False   # the target is among the user's rated items and not held out (#47)
        self.retrievals = 0               # recommendation-round retrievals so far (note_retrieval)
        self.rounds = Counter()           # (k-th retrieval, 'shown' | 'held' | 'empty') -> 1
        self.flow = Counter()             # the dialogue flow (note_flow)
        self.templates = Counter()        # ('drawn' | 'reused_after_exhaustion', group) -> template draws (J4)
        self.variants = Counter()         # ('drawn' | 'missing', pool) -> variant pool draws
        self.empty_filters = {}           # reason -> {'value', 'column', 'rounds'} (note_empty_filter)
        self.profile_use = Counter()      # (stage, part) -> uses; (stage, '_views') -> profile_view calls
        self.relaxations = Counter()      # relaxation step type -> count (note_relaxation)
        self.title_drops = Counter()      # context -> generated lines dropped by the title check (note_title_drop)
        self.rc2 = Counter()              # (site, event) / (site, 'reason', r) -> optional generation checks (note_rc2)
        self.chit = Counter()             # (turn kind, event) -> recommender chit-chat counts (note_chit)
        self.plot = Counter()             # event -> plot paraphrase counts (note_plot); ('reason', r) -> failures
        self.premise = Counter()          # event -> plot premise counts (note_premise); ('reason', r) -> failures
        self.ranges = Counter()           # (field, kind) -> range constraints from the parser (note_range)
        self.exact = Counter()            # (event, act) -> user lines that said the exact year / rating (note_exact)
        self.attr_leak = Counter()        # event -> non-column attribute answers checked like plot lines (D2)
        self.names = Counter()            # (event, site) -> recommender lines checked for made-up names (D3)
        self.question_check = Counter()   # event -> attribute questions checked for meta text; ('reason', r) -> count
        self.adaptive_attrs = Counter()   # event -> adaptive attribute planning (E2); ('dropped_name', a) -> count
        self.offline = Counter()          # event -> offline attributes (note_offline; tier 2 batch 3)
        self.exact_fields = Counter()     # field -> such lines (first generation)
        self.facets = Counter()           # facet -> conversations that revealed it (note_facet)
        self.negation = Counter()         # (event, act) -> user lines that negated a target value (note_negation)
        self.negation_fields = Counter()  # field -> negated target values found (first generation)
        self.opening_tier = None          # 1 / 2 / 3: where the opening category came from (note_opening)
        self.status = None                # saved | aborted | dropped
        self.abort_file = None

    def error(self, site, exc):
        with self.lock:
            self.errors[(site, type(exc).__name__)] += 1
            if self.first_error is None:
                self.first_error = (site, type(exc).__name__, sanitize(exc))


_local = threading.local()
_dummy = Record()                         # calls outside any conversation and any run (scripts, tests)
_run = [None]                             # the active RunSummary


def current():
    """The record of the conversation running in this thread, or None."""
    return getattr(_local, 'record', None)


def set_task(key, repeat=None):
    """quick_start._run_parallel: the key of the task running in this thread (identity_key: user, item, mode and
    repeat), and `repeat` — the task's repeat number n among the tasks of the same user and item, in task-list
    order — or (None, None) when it ends. Scripts may set a key alone (draws outside a conversation)."""
    _local.task = key
    _local.repeat = repeat
    _local.free_streams = {}


def task_id():
    """The key of the running task. Outside _run_parallel (a simulate_* function called directly): the
    conversation's identity key; outside any conversation 'no task#0'."""
    key = getattr(_local, 'task', None)
    if key:
        return key
    ctx = getattr(_local, 'ctx', None)
    return ctx['identity'] if ctx else 'no task#0'


# ── per-conversation random streams  ─────────────────────────────
# Every draw of a conversation comes from a stream fixed by the run's seed, the conversation and a purpose
# ('chit_chat', 'llm_seed|<site>',...), so it does not depend on threads, the order of the tasks or a resume.
# Two keys: the identity key (user, item, mode, repeat) names the conversation (tasks, the completion list, the
# replay keys); the random key leaves the mode out unless rng_key_includes_mode is true, so the three modes of one
# pair draw the same (paired comparison; as utils.opening / utils.plot drew before).

def identity_key(user_id, item_id, mode, repeat=0):
    """Return the conversation identity including user, target, mode and repeat index."""
    return f"user {user_id} item {item_id} mode {mode}#{int(repeat or 0)}"


def random_key(user_id, item_id, mode, repeat=0, include_mode=False):
    """Return a random-stream identity, optionally including mode for independent mode draws."""
    return (f"user {user_id} item {item_id} mode {mode}#{int(repeat or 0)}" if include_mode
            else f"user {user_id} item {item_id}#{int(repeat or 0)}")


def _start_context(config, user_id, item_id):
    mode = str(config.get('mode_refinement') or 'unknown').strip().lower()
    repeat = getattr(_local, 'repeat', None) or 0
    _local.ctx = {'seed': config.get('seed'), 'identity': identity_key(user_id, item_id, mode, repeat),
                  'random': random_key(user_id, item_id, mode, repeat, bool(config.get('rng_key_includes_mode'))),
                  'streams': {}}


def rng_key(config=None):
    """The random key of the running conversation; outside a conversation the task key (scripts)."""
    ctx = getattr(_local, 'ctx', None)
    return ctx['random'] if ctx else task_id()


def rng(config, purpose):
    """The conversation's stream for `purpose`: the same random.Random object for every call within one
    conversation (successive draws differ), a new one per conversation. Outside a conversation: one stream per
    task key and purpose, reset by set_task."""
    ctx = getattr(_local, 'ctx', None)
    if ctx is not None:
        streams = ctx['streams']
        seed = ctx['seed']
    else:
        streams = getattr(_local, 'free_streams', None)
        if streams is None:
            streams = _local.free_streams = {}
        seed = (config or {}).get('seed')
    if purpose not in streams:
        streams[purpose] = random.Random(f"{seed}|{rng_key(config)}|{purpose}")
    return streams[purpose]


def bag_draw(config, purpose, n):
    """An index below n from the conversation's stream `purpose`, without replacement: a shuffled order of the n
    indices is used up before a new one is drawn (after the sixth pilot: the speaking intents). Its own
    stream, so the other streams stay aligned; the same pair draws the same in every group. Outside a conversation:
    a plain draw."""
    stream = rng(config, purpose)
    ctx = getattr(_local, 'ctx', None)
    if ctx is None or n <= 1:
        return stream.randrange(n) if n > 1 else 0
    bag = ctx.setdefault('bags', {}).setdefault(purpose, [])
    if not bag:
        order = list(range(n))
        stream.shuffle(order)
        bag.extend(order)
    return bag.pop(0)


def _phrase_variants_block(config, counter):
    from utils import phrase_variants
    return phrase_variants.summary(config, counter)


def draw_template(config, group, phrases, purpose=None, stream=None, allowed=None):
    """(index, phrase) of one template of `phrases` (the activity's list of phrase group `group`), drawn with the
    conversation's stream `purpose` (J4): a template already drawn in this conversation is left
    out (no replacement) until every template of the group has been drawn; then the least recently drawn one is used
    again (counted: templates.reused_after_exhaustion). The identity is the source template (group + index in the
    activity's list), whether or not the line is rephrased afterwards. Each draw is logged and, when recording, kept
    in the recording as a 'template' entry (not in the dialogue text). Outside a conversation: a plain draw. stream:
    the caller's own generator (utils.opening / utils.plot draw with a new one per purpose) instead of rng(purpose);
    with nothing drawn before, the draw is the one stream.choice(phrases) gave before J4. allowed: the indices that
    may be drawn now (e.g. free mode's follow-ups before the first recommendation); None = all."""
    phrases = list(phrases)
    ctx = getattr(_local, 'ctx', None)
    stream = stream or rng(config, purpose)
    pool = list(range(len(phrases))) if allowed is None else [i for i in allowed if i < len(phrases)]
    if ctx is None:
        i = stream.choice(pool)
        return i, phrases[i]
    used = ctx.setdefault('templates', {}).setdefault(group, {})
    tick = ctx['template_tick'] = ctx.get('template_tick', 0) + 1
    free = [i for i in pool if i not in used]
    rec = current()
    if free:
        i = stream.choice(free)
    else:
        i = min(pool, key=lambda k: used.get(k, 0))      # the least recently drawn
        if rec is not None:
            with rec.lock:
                rec.templates[('reused_after_exhaustion', group)] += 1
    used[i] = tick
    if rec is not None:
        with rec.lock:
            rec.templates[('drawn', group)] += 1
    logger.info(f"template {group}#{i}")
    from utils import llm_replay
    llm_replay.note_template(group, i)
    note_fixed_text(phrases[i])
    return i, phrases[i]


def request_seed(explicit=None):
    """The `seed` of one chat request (chat_send_seed): a call site's own seed on the first request of a call;
    every other request — a call without one, a retry after an unclosed <think> or a cut-off reply, a rewrite after
    a failed check — takes a new number from the conversation's stream for its site, so a retry is not the same
    request again (a seeded endpoint would repeat its reply)."""
    attempt = getattr(_local, 'attempt', 0)
    _local.attempt = attempt + 1
    if explicit is not None and attempt == 0:
        return explicit
    run = _run[0]
    return rng(run.config if run is not None else None,
               f"llm_seed|{getattr(_local, 'site', None) or 'unknown'}").randrange(2 ** 31)


def _target():
    rec = current()
    if rec is not None:
        return rec
    return _run[0].outside if _run[0] is not None else _dummy


def _invoke(site, fn, kwargs):
    """The actual client call (one place, so offline tests can inject an error at a given site; recording and
    replay, utils.llm_replay, hook in here too)."""
    from utils import llm_replay
    if llm_replay.active():
        return llm_replay.invoke(site, fn, kwargs)
    return fn(**kwargs)


def current_site():
    """The call site of the chat / embed call running in this thread, or None."""
    return getattr(_local, 'site', None)


def finish_reason(resp):
    """choices[0].finish_reason of a chat reply, or None when it has none (recorded or fake responses, the
    ThetaEdgeCloud client)."""
    try:
        choice = resp.choices[0]
    except (AttributeError, IndexError, KeyError, TypeError):
        return None
    return getattr(choice, 'finish_reason', None)


def _note_finish(rec, site, resp):
    reason = finish_reason(resp)
    with rec.lock:
        rec.finish_reasons[(site, str(reason) if reason else 'none')] += 1
    return reason


# the call sites whose reply is a dialogue line (or a profile description) as text, not JSON (11-03 D2): a reply
# still cut off after the retry is kept up to its last full sentence instead of failing
TEXT_SITES = ('generate_chit_chat', 'generate_rejection_explanation', 'generate_recommendation_explanation',
              'generate_recommendation_line', 'generate_rejection_reaction',
              'generate_bot_closing_failed', 'generate_bot_closing_success', 'rephrase_phrase', 'free_user_short_reply',
              'free_user_details_reply', 'attribute_question', 'attribute_question_ack', 'rephrase_attribute',
              'opening_request',
              'plot_paraphrase', 'profile_likes_long', 'profile_likes_short')
MIN_CUT_WORDS = 3
_SENTENCE_END = re.compile(r"[.!?][\"'\u201d\u2019)\]]*(?=\s|$)")


def last_full_sentence(text):
    """The text up to its last full sentence (ending in. ! or ?, closing quotes or brackets after it kept), or ''."""
    text = str(text or '')
    ends = list(_SENTENCE_END.finditer(text))
    return text[:ends[-1].end()].strip() if ends else ''


def _cut_to_sentence(site, resp):
    """D2: the reply of a TEXT_SITES call still cut off after the retry, kept up to its last full sentence when that
    has at least MIN_CUT_WORDS words (the response is changed in place); None otherwise (the call then fails as
    before: ReplyTruncated, the site's fallback)."""
    if site not in TEXT_SITES:
        return None
    try:
        message = resp.choices[0].message
        cut = last_full_sentence(message.content)
    except (AttributeError, IndexError, TypeError):
        return None
    if len(cut.split()) < MIN_CUT_WORDS:
        return None
    message.content = cut
    note_cleanup('truncation_sentence_cut', site)
    return resp


def _is_422(exc):
    """An HTTP 422 of the chat endpoint (Cohere: NO_VALID_RESPONSE_GENERATED), live or replayed."""
    if getattr(exc, 'status_code', None) == 422:
        return True
    return getattr(exc, 'recorded_type', None) == 'UnprocessableEntityError'


def _invoke_once_more_on_422(site, fn, kwargs):
    """D3 (11-03): an HTTP 422 is a content error: the request is sent once more. Its seed follows request_seed's
    rule for every request after the first of a call (the next number of the conversation's stream for the site;
    deterministic), so it is not the same request again. A second failure takes the site's usual error path.
    Other 4xx are not retried. Counted: http_422_retry, http_422_failed."""
    try:
        return _invoke(site, fn, kwargs)
    except Exception as e:
        if not _is_422(e):
            raise
        note_cleanup('http_422_retry', site)
        logger.warning(f"LLM call answered HTTP 422: site={site}; sending it once more with a new seed")
        try:
            # the client wrapper gives every request after a call's first a new seed (request_seed, utils.py)
            return _invoke(site, fn, kwargs)
        except Exception as e2:
            if _is_422(e2):
                note_cleanup('http_422_failed', site)
            raise


# 11-04 G2: call sites whose reply is read as JSON by utils.json_reply.first_json (the opening character): a reply cut
# off by max_tokens whose first JSON value is complete is taken as it is (only the text after it was cut off)
JSON_SITES = {'parse_search_request': '{'}


def _complete_json(site, resp):
    """True when `site` is a JSON site and its cut-off reply holds a complete first JSON value (counted:
    parser_truncated_json_ok)."""
    if site not in JSON_SITES:
        return False
    from utils.json_reply import first_json
    try:
        first_json(resp.choices[0].message.content or '', JSON_SITES[site])
    except Exception:
        return False
    note_cleanup('parser_truncated_json_ok', site)
    logger.warning(f"LLM reply cut off (finish_reason length): site={site}; its JSON is complete, taken as it is")
    return True


def _complete_reply(site, fn, kwargs, resp, rec):
    """A chat reply cut off by max_tokens: one retry with twice the max_tokens; cut off again -> ReplyTruncated,
    except a text site (TEXT_SITES), whose reply is then kept up to its last full sentence (11-03 D2), and a JSON
    site (JSON_SITES) whose JSON is complete, taken as it is without the retry (11-04 G2)."""
    if _note_finish(rec, site, resp) != 'length':
        return resp
    with rec.lock:
        rec.truncated[site] += 1
    if _complete_json(site, resp):
        return resp
    max_tokens = kwargs.get('max_tokens')
    if not max_tokens:
        logger.warning(f"LLM reply cut off (finish_reason length): site={site}; the site sets no max_tokens, so it "
                       f"is not retried")
        raise ReplyTruncated(site, None)
    logger.warning(f"LLM reply cut off (finish_reason length): site={site} max_tokens={max_tokens}; retrying once "
                   f"with max_tokens={2 * max_tokens}")
    resp = _invoke_once_more_on_422(site, fn, {**kwargs, 'max_tokens': 2 * max_tokens})
    if _note_finish(rec, site, resp) == 'length':
        if _cut_to_sentence(site, resp) is not None:
            return resp
        raise ReplyTruncated(site, 2 * max_tokens)
    with rec.lock:
        rec.truncation_retry_ok[site] += 1
    return resp


def _call(site, fn, kwargs, is_chat=False):
    if site not in SITES:
        raise ValueError(f'unregistered LLM call site {site!r} (utils.llm_calls.SITES)')
    rec = _target()
    with rec.lock:
        rec.calls[site] += 1
    previous = getattr(_local, 'site', None)
    previous_attempt = getattr(_local, 'attempt', 0)
    _local.site, _local.attempt = site, 0
    try:
        resp = _invoke_once_more_on_422(site, fn, kwargs) if is_chat else _invoke(site, fn, kwargs)
        return _complete_reply(site, fn, kwargs, resp, rec) if is_chat else resp
    except Exception as e:
        try:
            e.omnisim_llm_site = site
        except Exception:
            pass
        rec.error(site, e)
        raise
    finally:
        _local.site, _local.attempt = previous, previous_attempt


def chat(client, site, **kwargs):
    """client.chat.completions.create(**kwargs), counted under `site`."""
    return _call(site, client.chat.completions.create, kwargs, is_chat=True)


def embed(client, site, role=None, **kwargs):
    """client.embeddings.create(**kwargs), counted under `site`. role ('query' / 'document') is passed
    on only to a client that declares accepts_role (a local model with a query prefix); API requests are unchanged."""
    if role is not None and getattr(client, 'accepts_role', False):
        kwargs['role'] = role
    return _call(site, client.embeddings.create, kwargs)


CLEANUP_KINDS = ('parse_trailing_text', 'truncation_sentence_cut', 'http_422_retry', 'http_422_failed',
                 'markdown_stripped', 'quote_normalized', 'quote_unwrapped', 'quote_unbalanced_removed',
                 'quote_nontitle_removed', 'rephrase_attribute_template_fallback', 'parser_truncated_json_ok')


def note_cleanup(kind, site=None, n=1):
    """An output cleanup / robustness event of the Cohere trial review (11-03 D1-D4), by kind (CLEANUP_KINDS) and
    call site: parse_trailing_text (D1: text after a JSON reply, ignored), truncation_sentence_cut (D2: a reply still
    cut off after the retry, kept up to its last full sentence), http_422_retry / http_422_failed (D3), and the D4
    cleanup of LLM lines (markdown_stripped, quote_*); rephrase_attribute_template_fallback (11-04 G1) and
    parser_truncated_json_ok (11-04 G2)."""
    rec = _target()
    with rec.lock:
        rec.cleanup[(kind, site or getattr(_local, 'site', None) or 'unknown')] += n


def note_fixed_text(text):
    """A template or variant-pool line of this conversation (drawn, or filled by utils.fill_phrase): fixed text,
    which the dialogue-line cleanup leaves as it is (utils.text_cleanup; 11-03 D4). Nothing outside a conversation."""
    rec = current()
    if rec is not None and text:
        with rec.lock:
            rec.fixed.add(str(text))


def note_retry(status):
    """Called by a client that retries an HTTP request inside one logical call (the ThetaEdgeCloud client
    retries 409 / 429 / 503). Counted separately from the logical calls."""
    rec = _target()
    with rec.lock:
        rec.retries[(getattr(_local, 'site', None) or 'unknown', int(status))] += 1


def note_thinking(kind):
    """An openai_compatible reply with an unclosed <think> block (or nothing after </think>): 'retried' when the
    client asks once more, 'recovered' when the retry gave a usable reply, 'failed' when it did not (
    prep: the call then takes its site's error path)."""
    rec = _target()
    with rec.lock:
        rec.thinking[(getattr(_local, 'site', None) or 'unknown', kind)] += 1


def fallback(site, exc, value, config=None):
    """Called in the except clause of a call that has fallback content: one WARNING, one count, `value` back.
    With on_llm_error: fail, raises LLMCallFailed instead (the conversation stops)."""
    if config is not None and str(config.get('on_llm_error') or 'fallback').strip().lower() == 'fail':
        raise LLMCallFailed(site, exc) from exc
    rec = _target()
    logger.warning(f"LLM call failed, using fallback text: site={site} error={type(exc).__name__} "
                   f"message={sanitize(exc)}")
    with rec.lock:
        rec.fallbacks[site] += 1
        rec.fallback_log.append((site, type(exc).__name__))
        rec.fallback_kinds[(site, error_kind(exc))] += 1
    return value


# errors of the service rather than of the content: a conversation with a fallback caused by one of
# them is not complete — a resume runs it again; the content ones (an unclosed <think> after its retry, a reply cut
# off twice, a reply that cannot be parsed, a failed check) are part of the conversation
SERVICE_ERRORS = {'APIConnectionError', 'APITimeoutError', 'Timeout', 'TimeoutError', 'ConnectTimeout',
                  'ReadTimeout', 'ConnectionError', 'InternalServerError', 'ServiceUnavailableError',
                  'RateLimitError', 'AuthenticationError', 'PermissionDeniedError', 'MissingRecording'}
SERVICE_STATUS = {401, 402, 403, 408, 409, 429}
_STATUS_IN_TEXT = re.compile(r'^\s*(\d{3})\b')


def error_kind(exc):
    """'service' (connection, timeout, 5xx, quota / auth status, rate limit, a missing recording) or 'content'."""
    exc = getattr(exc, 'original', None) or exc
    name = getattr(exc, 'recorded_type', None) or type(exc).__name__
    if name in SERVICE_ERRORS:
        return 'service'
    status = getattr(exc, 'status_code', None) or getattr(getattr(exc, 'response', None), 'status_code', None)
    if status is None:
        m = _STATUS_IN_TEXT.match(str(exc))
        status = int(m.group(1)) if m else None
    if status is not None and (int(status) >= 500 or int(status) in SERVICE_STATUS):
        return 'service'
    return 'content'


# ── a conversation's record as JSON (the completion list of a resumable run, utils.resume) ──────────────────────
_RECORD_SKIP = {'lock', 'fixed'}          # fixed: this conversation's fixed text (11-03 D4), not counted


def _plain(v):
    """numpy scalars (H&M item ids are int64) as Python values, inside tuples too."""
    if isinstance(v, tuple):
        return tuple(_plain(x) for x in v)
    if isinstance(v, list):
        return [_plain(x) for x in v]
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items()}
    return v.item() if hasattr(v, 'item') and not isinstance(v, (str, bytes)) else v


def record_to_dict(rec):
    """Serialize a conversation Record while preserving counter, list and tuple types."""
    out = {}
    for k, v in vars(rec).items():
        if k in _RECORD_SKIP:
            continue
        v = _plain(v)
        if isinstance(v, Counter) or isinstance(getattr(rec, k), Counter):
            out[k] = {'counter': sorted([repr(_plain(key)), int(n)] for key, n in getattr(rec, k).items())}
        elif isinstance(v, list):
            out[k] = {'list': [list(x) if isinstance(x, tuple) else x for x in v]}
        elif isinstance(v, tuple):
            out[k] = {'tuple': list(v)}
        else:
            out[k] = v
    return out


def record_from_dict(d):
    """Restore a conversation Record from the mapping produced by record_to_dict."""
    import ast
    rec = Record()
    for k, v in d.items():
        if isinstance(v, dict) and set(v) == {'counter'}:
            setattr(rec, k, Counter({ast.literal_eval(key): n for key, n in v['counter']}))
        elif isinstance(v, dict) and set(v) == {'list'}:
            setattr(rec, k, [tuple(x) if isinstance(x, list) else x for x in v['list']])
        elif isinstance(v, dict) and set(v) == {'tuple'}:
            setattr(rec, k, tuple(v['tuple']))
        else:
            setattr(rec, k, v)
    return rec


def fallback_log():
    """[(site, error type)] of the fallbacks recorded so far by the current conversation (or the run)."""
    return _target().fallback_log


def startup_failed(exc):
    """The connection test at the start of run_simulation failed: the run stops (whatever on_llm_error is)."""
    raise RunAborted('startup_check', exc)


def is_llm_error(exc):
    """Return whether the exception carries an attributed OmniSim model-call site."""
    return hasattr(exc, 'omnisim_llm_site')


# ── per-conversation scope ────────────────────────────────────────────────────

def attach_tmp(tmp_file):
    rec = current()
    if rec is not None:
        rec.tmp_file = tmp_file


def note_round_limit():
    rec = current()
    if rec is not None:
        rec.stopped_by_round_limit = True


def note_target_not_found():
    rec = current()
    if rec is not None:
        rec.target_not_found = True


def _gate_describe(config):
    from utils.retrieval.gate import describe
    try:
        return describe(config)
    except ConfigError:                   # reported by the startup check
        return {'mode': config.get('gate_mode')}


def _rounds_table(rounds):
    """{k: {'shown', 'held', 'empty', 'held_share'}} of the k-th retrievals of the conversations."""
    out = {}
    for (k, outcome), n in sorted(rounds.items()):
        out.setdefault(str(k), {'shown': 0, 'held': 0, 'empty': 0})[outcome] += n
    for row in out.values():
        total = row['shown'] + row['held'] + row['empty']
        row['held_share'] = round(row['held'] / total, 4) if total else None
    return out


def note_retrieval(outcome):
    """One recommendation round's retrieval: 'shown' (items were recommended), 'held' (the gate held the round
    although there were candidates) or 'empty' (no candidate left: filters, or every one already rejected)."""
    rec = current()
    if rec is not None:
        with rec.lock:
            rec.retrievals += 1
            rec.rounds[(rec.retrievals, outcome)] += 1


def note_flow(key, n=1):
    """The dialogue flow: ('questions', n) once per conversation with its number of
    questions; ('run', n) per run of consecutive questions (ended by a recommendation, or by the end of the
    conversation); ('forced', 'max_questions' | 'no_attributes') a recommendation the gate would have held, made
    because max_questions consecutive questions were asked or no askable attribute was left;
    'attributes_exhausted' once per static / adaptive conversation whose askable attributes ran out;
    'first_recommended' / 'first_hit' the first retrieval (right after the opening) recommended / hit the target."""
    rec = current()
    if rec is not None:
        with rec.lock:
            rec.flow[key] += n


def note_stopped_by_exhaustion():
    """The conversation ended by max_rec_after_exhaustion (end reason attributes_exhausted; second review B7)."""
    rec = current()
    if rec is not None:
        rec.stopped_by_exhaustion = True


def _limits(config):
    """The run summary's limits: the dialogue limits in effect, with max_total_rounds as used (simulator.
    max_total_rounds: automatic when unset; None after a config error)."""
    from utils.simulator import max_total_rounds
    try:
        value, source = max_total_rounds(config)
    except (ConfigError, TypeError, ValueError):
        value, source = None, 'config_error'
    return {'max_total_rounds': value, 'max_total_rounds_source': source,
            'max_rec_attempts': config.get('max_rec_attempts'), 'max_questions': config.get('max_questions'),
            'max_rec_after_exhaustion': config.get('max_rec_after_exhaustion'),
            'note': "max_total_rounds null (auto) = max_rec_attempts × (max_questions + 1) + 1; a set value below "
                    "it is a config error"}


def note_offline(event, n=1):
    """The adaptive mode's offline attributes (utils.offline_attributes; tier 2 batch 3): 'type_unmatched' once
    per conversation whose category names no type of the file; ('asked', attribute) / ('value', attribute) /
    ('pass', attribute) per question about an offline attribute and its answer."""
    rec = current()
    if rec is not None:
        with rec.lock:
            rec.offline[event] += n


def _tags_file_info(config):
    from utils.target_files import summary_info
    return summary_info(config, 'premise_tags_file')


def _offline_block(config, counter, outside):
    """The run summary's offline_attributes block: the file (utils.offline_attributes.summary_info) and the
    counts of the conversations."""
    from utils.offline_attributes import summary_info
    c = Counter(counter)
    _merge_counter(c, outside)
    by_attr = {}
    for key, n in c.items():
        if isinstance(key, tuple) and key[0] in ('asked', 'value', 'pass'):
            by_attr.setdefault(key[1], {'asked': 0, 'value': 0, 'pass': 0})[key[0]] += n
    asked = sum(v['asked'] for v in by_attr.values())
    passed = sum(v['pass'] for v in by_attr.values())
    from utils.target_files import summary_info as target_file
    return {'file': summary_info(config), 'values_file': target_file(config, 'offline_attribute_values_file'),
            'type_unmatched': c['type_unmatched'],
            'missing_types': {k[1]: n for k, n in sorted(c.items(), key=str)
                              if isinstance(k, tuple) and k[0] == 'missing_type'},
            'max_consecutive_offline_pass': config.get('max_consecutive_offline_pass'),
            'forced_schema': c['forced_schema'], 'schema_unavailable': c['schema_unavailable'],
            'threshold_conversations': c['threshold_conversations'],
            'asked': asked, 'pass': passed, 'pass_share': round(passed / asked, 4) if asked else None,
            'by_attribute': {a: by_attr[a] for a in sorted(by_attr)},
            'note': "adaptive: attributes that are not catalogue columns, generated offline per item type "
                    "(offline_attributes_file); type_unmatched: conversations whose category named no type of the "
                    "file (schema attributes only; missing_types: the categories, to add with "
                    "the matching resources described in data/imdb_ext/README.md; nothing is added at run time); pass: the answer was "
                    "no particular requirement; "
                    "forced_schema: questions moved to a schema attribute after max_consecutive_offline_pass "
                    "offline answers in a row were passes; schema_unavailable: the limit was reached but no schema "
                    "attribute was left; threshold_conversations: conversations that reached the limit"}


def _cleanup_block(*counters):
    """The run summary's output_cleanup block (11-03 Cohere trial review, D1-D4): totals by kind and by kind and
    call site, conversations and the run's own calls together."""
    merged = Counter()
    for c in counters:
        _merge_counter(merged, c)
    return {**{k: sum(n for (kk, _), n in merged.items() if kk == k) for k in CLEANUP_KINDS},
            'by_site': {k: {s: n for (kk, s), n in sorted(merged.items()) if kk == k}
                        for k in CLEANUP_KINDS if any(kk == k for kk, _ in merged)},
            'note': "parse_trailing_text: text after a JSON reply, ignored (D1); truncation_sentence_cut: a text "
                    "reply still cut off after the retry with twice max_tokens, kept up to its last full sentence "
                    "(D2); http_422_retry / http_422_failed: an HTTP 422 retried once with a derived seed, and the "
                    "retries that failed again (D3); markdown_stripped, quote_normalized, quote_unwrapped, "
                    "quote_unbalanced_removed, quote_nontitle_removed: the cleanup of LLM-written dialogue lines "
                    "(D4); rephrase_attribute_template_fallback: the template answer after a 422 that failed again "
                    "(11-04 G1); parser_truncated_json_ok: a parser reply cut off after its complete JSON, taken "
                    "as it is (11-04 G2)"}


def _flow_block(flow, rounds, n_conversations):
    """The run summary's flow block (from the merged Record.flow and Record.rounds counters)."""
    per = {k[1]: c for k, c in flow.items() if isinstance(k, tuple) and k[0] == 'questions'}
    runs = {k[1]: c for k, c in flow.items() if isinstance(k, tuple) and k[0] == 'run'}
    n_q = sum(per.values())
    held = sum(n for (_, outcome), n in rounds.items() if outcome == 'held')
    retrievals = sum(rounds.values())
    return {
        'questions_per_conversation': {str(k): per[k] for k in sorted(per)},
        'mean_questions': round(sum(k * c for k, c in per.items()) / n_q, 3) if n_q else None,
        'consecutive_questions': {str(k): runs[k] for k in sorted(runs)},
        'forced_recommendations': {r: flow[('forced', r)] for r in ('max_questions', 'no_attributes',
                                                                    'free_facets_exhausted')},
        'attributes_exhausted': flow['attributes_exhausted'],
        'rejection_acknowledgements': flow['rejection_ack'],
        'recommendations_after_exhaustion': {str(k[1]): c for k, c in sorted(flow.items(), key=str)
                                             if isinstance(k, tuple) and k[0] == 'after_exhaustion'},
        'success_after_exhaustion': flow['success_after_exhaustion'],
        'first_retrieval': {'recommended': flow['first_recommended'], 'hit': flow['first_hit'],
                            'conversations': n_conversations},
        'gate_never_held': bool(retrievals) and not held,
        'note': "every retrieval decides: the gate passes -> recommend, else ask (max_questions consecutive questions "
                "at most, counted again after each rejection; static / adaptive recommend when no askable attribute "
                "is left). attributes_exhausted: static / adaptive conversations whose askable attributes ran out; "
                "recommendations_after_exhaustion: conversations by the number of recommendations made after that "
                "(max_rec_after_exhaustion ends a conversation at its N-th rejected one: conversations."
                "stopped_by_attributes_exhausted); success_after_exhaustion: conversations that succeeded after it. "
                "consecutive_questions: runs of questions between recommendations; forced: the gate would "
                "have held but no question could be asked (free_facets_exhausted: free, the user said there is "
                "nothing more to add, 11-02 R3); gate_never_held: no retrieval of the run was held, so "
                "no conversation asked because of the gate (IMDB 200 and H&M: absolute gate)",
    }


def generation_key(config, model, prompt, provider=None, endpoint=None, **sampling):
    """What a cached LLM generation depends on besides its input (11-03 E1): the provider, the
    service address (None for providers without one), the model, the sha256 of the prompt template and the sampling
    parameters. A cache entry is reused only when all of them are unchanged, so a smoke run on another service,
    model, prompt or sampling never fills a formal run's cache. provider / endpoint: the service of the model that
    generates (the profile caches pass profiles.profile_service; default: the chat service)."""
    import hashlib
    return {'provider': str(provider or config.get('openai_provider', 'azure')).lower(),
            'endpoint': (endpoint if provider is not None else config.get('chat_endpoint')) or None, 'model': model,
            'prompt_sha256': hashlib.sha256(str(prompt).encode('utf-8')).hexdigest(),
            'sampling': {k: sampling[k] for k in sorted(sampling)}}


def note_target_rated_not_held_out():
    """The target is among the user's rated items and not in profile_exclude_pairs: it is kept out of the
    recommender's exclusion set (simulator._get_excluded_ids), which then depends on the target."""
    rec = current()
    if rec is not None:
        rec.target_rated_not_held_out = True


# hard filters that leave no candidate for a structural reason: reason -> (constraint, why)
EMPTY_FILTER_REASONS = {
    'year_range_without_column': ('year_range', "the dataset has no '{column}' column, so every item is filtered out"),
    'require_any_genre_no_match': ('require_any_genre', "no item's '{column}' contains these genre words"),
    # the active hard constraints together (with the items already rejected) leave nothing; counted before
    # utils.constraints.relax loosens them, so the retrieval itself is not empty
    'combined_empty': ('hard constraints', "together, and without the items already rejected, they leave no item; "
                                           "they are relaxed (utils.constraints.relax)"),
}
STRUCTURAL_EMPTY_REASONS = ('year_range_without_column', 'require_any_genre_no_match')


def note_opening(tier):
    """The level the opening category came from (utils.opening): 1 catalogue field, 2 text, 3 none."""
    rec = current()
    if rec is not None:
        rec.opening_tier = tier


def note_title_drop(context):
    """A generated recommender line was dropped because it named a title outside the user's history and the
    catalogue (utils.profiles.titles_allowed)."""
    rec = _target()
    with rec.lock:
        rec.title_drops[context] += 1
    logger.info(f"title check: dropped a {context} line that named a title outside the user's history")


_outside_state = {}


def conversation_state():
    """A dict kept for the running conversation (optional generation per-conversation counts, e.g. history notes said); outside a
    conversation one module-level dict."""
    ctx = getattr(_local, 'ctx', None)
    return ctx.setdefault('rc2_state', {}) if ctx is not None else _outside_state


def note_rc2(site, event, reasons=(), n=1):
    """An optional generation check (A): event checked / rewritten / kept / fallback (or an
    item's own event, e.g. forced), reasons of a failed check. Only generation controls call it; the run summary has the
    block rc2_checks only when it was called."""
    rec = _target()
    with rec.lock:
        rec.rc2[(site, event)] += n
        for r in reasons or ():
            rec.rc2[(site, 'reason', r)] += 1


def rc2_summary(counter):
    """{site: {event: n,..., 'reasons': {reason: n}}} of note_rc2's counter."""
    out = {}
    for key, n in sorted(counter.items(), key=str):
        site = out.setdefault(key[0], {})
        if len(key) == 3:
            site.setdefault('reasons', {})[key[2]] = n
        else:
            site[key[1]] = n
    return out


def note_plot(event, reasons=()):
    """utils.plot.paraphrase: paraphrased (one fragment to mention), rewritten (the first line gave the target away),
    kept, switched (the rewrite did too: the plot facet is given up for the turn); reasons: ngram / proper_noun /
    title / year / empty."""
    rec = _target()
    with rec.lock:
        rec.plot[event] += 1
        for r in reasons:
            rec.plot[('reason', r)] += 1
    if event == 'rewritten':
        logger.info(f"plot check: the plot line gave the target away ({', '.join(reasons)}); generating it once more")
    elif event == 'switched':
        logger.info(f"plot check: the new plot line gave the target away too ({', '.join(reasons)}); the plot facet "
                    f"is given up for this turn")


def note_range(field, kind):
    """utils.constraints: a range constraint of the parser, by how its interval was found: 'label' (the fixed
    table), 'number' (an explicit number phrase or [lo, hi]), 'unknown' (not in the table: soft, no range)."""
    rec = _target()
    with rec.lock:
        rec.ranges[(field, kind)] += 1


def note_adaptive_attributes(proposed, kept, dropped, defaulted):
    """utils.extract_attributes_for_asking (adaptive): the LLM proposed `proposed` attributes, `kept` of
    them are item_attributes, `dropped` (names) are not; defaulted: none was kept, default_attributes are used."""
    rec = _target()
    with rec.lock:
        rec.adaptive_attrs['planned'] += 1
        rec.adaptive_attrs['proposed'] += proposed
        rec.adaptive_attrs['kept'] += kept
        rec.adaptive_attrs['dropped'] += len(dropped)
        rec.adaptive_attrs['defaulted'] += int(bool(defaulted))
        for name in dropped:
            rec.adaptive_attrs[('dropped_name', name.lower())] += 1
    if dropped:
        logger.info(f"adaptive attributes: left out {', '.join(dropped)} (not in item_attributes)"
                    + ("; using default_attributes" if defaulted else ''))


FREE_RESTATE = ('restate_llm', 'nothing_more_drawn')    # answers after all facets (P3), counted with the facets


def note_facet(facet):
    """utils.plot.Facets: a conversation revealed this facet (once per conversation); restate_llm /
    nothing_more_drawn: one answer after all facets were said (utils.generate_user_responses_free_facets)."""
    rec = _target()
    with rec.lock:
        rec.facets[facet] += 1


CHIT_EVENTS = ('turns', 'drawn', 'kept', 'rewritten', 'dropped', 'template')
CHIT_REASONS = ('question', 'name', 'title', 'repeat', 'empty')


def note_chit(kind, event, context=None, reason=None):
    """Recommender chit-chat in a question or recommendation turn (simulator._unique_chit_chat): turns (turns of
    that kind), drawn (chit_chat_ratio drew a chit-chat line), kept, rewritten (the line failed a check and was
    generated once more), dropped (the new line failed too), template (drawn and kept as a
    rejection_acknowledgements phrase: a free question right after a rejection); reason: question (it asked something), name (a person
    the catalogue does not have), title (a title outside the user's history and the catalogue), repeat (already
    said in this conversation), empty."""
    rec = _target()
    with rec.lock:
        rec.chit[(kind, event)] += 1
        if reason:
            rec.chit[(kind, f'{event}:{reason}')] += 1
    if event == 'rewritten':
        logger.info(f"chit-chat check: a {context} line in a {kind} turn failed ({reason}); generating it once more")
    elif event == 'dropped':
        logger.info(f"chit-chat check: the new {context} line failed too ({reason}); dropped")


def note_names(event, site, names=()):
    """simulator._name_checked / _unique_chit_chat: a recommender line was checked for person names
    outside its item information and the catalogue: checked, rewritten (it had one), kept (the rewrite had none),
    fallback (the rewrite had one too: a template, or no chit-chat line)."""
    rec = _target()
    with rec.lock:
        rec.names[(event, site)] += 1
    if event == 'rewritten':
        logger.info(f"name check: a {site} line named {', '.join(names)}, which the item information does not "
                    f"have; generating it once more")
    elif event == 'fallback':
        logger.info(f"name check: the new {site} line names {', '.join(names) or 'nothing'} too; falling back")


def note_premise(event, reasons=(), kind='reason'):
    """plot.premise (discovery,  two steps since the fix of 2026-10-31, no rephrasing since
    2026-11-01): asked, tags_extracted, tags_rejected (a tag reply that failed check_tags; reasons under kind
    'tag_reason': format / words / number / proper_noun / title), tags_genre_dropped (a tag naming only genres, dropped;
    one per tag), genre_only (a target whose tags were all genre names: no tags), no_tags, kept (the filled sentence pattern passed the
    check and was said), no_preference ("no particular requirement for the story" / the next facet); reasons: ngram /
    proper_noun / title / year / number / no_text / no_tags."""
    rec = _target()
    with rec.lock:
        rec.premise[event] += 1
        for r in reasons:
            rec.premise[(kind, r)] += 1


def note_question_check(event, reason=None, fallback=False):
    """simulator._checked_question: an attribute question was checked: checked,
    rewritten (reason 'empty' / 'meta' / 'listing' / 'discovery'), kept (the rewrite passed), template (the rewrite
    failed too: a template of adaptive_pref_questions is used). fallback: the question was written by the chat model
    because the attribute question pool has none for the attribute (11-02 P5), counted apart too."""
    rec = _target()
    with rec.lock:
        rec.question_check[event] += 1
        if reason:
            rec.question_check[('reason', reason)] += 1
        if fallback:
            rec.question_check[('fallback', event)] += 1
            if reason:
                rec.question_check[('fallback_reason', reason)] += 1
    if event == 'rewritten':
        logger.info(f"question check: the attribute question was {reason}; generating it once more")
    elif event == 'template':
        logger.info(f"question check: the new question was {reason} too; a template question is used")


def note_attribute_leak(event, reasons=()):
    """simulator._leak_checked_answer: a non-column attribute answer was checked like a plot line;
    rewritten (it gave the target away), kept (the rewrite passed), forgotten (the rewrite failed too: a
    no-preference reply; the event records this fallback); reasons: ngram / proper_noun /
    title / year / empty."""
    rec = _target()
    with rec.lock:
        rec.attr_leak[event] += 1
        for r in reasons:
            rec.attr_leak[('reason', r)] += 1
    if event == 'rewritten':
        logger.info(f"attribute check: an attribute answer gave the target away ({', '.join(reasons)}); generating "
                    f"it once more")
    elif event == 'forgotten':
        logger.info(f"attribute check: the new answer gave the target away too ({', '.join(reasons)}); a "
                    f"no-preference reply is used")


def note_exact(event, act, fields=()):
    """simulator._checked_user_line: a user line said the target's exact year or rating ('hit', with the
    fields), the line made once more did not ('rewritten'), or did too and a line without that facet was used
    ('removed')."""
    rec = _target()
    with rec.lock:
        rec.exact[(event, act)] += 1
        for f in fields:
            rec.exact_fields[f] += 1
    if event == 'hit':
        logger.info(f"exact value check: a user {act} line said the target's exact {', '.join(fields)}; generating it "
                    f"once more")
    elif event == 'removed':
        logger.warning(f"exact value check: the new {act} line says it too; a line without that facet is used")


def note_negation(event, act, hits=()):
    """simulator._checked_user_line: a user answer / reject line negated a value of the target (event 'hit', with
    the (field, value) pairs), the line made once more did not ('rewritten'), or did too and a generic line was used
    ('fallback')."""
    rec = _target()
    with rec.lock:
        rec.negation[(event, act)] += 1
        for field, _ in hits:
            rec.negation_fields[field] += 1
    if event == 'hit':
        found = ', '.join(f'{f}={v!r}' for f, v in hits)
        logger.info(f"target negation: a user {act} line negated the target's own {found}; generating it once more")
    elif event == 'rewritten':
        logger.info(f"target negation: the new {act} line passes")
    else:
        logger.warning(f"target negation: the new {act} line negates a target value too; a generic line is used")


def note_relaxation(kinds):
    """utils.constraints.relax: the relaxation steps of one retrieval, counted per type."""
    rec = _target()
    with rec.lock:
        for kind in kinds:
            rec.relaxations[kind] += 1


def note_profile_use(stage, role, parts):
    """utils.profiles.profile_view: which parts of the profile went into a prompt (the run log gets one INFO line;
    the run summary counts them per stage and part)."""
    rec = _target()
    with rec.lock:
        rec.profile_use[(stage, '_views')] += 1
        for part in parts:
            rec.profile_use[(stage, part)] += 1


def note_empty_filter(reason, value, column, dataset=None):
    """Called by the retrieval when a hard filter on its own left no candidate for a reason that repeats on every
    retrieval of the conversation (utils.retrieval.filters.build_mask `reasons`). Counts the empty retrieval; logs one
    WARNING per conversation and reason. Outside a conversation it does nothing. Visibility only: the retrieval
    result, the dialogue and the calls are unchanged."""
    rec = current()
    if rec is None:
        return
    with rec.lock:
        entry = rec.empty_filters.get(reason)
        first = entry is None
        if first:
            entry = rec.empty_filters[reason] = {'value': value, 'column': column, 'rounds': 0}
        entry['rounds'] += 1
    if first:
        constraint, why = EMPTY_FILTER_REASONS[reason]
        repeat = (" Every retrieval of this conversation with this constraint returns nothing;"
                  if reason in STRUCTURAL_EMPTY_REASONS else "")
        logger.warning(f"Hard filter left no candidates: {constraint}={value!r} — {why.format(column=column)} "
                       f"(dataset {dataset}, user {rec.user_id}, item {rec.item_id}).{repeat} "
                       f"Logged once per conversation.")


# ── quota / rate-limit errors that stop the whole run ─────────────────────────

THETA_403_STOP = 'ThetaEdgeCloud HTTP 403 (quota assumed used up)'
OPENAI_DAILY_STOP = 'OpenAI/Azure daily rate limit (RateLimitError, per day)'
OPENAI_QUOTA_STOP = 'OpenAI/Azure insufficient_quota (account quota used up)'
COMPAT_401_STOP = 'OpenAI-compatible endpoint HTTP 401 (authentication failed)'
COMPAT_402_STOP = 'OpenAI-compatible endpoint HTTP 402 (payment required)'
COMPAT_403_STOP = 'OpenAI-compatible endpoint HTTP 403 (permission denied)'
EMBEDDING_SITES = ('query_embedding', 'question_pool_embedding')


def _openai_daily_limit(exc):
    """A RateLimitError for a per-day limit (the condition of daily-quota error handling). Per-minute limits
    (requests / tokens per minute, still failing after the SDK's retries) are not registered: the conversation is
    dropped and the run goes on."""
    import openai
    text = str(exc).lower()
    return isinstance(exc, openai.RateLimitError) and ('per day' in text or 'rpd' in text)


def _openai_insufficient_quota(exc):
    """A RateLimitError with code insufficient_quota: the account's quota is used up and does not come back by itself."""
    import openai
    return isinstance(exc, openai.RateLimitError) and getattr(exc, 'code', None) == 'insufficient_quota'


def _http_403(exc):
    import requests
    if not isinstance(exc, requests.HTTPError):
        return False
    status = getattr(getattr(exc, 'response', None), 'status_code', None)
    if status is None:                         # an HTTPError built without a response: its text starts with the status
        status = 403 if str(exc).startswith('403 ') else None
    return status == 403


def _openai_status(status):
    """A test for an openai.APIStatusError with this HTTP status (AuthenticationError 401, PermissionDeniedError 403,
    and the plain APIStatusError of 402)."""
    def test(exc):
        import openai
        return isinstance(exc, openai.APIStatusError) and getattr(exc, 'status_code', None) == status
    return test


# provider -> ((test on the error, stop reason),...), first match wins. When a provider is added, register here the
# quota errors that should stop the whole run.
_OPENAI_QUOTA = ((_openai_insufficient_quota, OPENAI_QUOTA_STOP), (_openai_daily_limit, OPENAI_DAILY_STOP))
QUOTA_ERRORS = {
    'openai':         _OPENAI_QUOTA,
    'azure':          _OPENAI_QUOTA,
    'azure_foundry':  _OPENAI_QUOTA,
    'thetaedgecloud': ((_http_403, THETA_403_STOP),),  # Theta answers 403 when its on-demand quota is used up
    # a hosted compatible endpoint answers 401 / 402 / 403 for a missing key, unpaid usage or a used-up trial key;
    # none of them goes away by itself, so every later conversation would fail the same way
    'openai_compatible': _OPENAI_QUOTA + ((_openai_status(401), COMPAT_401_STOP),
                                          (_openai_status(402), COMPAT_402_STOP),
                                          (_openai_status(403), COMPAT_403_STOP)),
}


def is_quota_exhausted(exc, provider):
    """The stop reason when `exc` is a registered quota error of `provider` (QUOTA_ERRORS), else None.
    LLMCallFailed (on_llm_error: fail) is unwrapped first."""
    exc = exc.original if isinstance(exc, LLMCallFailed) else exc
    for test, reason in QUOTA_ERRORS.get(str(provider or '').strip().lower(), ()):
        if test(exc):
            return reason
    return None


def provider_of(exc, config):
    """The provider that made the failed call: the embeddings provider for an embedding call site, else the chat
    provider (both read from the config as utils.get_openai_clients does)."""
    from utils.utils import resolve_embeddings_provider
    if getattr(exc, 'omnisim_llm_site', None) in EMBEDDING_SITES:
        return resolve_embeddings_provider(config)
    return str(config.get('openai_provider', 'azure')).lower()


def fallback_line(rec=None):
    """'<FALLBACK> fallbacks=N sites=a:1,b:2 errors=T:3' for the current conversation, or None without fallbacks.
    No brackets or quotes: tools scan conversation lines for '(item id)' and quoted titles."""
    rec = rec or current()
    if rec is None or not rec.fallbacks:
        return None
    errors = Counter(t for _, t in rec.fallback_log)
    return (f"<FALLBACK> fallbacks={sum(rec.fallbacks.values())} "
            f"sites={','.join(f'{k}:{v}' for k, v in sorted(rec.fallbacks.items()))} "
            f"errors={','.join(f'{k}:{v}' for k, v in sorted(errors.items()))}")


def saved(final_file, succeed):
    """The conversation's final file exists (simulator._save_conversation, before the tmp file is removed): noted
    in the record, and in the completion list of a resumable run (utils.resume)."""
    rec = current()
    if rec is not None:
        rec.final_file, rec.succeed = final_file, int(succeed)
        state = getattr(_run[0], 'state', None) if _run[0] is not None else None
        if state is not None:
            state.completed(rec)


def _abort_transcript(rec, exc):
    """Keep the partial transcript of a conversation stopped by an LLM / embedding error as <tmp>.aborted."""
    if not rec.tmp_file or not os.path.exists(rec.tmp_file):
        return None
    site = getattr(exc, 'omnisim_llm_site', None) or getattr(exc, 'site', None) or 'unknown'
    mode = _run[0].on_llm_error if _run[0] is not None else 'fallback'
    with open(rec.tmp_file, 'a', encoding='utf-8') as f:
        f.write(f"System: <ABORTED> site={site} error={_error_type(exc)} on_llm_error={mode}\n")
    target = os.path.splitext(rec.tmp_file)[0] + '.aborted'
    os.replace(rec.tmp_file, target)
    return target


def conversation(func):
    """Decorator of simulate_free / simulate_adaptive: a fresh record for this conversation, merged exactly once
    (in finally) into the active RunSummary. An LLM / embedding error that stops the conversation keeps the
    transcript as.aborted; any other exception leaves the tmp file when the option is disabled."""
    sig = inspect.signature(func)

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        if current() is not None:          # already inside a conversation (not expected; keep one record)
            return func(*args, **kwargs)
        a = sig.bind_partial(*args, **kwargs).arguments
        config = a.get('config') or {}
        rec = Record(config.get('generation_strategy'), a.get('user_id'), a.get('target_item_id'))
        _local.record = rec
        _start_context(config, a.get('user_id'), a.get('target_item_id'))
        rec.identity = _local.ctx['identity']
        try:
            result = func(*args, **kwargs)
            rec.status = 'saved' if rec.final_file else 'dropped'
            return result
        except BaseException as e:
            if is_llm_error(e):
                rec.status = 'aborted'
                try:
                    rec.abort_file = _abort_transcript(rec, e)
                except OSError as oe:
                    logger.warning(f"could not keep the aborted transcript {rec.tmp_file}: {oe}")
            else:
                rec.status = 'dropped'
            if rec.first_error is None:
                rec.first_error = (getattr(e, 'omnisim_llm_site', None), _error_type(e), sanitize(e))
            try:
                e.omnisim_merged = True
            except Exception:
                pass
            raise
        finally:
            _local.record = None
            _local.ctx = None
            if _run[0] is not None:
                _run[0].add_conversation(rec)
    wrapper.omnisim_conversation_scope = True
    return wrapper


# ── per-run summary ───────────────────────────────────────────────────────────

def activate_run(summary):
    """Attach the active run summary used by process-wide call accounting."""
    _run[0] = summary


def active_run():
    """Return the current run summary, or None when no run is active."""
    return _run[0]


def deactivate_run():
    """Clear the active run summary after execution finishes."""
    _run[0] = None


def _merge_counter(into, other):
    for k, v in other.items():
        into[k] += v


class RunSummary:
    """Counts of one run_simulation call; merged from the conversations under a lock, written by the main thread."""

    def __init__(self, config, config_files=None):
        from utils.utils import resolve_embeddings_provider
        self.lock = threading.Lock()
        self.config = config
        self.config_files = list(config_files or [])
        self.started = datetime.datetime.now()
        self.on_llm_error = str(config.get('on_llm_error') or 'fallback').strip().lower()
        self.stop = threading.Event()     # on_llm_error: fail — set after the first stopped conversation
        self.providers = {'chat_provider': str(config.get('openai_provider', 'azure')).lower(),
                          'chat_model': config.get('chat_model'),
                          'embeddings_provider': resolve_embeddings_provider(config),
                          'embeddings_model': config.get('embeddings_model')}
        self.outside = Record()
        self.strategies = []
        self.status, self.aborted_at, self.crash = 'completed', None, None
        self.config_error = None          # the configuration error that stopped the run
        self.startup = {'ok': None}
        self.profiles = {'rebuilt': False, 'cache_written': None, 'failed_users': [], 'file': None, 'sha256': None,
                         'profile_model': None, 'reference_date': None, 'users': 0, 'regenerated_users': 0}
        self.target_in_history = None     # user_item_pairs: targets among the user's liked items (E3)
        self.counts = Counter()           # dispatched saved succeeded failed stopped_by_max_total_rounds target_not_found
                                          # aborted dropped skipped
        self.per_strategy = {}
        self.calls, self.errors, self.retries, self.fallbacks = Counter(), Counter(), Counter(), Counter()
        self.finish_reasons, self.truncated, self.truncation_retry_ok = Counter(), Counter(), Counter()
        self.cleanup = Counter()
        self.thinking = Counter()
        self.profile_use = Counter()
        self.relaxations, self.conversations_with_relaxation = Counter(), 0
        self.rounds = Counter()           # (k-th retrieval, outcome) -> conversations (Record.rounds)
        self.flow = Counter()             # Record.flow, merged
        self.templates = Counter()        # Record.templates, merged
        self.variants = Counter()         # Record.variants, merged
        self.title_drops = Counter()
        self.rc2 = Counter()
        self.chit = Counter()
        self.plot, self.facets, self.ranges = Counter(), Counter(), Counter()
        self.premise = Counter()
        self.exact, self.exact_fields = Counter(), Counter()
        self.attr_leak = Counter()
        self.names = Counter()
        self.question_check = Counter()
        self.adaptive_attrs = Counter()
        self.offline = Counter()
        self.negation, self.negation_fields = Counter(), Counter()
        self.openings = Counter()         # opening category tier -> conversations
        self.fallback_errors = Counter()
        self.conversations_with_fallback = 0
        self.affected = []
        self.state = None                 # utils.resume.RunState of a resumable run
        self.skip_reasons = Counter()
        self.empty_filters = {r: Counter() for r in EMPTY_FILTER_REASONS}   # reason -> conversations, empty_rounds
        self.dispatch_stop = None         # why no further task was started (a quota error, is_quota_exhausted)
        self.field_schema = None          # utils.constraints.schema_rows, set when the index is opened
        self.path = None

    # main thread
    def dispatched(self, strategy, n):
        with self.lock:
            if strategy not in self.strategies:
                self.strategies.append(strategy)
            self.counts['dispatched'] += n
            self.per_strategy.setdefault(strategy, Counter())['dispatched'] += n

    def skipped(self, strategy, reason):
        with self.lock:
            self.counts['skipped'] += 1
            self.skip_reasons[reason] += 1
            self.per_strategy.setdefault(strategy, Counter())['skipped'] += 1

    def resumed(self, rec):
        """A conversation kept from an earlier attempt of this run (utils.resume): counted as if it ran now."""
        self.add_conversation(rec)
        with self.lock:
            self.counts['resumed'] += 1

    def dropped_outside(self, strategy, identifier, exc):
        """An exception in a task before its conversation record started (or outside simulate_*)."""
        with self.lock:
            self.counts['dropped'] += 1
            self.per_strategy.setdefault(strategy, Counter())['dropped'] += 1
            self.affected.append({'strategy': strategy, 'task': identifier, 'status': 'dropped', 'file': None,
                                  'error': type(exc).__name__, 'message': sanitize(exc)})

    def _rel(self, path):
        if not path:
            return None
        base = self.config.get('outputs_folder') or ''
        try:
            return os.path.relpath(path, base) if base else path
        except ValueError:
            return path

    # worker threads
    def add_conversation(self, rec):
        with self.lock:
            st = self.per_strategy.setdefault(rec.strategy, Counter())
            self.counts[rec.status] += 1
            st[rec.status] += 1
            if rec.status == 'saved':
                self.counts['succeeded' if rec.succeed else 'failed'] += 1
            if rec.stopped_by_round_limit:
                self.counts['stopped_by_max_total_rounds'] += 1
            if rec.stopped_by_exhaustion:
                self.counts['stopped_by_attributes_exhausted'] += 1
            if rec.target_not_found:
                self.counts['target_not_found'] += 1
            if rec.target_rated_not_held_out:
                self.counts['target_rated_not_held_out'] += 1
            for reason, entry in rec.empty_filters.items():
                self.empty_filters[reason]['conversations'] += 1
                self.empty_filters[reason]['empty_rounds'] += entry['rounds']
            _merge_counter(self.calls, rec.calls)
            _merge_counter(self.finish_reasons, rec.finish_reasons)
            _merge_counter(self.truncated, rec.truncated)
            _merge_counter(self.cleanup, rec.cleanup)
            _merge_counter(self.truncation_retry_ok, rec.truncation_retry_ok)
            _merge_counter(self.thinking, rec.thinking)
            _merge_counter(self.profile_use, rec.profile_use)
            _merge_counter(self.relaxations, rec.relaxations)
            _merge_counter(self.rounds, rec.rounds)
            _merge_counter(self.flow, rec.flow)
            _merge_counter(self.templates, rec.templates)
            _merge_counter(self.variants, rec.variants)
            _merge_counter(self.title_drops, rec.title_drops)
            _merge_counter(self.rc2, rec.rc2)
            _merge_counter(self.chit, rec.chit)
            _merge_counter(self.plot, rec.plot)
            _merge_counter(self.premise, rec.premise)
            _merge_counter(self.offline, rec.offline)
            _merge_counter(self.facets, rec.facets)
            _merge_counter(self.ranges, rec.ranges)
            _merge_counter(self.exact, rec.exact)
            _merge_counter(self.exact_fields, rec.exact_fields)
            _merge_counter(self.attr_leak, rec.attr_leak)
            _merge_counter(self.names, rec.names)
            _merge_counter(self.question_check, rec.question_check)
            _merge_counter(self.adaptive_attrs, rec.adaptive_attrs)
            _merge_counter(self.negation, rec.negation)
            _merge_counter(self.negation_fields, rec.negation_fields)
            if rec.opening_tier is not None:
                self.openings[rec.opening_tier] += 1
            if rec.relaxations:
                self.conversations_with_relaxation += 1
            _merge_counter(self.errors, rec.errors)
            _merge_counter(self.retries, rec.retries)
            _merge_counter(self.fallbacks, rec.fallbacks)
            _merge_counter(self.fallback_errors, Counter(t for _, t in rec.fallback_log))
            if rec.fallbacks:
                self.conversations_with_fallback += 1
                st['fallbacks'] += sum(rec.fallbacks.values())
            if rec.fallbacks or rec.status != 'saved':
                entry = {'strategy': rec.strategy, 'task': rec.identity,
                         'user_id': None if rec.user_id is None else str(rec.user_id),
                         'item_id': None if rec.item_id is None else str(rec.item_id), 'status': rec.status,
                         'file': self._rel(rec.final_file or rec.abort_file or rec.tmp_file),
                         'fallbacks': dict(sorted(rec.fallbacks.items())),
                         'errors': {f'{s}:{t}': n for (s, t), n in sorted(rec.errors.items())}}
                if rec.first_error:
                    entry['first_error'] = {'site': rec.first_error[0], 'error': rec.first_error[1],
                                            'message': rec.first_error[2]}
                self.affected.append(entry)

    def stop_dispatch(self, reason, task, provider=None):
        """Record why no new task may start for the rest of the run (a quota error, is_quota_exhausted): _run_parallel
        then skips the remaining tasks of this strategy and every later strategy. The first reason is kept."""
        with self.lock:
            if self.dispatch_stop is None:
                self.dispatch_stop = {'reason': reason, 'provider': provider, 'after_task': task}

    # profiles, startup (main thread)
    def profile_result(self, info, failures):
        """info from utils.profiles.build_profiles: the profile cache file and its sha256 (after this run), the
        profile_model, the short-term reference date, users and regenerated users."""
        with self.lock:
            self.profiles = {'rebuilt': bool(info.get('regenerated_users')), 'cache_written': info.get('cache_written'),
                             'failed_users': [{'user_id': str(u), 'site': s, 'error': t} for u, s, t in failures],
                             **{k: info.get(k) for k in ('file', 'sha256', 'profile_model', 'reference_date', 'users',
                                                         'regenerated_users')}}

    def target_history_result(self, pairs_file, exclude_file, checked, found):
        """utils.profiles.targets_in_history at startup (user_item_pairs)."""
        with self.lock:
            by_strategy = (self.target_in_history or {}).get('by_strategy', {})
            self.target_in_history = {
                'pairs_file': pairs_file, 'profile_exclude_pairs': exclude_file, 'pairs_checked': checked,
                'pairs_in_history': len(found), 'first': [{'user_id': u, 'item_id': i} for u, i in found[:5]],
                'by_strategy': {**by_strategy, 'user_item_pairs': {'checked': checked, 'in_history': len(found)}},
                'note': "(user, target) pairs whose target is among the user's liked items after "
                        "profile_exclude_pairs: the profile and p_long hold the target; "
                        "reported only. by_strategy: the same count for the tasks of each strategy "
                        "(item_list: the users drawn for each item; v2.1 H4)"}

    def target_history_strategy(self, strategy, checked, found):
        """The E3 count for the dispatched tasks of one strategy (item_list)."""
        with self.lock:
            if self.target_in_history is None:
                self.target_in_history = {'pairs_file': None, 'profile_exclude_pairs': None, 'pairs_checked': 0,
                                          'pairs_in_history': 0, 'first': [], 'by_strategy': {},
                                          'note': "(user, target) pairs whose target is among the user's liked "
                                                  "items; reported only"}
            self.target_in_history.setdefault('by_strategy', {})[strategy] = {
                'checked': checked, 'in_history': len(found),
                'first': [{'user_id': u, 'item_id': i} for u, i in found[:5]]}

    def aborted(self, stage, exc, file=None):
        self.status, self.aborted_at = 'aborted', stage
        if stage == 'config':
            self.config_error = {'error': _error_type(exc), 'message': sanitize(exc)}
        elif stage == 'startup_check':
            self.startup = {'ok': False, 'error': _error_type(exc), 'message': sanitize(exc)}
        elif stage == 'profiles':
            self.profiles = {**self.profiles, 'rebuilt': True, 'cache_written': False, 'failed_users': [],
                             'file': file or self.profiles.get('file'),
                             'stopped_at': {'site': getattr(exc, 'site', None), 'error': _error_type(exc),
                                            'message': sanitize(exc)}}

    def crashed(self, exc):
        self.status = 'interrupted' if isinstance(exc, KeyboardInterrupt) else 'crashed'
        self.crash = {'error': type(exc).__name__, 'message': sanitize(exc)}

    # result
    def llm_error_total(self):
        errors = Counter(self.errors)
        _merge_counter(errors, self.outside.errors)
        return sum(errors.values())

    def exit_code(self):
        """3 after a real error: a configuration error or another stop of the run (status aborted), a failed
        startup check, a conversation given up after an LLM / embedding error (aborted: on_llm_error fail; dropped:
        a call without fallback text failed) or not started because the run stopped (skipped); 1 for a crash or an
        interruption; 0 otherwise. Conversations that end as failed are normal, and so are the counted fallbacks
        (fallback text in place of a failed or rejected generation, a profile description left empty): they are in
        the run summary (fallbacks, profiles.failed_users) and the dialogue files (<FALLBACK>), not in the exit
        code (11-03 E2; before, any fallback gave 3)."""
        bad = (self.counts['aborted'] + self.counts['dropped'] + self.counts['skipped']
               + (self.startup.get('ok') is False) + (self.status == 'aborted'))
        if self.status in ('crashed', 'interrupted'):
            return 1
        return 3 if bad else 0

    def as_dict(self):
        out = self._as_dict()
        if self.rc2:                       # only when an generation control is on: a run without those controls omits their counters
            out['rc2_checks'] = rc2_summary(self.rc2)
        return out

    def _as_dict(self):
        def by_site(counter):
            out = Counter()
            for (site, _), n in counter.items():
                out[site] += n
            return dict(sorted(out.items()))

        def by_type(counter):
            out = Counter()
            for (_, t), n in counter.items():
                out[t] += n
            return dict(sorted(out.items()))
        calls, errors, retries, fallbacks = Counter(self.calls), Counter(self.errors), Counter(self.retries), \
            Counter(self.fallbacks)
        _merge_counter(calls, self.outside.calls)
        _merge_counter(errors, self.outside.errors)
        _merge_counter(retries, self.outside.retries)
        _merge_counter(fallbacks, self.outside.fallbacks)
        finish, truncated, retry_ok = Counter(self.finish_reasons), Counter(self.truncated), \
            Counter(self.truncation_retry_ok)
        _merge_counter(finish, self.outside.finish_reasons)
        _merge_counter(truncated, self.outside.truncated)
        _merge_counter(retry_ok, self.outside.truncation_retry_ok)
        thinking = Counter(self.thinking)
        _merge_counter(thinking, self.outside.thinking)
        thinking_by_site = {}
        for (site, kind), n in sorted(thinking.items()):
            thinking_by_site.setdefault(site, {})[kind] = n
        finish_by_site = {}
        for (site, reason), n in sorted(finish.items()):
            finish_by_site.setdefault(site, {})[reason] = n
        fb_errors = Counter(self.fallback_errors)
        chit = Counter(self.chit)
        _merge_counter(chit, self.outside.chit)
        plot, facets = Counter(self.plot), Counter(self.facets)
        _merge_counter(plot, self.outside.plot)
        _merge_counter(facets, self.outside.facets)
        premise = Counter(self.premise)
        _merge_counter(premise, self.outside.premise)
        rng = Counter(self.ranges)
        _merge_counter(rng, self.outside.ranges)
        attr_leak = Counter(self.attr_leak)
        _merge_counter(attr_leak, self.outside.attr_leak)
        question_check = Counter(self.question_check)
        _merge_counter(question_check, self.outside.question_check)
        names = Counter(self.names)
        _merge_counter(names, self.outside.names)
        adaptive_attrs = Counter(self.adaptive_attrs)
        _merge_counter(adaptive_attrs, self.outside.adaptive_attrs)
        profile_use = Counter(self.profile_use)
        _merge_counter(profile_use, self.outside.profile_use)
        use_by_stage = {}
        for (stage, part), n in sorted(profile_use.items()):
            use_by_stage.setdefault(stage, {})['views' if part == '_views' else part] = n
        _merge_counter(fb_errors, Counter(t for _, t in self.outside.fallback_log))
        c = self.counts
        return {
            'library_version': self.config.get('library_version'),
            'run_timestamp': self.config.get('run_timestamp') or self.started.strftime('%Y%m%d%H%M%S'),
            'started': self.started.isoformat(timespec='seconds'),
            'finished': datetime.datetime.now().isoformat(timespec='seconds'),
            'dataset': self.config.get('dataset'), 'mode': self.config.get('mode_refinement'),
            'strategies': list(self.strategies), 'config_files': self.config_files,
            **self.providers, 'on_llm_error': self.on_llm_error,
            'status': self.status, 'aborted_at': self.aborted_at, 'config_error': self.config_error,
            'crash': self.crash,
            'exit_code': self.exit_code(),
            'conversations': {k: c[k] for k in ('dispatched', 'saved', 'succeeded', 'failed',
                                                'stopped_by_max_total_rounds', 'stopped_by_attributes_exhausted',
                                                'target_not_found',
                                                'target_rated_not_held_out',
                                                'aborted', 'dropped', 'skipped', 'resumed')},
            'resume': self.state.describe() if self.state is not None else None,
            'gate': {**_gate_describe(self.config), 'by_retrieval': _rounds_table(self.rounds)},
            'flow': _flow_block(self.flow, self.rounds, c['saved']),
            'rejection_repeat': {'rejections': self.flow[('rejection', 'all')],
                                 'with_reason_drawn': self.flow[('rejection', 'with_reason')],
                                 'rejection_explanation_ratio': self.config.get('rejection_explanation_ratio'),
                                 **{f'rejection_repeat_{e}' if e == 'checked' else e:
                                    self.flow[('rejection_repeat', e)] for e in ('checked', 'rewritten',
                                                                                'template_used')},
                                 'note': "11-02 R2: rejections, those drawn to give a reason "
                                         "(rejection_explanation_ratio), and reasons checked against the "
                                         "conversation's earlier rejections (same after normalising, or content-"
                                         "word Jaccard >= 0.6: simulator.repeats_reason): rewritten once "
                                         "(rejection_repeat_retry), then a user_rejections template"},
            'rejection_target_conflict': {
                **{e: self.flow[('rejection_target_conflict', e)] for e in ('checked', 'rewritten', 'template_used')},
                'hits_by_rule': {'a_genre': self.flow[('rejection_target_conflict', 'hit_a')],
                                 'b_era': self.flow[('rejection_target_conflict', 'hit_b')]},
                'note': "11-02 R4: rejection reasons given by the chat model checked for turning down the target's own "
                        "genre (a) or era (b) (utils.negation.rejection_conflicts; only with genre_variants / "
                        "range_fields.release_year): rewritten once (rejection_conflict_retry), then a user_rejections "
                        "template; hits counted by rule (a reason may hit both)"},
            'placeholder_unfilled': {'turns': self.flow['placeholder_unfilled'],
                                     'note': "dialogue turns written with a placeholder left in them ({item_noun}, "
                                             "{attribute}, ...; 11-02 R1): each also an ERROR line in the log; "
                                             "0 expected"},
            'templates': {
                'drawn': {g: n for (k, g), n in sorted(self.templates.items()) if k == 'drawn'},
                'reused_after_exhaustion': {g: n for (k, g), n in sorted(self.templates.items())
                                            if k == 'reused_after_exhaustion'},
                'note': 'sentences drawn from a template (phrase group; user decision 11-02, J4): within one '
                        'conversation a template is not drawn again until every template of its group has been '
                        'used; then the least recently used one is drawn again (reused_after_exhaustion, by '
                        'group). A template rephrased afterwards counts by its source template.'},
            'phrase_variants': _phrase_variants_block(self.config, self.variants),
            'limits': _limits(self.config),
            'skip_reasons': dict(sorted(self.skip_reasons.items())),
            'dispatch_stopped': self.dispatch_stop,
            'empty_after_filters': {
                **{r: {'conversations': c['conversations'], 'empty_rounds': c['empty_rounds']}
                   for r, c in self.empty_filters.items()},
                'note': 'retrievals left with no candidate by a hard filter for a structural reason, or by the hard '
                        'constraints together (combined_empty, counted before they are relaxed); one WARNING per '
                        'conversation and reason'},
            'title_check': {'dropped': sum(self.title_drops.values()), 'by_context': dict(sorted(self.title_drops.items())),
                            'note': 'recommender lines dropped (chit-chat) or replaced by a template (closing) because '
                                    'they named a title outside the user\'s history and the catalogue'},
            'chit_chat': {'chit_chat_ratio': self.config.get('chit_chat_ratio'),
                          **{f'{kind}_turns': {**{e: chit[(kind, e)] for e in CHIT_EVENTS},
                                               'kept_ratio': (round(chit[(kind, 'kept')] / chit[(kind, 'turns')], 3)
                                                              if chit[(kind, 'turns')] else None),
                                               **{f'{e}_by_reason': {r: chit[(kind, f'{e}:{r}')] for r in CHIT_REASONS
                                                                      if chit[(kind, f'{e}:{r}')]}
                                                  for e in ('rewritten', 'dropped')}}
                             for kind in ('question', 'recommendation')},
                          'note': "recommender chit-chat in front of the question (free question turns) or the "
                                  "recommendation: turns, drawn by chit_chat_ratio, kept (kept_ratio = kept / turns), "
                                  "rewritten once when a line failed a check, dropped when the new line failed too; "
                                  "by reason: question, name, title, repeat, empty"},
            'plot_paraphrase': {**{e: plot[e] for e in ('paraphrased', 'rewritten', 'kept', 'switched')},
                                'reasons': {k[1]: n for k, n in sorted(plot.items(), key=str) if isinstance(k, tuple)},
                                'note': "the user's vague mention of one plot fragment (utils.plot): rewritten once when "
                                        "it shared a word 4-gram, a proper noun, the title or a year with the target; "
                                        "switched: the rewrite did too, and the plot facet was given up for the turn "
                                        "(kept for v2.3; not called in v2.1)"},
            'plot_premise': {**{e: premise[e] for e in ('asked', 'tags_extracted', 'tags_from_file', 'tags_rejected',
                                                         'tags_genre_dropped', 'genre_only', 'no_tags', 'kept',
                                                         'no_preference')},
                             'tags_file': _tags_file_info(self.config),
                             'reasons': {k[1]: n for k, n in sorted(premise.items(), key=str)
                                         if isinstance(k, tuple) and k[0] == 'reason'},
                             'tag_reasons': {k[1]: n for k, n in sorted(premise.items(), key=str)
                                             if isinstance(k, tuple) and k[0] == 'tag_reason'},
                             'no_preference_share': round(premise['no_preference'] / premise['asked'], 4)
                                                    if premise['asked'] else None,
                             'note': "discovery: the user's taste at the level of the theme or premise (utils.plot."
                                     "premise), in two steps: 1-2 genre tags read from the whole text once per "
                                     "conversation (tags_extracted / tags_rejected, retried once / no_tags; genre "
                                     "names dropped one by one: tags_genre_dropped, genre_only = no tag left), then a "
                                     "sentence pattern filled with the tags, said as it is (kept) when it passes the "
                                     "plot lines' check; no_preference: no tags, or the line failed the check "
                                     "(static / adaptive: 'no particular requirement for the story'; free: the next "
                                     "facet)"},
            'name_check': {**{e: sum(n for (ev, _), n in names.items() if ev == e)
                              for e in ('checked', 'rewritten', 'kept', 'fallback')},
                           'by_site': {f'{e}:{s}': n for (e, s), n in sorted(names.items())},
                           'note': "recommender lines (chit-chat, explanation, closings) checked for person names "
                                   "that neither the item information nor the catalogue has (utils.names): "
                                   "rewritten once, then a template or no chit-chat line (fallback)"},
            'offline_attributes': _offline_block(self.config, self.offline, self.outside.offline),
            'adaptive_attributes': {**{e: adaptive_attrs[e] for e in ('planned', 'proposed', 'kept', 'dropped',
                                                                      'defaulted')},
                                    'dropped_names': {k[1]: n for k, n in sorted(adaptive_attrs.items(), key=str)
                                                      if isinstance(k, tuple)},
                                    'note': "adaptive attribute planning: attributes the LLM proposed, kept (they "
                                            "are item_attributes), dropped (not item_attributes); defaulted: "
                                            "conversations where none was kept and default_attributes were used"},
            'question_check': {**{e: question_check[e] for e in ('checked', 'rewritten', 'kept', 'template')},
                               'reasons': {k[1]: n for k, n in sorted(question_check.items(), key=str)
                                           if isinstance(k, tuple) and k[0] == 'reason'},
                               'note': "static / adaptive attribute questions written by the chat model: an empty "
                                       "one, one with meta text (attribute_question_meta_patterns), a list of values "
                                       "or discovery wording (utils.line_checks) is made once more, then a template "
                                       "(adaptive_pref_questions) is used"},
            'question_fallback': {'question_fallback_checked': question_check[('fallback', 'checked')],
                                  'rewritten': question_check[('fallback', 'rewritten')],
                                  'kept': question_check[('fallback', 'kept')],
                                  'template_used': question_check[('fallback', 'template')],
                                  'reasons': {k[1]: n for k, n in sorted(question_check.items(), key=str)
                                              if isinstance(k, tuple) and k[0] == 'fallback_reason'},
                                  'note': "the questions of question_check written because the attribute question "
                                          "pool (attribute_question_pool_file) has none for the attribute (fifth-"
                                          "batch review 11-02 P5); 0 without a pool"},
            'attribute_leak': {**{e: attr_leak[e] for e in ('checked', 'rewritten', 'kept', 'forgotten')},
                               'reasons': {k[1]: n for k, n in sorted(attr_leak.items(), key=str)
                                           if isinstance(k, tuple)},
                               'note': "static / adaptive answers for a non-column attribute (read from the item's "
                                       "whole text), checked like plot lines: rewritten once when they gave the "
                                       "target away, then a no-preference reply (counted as forgotten; discovery: "
                                       "the user never says they do not remember)"},
            'exact_values': {**{e: sum(n for (ev, _), n in self.exact.items() if ev == e)
                                for e in ('hit', 'rewritten', 'removed')},
                             'by_act': {f'{e}:{a}': n for (e, a), n in sorted(self.exact.items())},
                             'by_field': dict(sorted(self.exact_fields.items())),
                             'note': "user answer / reject lines that said the target's exact year or rating "
                                     "(utils.ranges.exact_patterns): made once more (rewritten), or replaced by a "
                                     "line without that facet (removed)"},
            'range_constraints': {**{k: sum(n for (_, kk), n in rng.items() if kk == k)
                                     for k in ('label', 'number', 'unknown')},
                                  'by_field': {f'{f}:{k}': n for (f, k), n in sorted(rng.items())},
                                  'note': 'range constraints from the parser: label (fixed table, utils.ranges), '
                                          'number (explicit numbers), unknown (not in the table: soft, no range, '
                                          'one WARNING each)'},
            'facets': {'revealed': {k: n for k, n in sorted(facets.items()) if k not in FREE_RESTATE},
                       'restate_llm': facets['restate_llm'], 'nothing_more_drawn': facets['nothing_more_drawn'],
                       'note': 'conversations that revealed each facet (free: one new facet per answer turn; '
                               'adaptive: the plot facet); free, all facets said: restate_llm the answers that '
                               'restated what was asked (the chat model, once per conversation with the pool), '
                               'nothing_more_drawn the answers drawn from free_user_nothing_more (fifth-batch review '
                               '11-02 P3)'},
            'target_negation': {**{e: sum(n for (ev, _), n in self.negation.items() if ev == e)
                                   for e in ('hit', 'rewritten', 'fallback')},
                                'by_act': {f'{e}:{a}': n for (e, a), n in sorted(self.negation.items())},
                                'by_field': dict(sorted(self.negation_fields.items())),
                                'note': "user answer / reject lines that negated one of the target's own values of a "
                                        "field that can be hard (utils.negation): made once more (rewritten), or "
                                        "replaced by a generic line (fallback)"},
            'openings': {**{f'tier_{t}': self.openings[t] for t in (1, 2, 3)},
                         'note': "where the user's opening category came from: 1 the catalogue field opening_field, "
                                 "2 a phrase taken from the item text, 3 none (only the item noun)"},
            'relaxations': {'total': sum(self.relaxations.values()),
                            'conversations': self.conversations_with_relaxation,
                            'by_type': dict(sorted(self.relaxations.items())),
                            'note': 'hard constraints loosened because, with the items already rejected, they left '
                                    'no item (utils.constraints.relax)'},
            'calls': {'total': sum(calls.values()), 'by_site': dict(sorted(calls.items())),
                      'note': 'logical calls: one llm_calls.chat / embed each, failed ones included'},
            'finish_reasons': {'by_site': finish_by_site,
                               'note': "finish_reason of every chat reply (retries included); 'none' when the response "
                                       "has no such field"},
            'output_cleanup': _cleanup_block(self.cleanup, self.outside.cleanup),
            'truncation': {'truncated': sum(truncated.values()), 'retried_ok': sum(retry_ok.values()),
                           'by_site': {s: {'truncated': truncated[s], 'retried_ok': retry_ok[s]}
                                       for s in sorted(truncated)},
                           'note': "replies cut off by max_tokens (finish_reason length); each is retried once with "
                                   "twice the max_tokens, and one still cut off takes the site's error path "
                                   "(ReplyTruncated: fallback content, or the conversation stops)"},
            'thinking_retry': {k: sum(n for (_, kk), n in thinking.items() if kk == k)
                               for k in ('retried', 'recovered', 'failed')} | {
                'by_site': thinking_by_site,
                'note': "openai_compatible replies with an unclosed <think> block (or no text after </think>): asked "
                        "once more; recovered = the retry gave a usable reply, failed = it did not and the call took "
                        "its site's error path (fallback content, or the conversation stops)"},
            'retries': {'total': sum(retries.values()), 'by_site': by_site(retries),
                        'by_status': {str(k): v for k, v in sorted(by_type(retries).items())},
                        'note': 'HTTP retries inside one logical call by the ThetaEdgeCloud client (409 / 429 / 503); '
                                'the OpenAI / Azure SDK retries internally (max_retries) without being counted'},
            'llm_errors': {'total': sum(errors.values()), 'by_site': by_site(errors), 'by_error_type': by_type(errors),
                           'outside_conversations': {f'{s}:{t}': n for (s, t), n in sorted(self.outside.errors.items())}},
            'fallbacks': {'conversations_with_fallback': self.conversations_with_fallback,
                          'total': sum(fallbacks.values()), 'by_site': dict(sorted(fallbacks.items())),
                          'by_error_type': dict(sorted(fb_errors.items()))},
            'startup_check': self.startup,
            'field_schema': self.field_schema,
            'profiles': self.profiles,
            'target_in_history': self.target_in_history,
            'profile_use': {**use_by_stage,
                            'note': 'profile_view calls per stage (views) and the profile parts they put into a prompt'},
            # in task order, not in the order the threads finished
            'affected': sorted(self.affected, key=lambda a: (str(a.get('strategy')), str(a.get('task')),
                                                             str(a.get('file')))),
            'per_strategy': {k: dict(v) for k, v in self.per_strategy.items()},
        }

    def summary_path(self):
        cfg = self.config
        run_ts = cfg.get('run_timestamp') or self.started.strftime('%Y%m%d%H%M%S')
        mode = str(cfg.get('mode_refinement') or 'unknown').strip().lower()
        return os.path.join(cfg.get('outputs_folder') or 'chats', str(cfg.get('dataset')), mode,
                            f'run_summary_{run_ts}.json')

    def write(self):
        data = self.as_dict()
        self.path = self.summary_path()
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        tmp = f'{self.path}.tmp-{os.getpid()}'                 # written whole, then renamed
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False, default=str)
            f.write('\n')
        os.replace(tmp, self.path)
        c, fb = data['conversations'], data['fallbacks']
        line = (f"Run summary: status={data['status']} exit_code={data['exit_code']} saved={c['saved']} "
                f"(succeeded {c['succeeded']}, failed {c['failed']}) aborted={c['aborted']} dropped={c['dropped']} "
                f"skipped={c['skipped']} fallbacks={fb['total']} in {fb['conversations_with_fallback']} conversation(s) "
                f"llm_errors={data['llm_errors']['total']} profile_failures={len(data['profiles']['failed_users'])}")
        (logger.warning if data['exit_code'] else logger.info)(line)
        if data['flow']['gate_never_held']:
            logger.warning(f"Gate never triggered: no retrieval of this run was held (gate_mode "
                           f"{data['gate'].get('mode')}), so no conversation asked a question because of the gate; "
                           f"every retrieval recommended (an absolute gate can recommend immediately)")
        t = data['truncation']
        if t['truncated']:
            logger.warning(f"Replies cut off by max_tokens: {t['truncated']} (retry complete: {t['retried_ok']}); "
                           f"by site: {t['by_site']}")
        n = data['target_negation']
        if n['hit']:
            logger.info(f"Target negation: {n['hit']} user line(s) negated a target value; rewritten {n['rewritten']}, "
                        f"generic fallback {n['fallback']}")
        o = data['openings']
        if o['tier_1'] + o['tier_2'] + o['tier_3']:
            logger.info(f"Opening category: tier 1 (catalogue field) {o['tier_1']}, tier 2 (item text) {o['tier_2']}, "
                        f"tier 3 (none) {o['tier_3']} conversation(s)")
        logger.info(f"Run summary written to {self.path}")
        return data
