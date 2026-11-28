"""
utils.opening — the first two turns of a dialogue.

The recommender asks what the user wants today: one question from the group of the dataset's `activity`
(phrase_templates_file, default configs/prompts/phrase_templates.yaml: opening_questions), drawn with the run's seed and the task id
(llm_calls.task_id) and rephrased (rephrase_phrase, seeded). It uses no profile and names no category.

The user answers with one category and nothing else. The category comes from one of three tiers:
  1  the target's catalogue field `opening_field` (a multi-valued field: one value, drawn with the seed and the
     task id). The value is a catalogue value, so it becomes a hard constraint.
  2  without opening_field, or with the field empty for the target: a 1-3 word phrase taken from the target's
     text (col_details) by profile_model (temperature 0, fixed seed), cached by item content next to the profile
     cache (opening_categories.csv; shared by every chat model). It is a hard constraint only when it equals a
     catalogue value of the opening field, the category field or a schema field that lists its values; otherwise
     it is soft (a query keyword).
  3  no usable text, or a phrase that fails the check: no category; the user asks for an `item_noun` only.
The sentence is written by the chat model from the category, the activity's verb and the item noun only (never
the title, text or other fields). opening_category_role (#29) says how the category is used: modifier
(default; "a horror movie": category + item_noun) or noun (the category names the item itself, H&M's product_type:
"some bikini tops", "a scarf"; plural and mass nouns take "some", others "a" / "an"; no item_noun). A sentence that does not contain the category, or that names the title, a
number or another field value of the target, is replaced by a template ("I'd like to watch a horror movie.").
"""
import hashlib
import logging
import os
import random
import re
import threading

import pandas as pd
import yaml

from utils import llm_calls
from utils.llm_calls import ConfigError

logger = logging.getLogger(__name__)

ACTIVITY_VERBS = {'watch': 'watch', 'buy': 'buy', 'listen': 'listen to', 'general': 'find'}
MIN_TEXT_WORDS = 5                     # tier 2 needs at least this many words of item text
CATEGORY_PROMPT_VERSION = 1            # part of the tier-2 cache key
CATEGORY_MAX_TOKENS = 12
_SPLIT = re.compile(r'\s*[,|]\s*')
_DIGIT = re.compile(r'\d')
_PHRASE = re.compile(r"^[a-z][a-z' -]*$")
_cache_lock = threading.Lock()
_item_locks = {}                       # (cache file, item id) -> lock: one tier-2 call per item at a time


def _is_unset(value):
    return value is None or str(value).strip().lower() in ('', 'none', '~', 'null', 'nan')


def activity(config):
    """The dataset's activity (watch / buy / listen / general; general when unset)."""
    a = config.get('activity')
    a = 'general' if _is_unset(a) else str(a).strip().lower()
    if a not in ACTIVITY_VERBS:
        raise ConfigError(f"Config error: 'activity' must be one of {', '.join(ACTIVITY_VERBS)}, got "
                          f"'{config.get('activity')}'. Please reconfigure.")
    return a


def item_noun(config):
    noun = config.get('item_noun')
    return 'item' if _is_unset(noun) else str(noun).strip()


CATEGORY_ROLES = ('modifier', 'noun')
_MASS = ('wear', 'makeup', 'jewellery', 'jewelry', 'lingerie', 'linen', 'clothing', 'equipment', 'furniture')


def category_role(config):
    """opening_category_role: modifier (default) or noun."""
    r = config.get('opening_category_role')
    r = 'modifier' if _is_unset(r) else str(r).strip().lower()
    if r not in CATEGORY_ROLES:
        raise ConfigError(f"Config error: 'opening_category_role' must be one of {', '.join(CATEGORY_ROLES)}, got "
                          f"'{config.get('opening_category_role')}'. Please reconfigure.")
    return r


def check_opening_config(config):
    """At the start of a run: an unknown activity or opening_category_role is a configuration error."""
    activity(config)
    category_role(config)


def _quantity(phrase):
    """'some' for a plural or mass noun phrase ("bikini tops", "swimwear"), else 'a' / 'an' ("scarf")."""
    last = str(phrase).strip().lower().split()[-1] if str(phrase).strip() else ''
    if last.endswith(_MASS) or (last.endswith('s') and not last.endswith('ss')):
        return 'some'
    return _article(last)


def noun_phrase(category):
    """"some bikini tops" / "a scarf": a noun category with its quantity word (opening_category_role noun)."""
    c = str(category).strip().lower()
    return f'{_quantity(c)} {c}'


def _rng(config, purpose):
    """A new generator fixed by the run's seed, the conversation's random key (llm_calls.rng_key) and the purpose:
    the same draw on every rerun, in any thread and after a resume."""
    return random.Random(f"{config.get('seed')}|{llm_calls.rng_key(config)}|{purpose}")


def _seed(config, purpose):
    return _rng(config, purpose).randrange(2 ** 31)


def _load_phrases(key, config=None):
    """A group of the phrase template file (utils.utils.load_phrases: phrase_templates_file)."""
    from utils.utils import load_phrases
    return load_phrases(config, key)


def split_values(value):
    """A field value as a list of values (comma or | separated); [] when empty."""
    if value is None or (isinstance(value, float) and value != value):
        return []
    return [v for v in (s.strip() for s in _SPLIT.split(str(value))) if v and v.lower() not in ('nan', 'none')]


def catalogue_values(backend, field):
    """{lowercase value: value as in the catalogue} of one field of the index ({} without it)."""
    if backend is None or not field or not backend.has_column(field):
        return {}
    from utils.retrieval.backend import lazy
    return lazy(backend, ('opening_values', field),
                lambda: {v.lower(): v for it in backend.items for v in split_values(it.get(field))})


def _variants(value):
    v = str(value).strip().lower()
    out = {v, v + 's', v + 'es'}
    if v.endswith('es'):
        out.add(v[:-2])
    if v.endswith('s'):
        out.add(v[:-1])
    return {x for x in out if x}


def mentions(text, value):
    """True when `value` (or its singular / plural) occurs in `text` as whole words, ignoring case."""
    low = str(text).lower()
    return any(re.search(r'(?<!\w)' + re.escape(x) + r'(?!\w)', low) for x in _variants(value))


def _article(word):
    return 'an' if str(word)[:1].lower() in 'aeiou' else 'a'


def template_request(config, category=None):
    """The fallback sentence: "I'd like to watch a horror movie." / "I'd like to buy a product." / (noun role)
    "I'd like to buy some bikini tops."."""
    verb, noun = ACTIVITY_VERBS[activity(config)], item_noun(config)
    if category and category_role(config) == 'noun':
        return f"I'd like to {verb} {noun_phrase(category)}."
    words = f"{category.lower()} {noun}" if category else noun
    return f"I'd like to {verb} {_article(words)} {words}."


# ── the recommender's question ────────────────────────────────────────────────────────────────────────────────

def opening_question(config, client_chat, backend=None):
    """(question, template): a template of the activity's group, rephrased; the template itself when the
    rephrased question names a catalogue category."""
    from utils.utils import fill_phrase, rephrase_phrase
    from utils import phrase_variants
    groups = _load_phrases('opening_questions', config) or {}
    templates = groups.get(activity(config)) or groups.get('general') or ['What are you looking for today?']
    drawn = phrase_variants.draw(config, ['opening_questions'], 'question')   # no LLM call
    if drawn is not None:       # filled (11-02 R1: "Which kind of {item_noun}..." was written as it was)
        text, index = fill_phrase(config, drawn[0]), drawn[1]
        return text, templates[index] if index is not None and index < len(templates) else text
    template = fill_phrase(config, llm_calls.draw_template(config, 'opening_questions', templates,
                                                           stream=_rng(config, 'question'))[1])
    text = rephrase_phrase(config, client_chat, template, fallback_text=template, seed=_seed(config, 'question'))
    words = {**catalogue_values(backend, config.get('col_category')),
             **catalogue_values(backend, config.get('opening_field'))}
    if any(mentions(text, v) for v in words.values()):
        logger.info(f"opening: the rephrased question named a category, the template is used: {text!r}")
        text = template
    return text, template


# ── the user's category ───────────────────────────────────────────────────────────────────────────────────────

def _cache_path(config):
    from utils import profiles
    return os.path.join(os.path.dirname(profiles.cache_file(config)) or '.', 'opening_categories.csv')


def _read_cache(path):
    if not os.path.exists(path):
        return {}
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    return {r['item_id']: r for r in df.to_dict('records')}


def _write_cache(path, rows):
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    tmp = f'{path}.tmp-{os.getpid()}-{threading.get_ident()}'
    pd.DataFrame(sorted(rows.values(), key=lambda r: r['item_id']),
                 columns=['item_id', 'content_key', 'category']).to_csv(tmp, index=False)
    os.replace(tmp, path)


def category_generation_key(config):
    """llm_calls.generation_key of the tier-2 category (profile_model on its service, profiles.profile_service)."""
    from utils.profiles import profile_model, profile_service
    from utils.utils import load_prompts
    provider, endpoint = profile_service(config)
    return llm_calls.generation_key(config, profile_model(config),
                                    load_prompts(config).get('opening_category_prompt', ''), provider=provider,
                                    endpoint=endpoint, temperature=0, max_tokens=CATEGORY_MAX_TOKENS,
                                    seed=int(config.get('profile_seed') or 0))


def tier2_text(config, item_row):
    """The item text a tier-2 category would be asked for (choose_category), or None when the target does not need
    one (it has an opening_field value, or too short a text)."""
    row = item_row if item_row is not None else {}
    field = config.get('opening_field')
    if not _is_unset(field) and split_values(row.get(field)):
        return None
    text = ' '.join(str(row.get(config.get('col_details')) or '').split())
    return text if text.lower() != 'nan' and len(text.split()) >= MIN_TEXT_WORDS else None


def missing_categories(config, rows):
    """cache_read_only (11-03 C1): the item ids among {item_id: row} whose tier-2 category is not in the cache."""
    cached = _read_cache(_cache_path(config))
    out = []
    for item_id, row in rows.items():
        text = tier2_text(config, row)
        hit = cached.get(str(item_id))
        if text is not None and (hit is None or hit['content_key'] != content_key(config, text)):
            out.append(str(item_id))
    return out


def content_key(config, text):
    """The cache key of one item's tier-2 category: profile_model, the prompt version, the item text and (11-03 E1,
    ) the provider, service address, prompt template sha256 and sampling parameters."""
    import json
    from utils.profiles import profile_model
    gen = category_generation_key(config)
    return hashlib.sha256(f"{profile_model(config)}|{CATEGORY_PROMPT_VERSION}|{text}|"
                          f"{json.dumps(gen, sort_keys=True)}".encode('utf-8')).hexdigest()


def category_from_text(config, client_chat, item_id, text):
    """Tier 2: the profile_model's 1-3 word category phrase for the item text, from the cache when the item's
    content key is unchanged. None when the call failed (fallback, counted)."""
    from utils.profiles import profile_model
    from utils.utils import P
    path, key = _cache_path(config), content_key(config, text)
    with _cache_lock:
        item_lock = _item_locks.setdefault((path, str(item_id)), threading.Lock())
    with item_lock:          # one call per item: another thread asking for it waits for this result
        return _category_from_text(config, client_chat, item_id, text, path, key)


def _category_from_text(config, client_chat, item_id, text, path, key):
    from utils.profiles import profile_model
    from utils.utils import P
    with _cache_lock:
        hit = _read_cache(path).get(str(item_id))
    if hit is not None and hit['content_key'] == key:
        return hit['category']
    from utils.profiles import check_profile_service, read_only
    if read_only(config):                        # 11-03 C1: checked at start-up (missing_categories); never written
        raise ConfigError(f"Config error: cache_read_only: no cached opening category for item {item_id} in {path}")
    check_profile_service(config)
    try:
        response = llm_calls.chat(client_chat, 'opening_category',
            model=profile_model(config),
            messages=[{"role": "user", "content": P(config, 'opening_category_prompt', item_noun=item_noun(config),
                                                    text=text)}],
            temperature=0,
            max_tokens=CATEGORY_MAX_TOKENS,
            seed=int(config.get('profile_seed') or 0),
        )
        phrase = (response.choices[0].message.content or '').strip().strip('."\'').strip().lower()
    except Exception as e:
        return llm_calls.fallback('opening_category', e, None, config)
    with _cache_lock:
        rows = _read_cache(path)
        rows[str(item_id)] = {'item_id': str(item_id), 'content_key': key, 'category': phrase}
        _write_cache(path, rows)
    return phrase


def phrase_ok(config, phrase, title):
    """A tier-2 phrase is usable when it has 1-3 words of letters only and does not contain the title."""
    noun = item_noun(config).lower()
    p = re.sub(r'\s+', ' ', str(phrase or '').strip().lower())
    if p.endswith(' ' + noun):
        p = p[:-len(noun) - 1]
    if not p or not _PHRASE.match(p) or not 1 <= len(p.split()) <= 3 or p == noun:
        return None
    if title and (mentions(p, title) or p == str(title).strip().lower()):
        return None
    return p


def _catalogue_match(phrase, backend, config, schema):
    """(field, catalogue value) when the phrase equals a value of the opening field, the category field or a
    schema field that lists its values; else None."""
    fields = [config.get('opening_field'), config.get('col_category')]
    fields += [f for f, spec in (schema or {}).items() if 'values' in spec]
    for field in fields:
        if _is_unset(field):
            continue
        hit = catalogue_values(backend, field).get(phrase.lower())
        if hit is not None:
            return field, hit
    return None


def choose_category(config, client_chat, backend, item_row, item_id, title, schema=None):
    """{'tier', 'category' (None in tier 3), 'field', 'value', 'hard'} for the target item."""
    field = config.get('opening_field')
    row = item_row if item_row is not None else {}
    if not _is_unset(field):
        values = split_values(row.get(field))
        if values:
            value = values[0] if len(values) == 1 else _rng(config, 'opening_value').choice(values)
            logger.info(f"opening: tier 1, {field} = {value!r} (target {item_id}; values {values})")
            return {'tier': 1, 'category': value, 'field': field, 'value': value, 'hard': True}
    text = ' '.join(str(row.get(config.get('col_details')) or '').split())
    if text.lower() != 'nan' and len(text.split()) >= MIN_TEXT_WORDS:
        phrase = phrase_ok(config, category_from_text(config, client_chat, item_id, text), title)
        if phrase:
            hit = _catalogue_match(phrase, backend, config, schema)
            f, v = hit if hit else ((None if _is_unset(field) else field) or config.get('col_category'), phrase)
            logger.info(f"opening: tier 2, {phrase!r} from the item text ({'hard on ' + f if hit else 'soft'}; "
                        f"target {item_id})")
            return {'tier': 2, 'category': phrase, 'field': f, 'value': v, 'hard': bool(hit)}
        logger.info(f"opening: tier 2 gave no usable category for target {item_id}; tier 3")
    else:
        logger.info(f"opening: tier 3 (no opening_field value and too little item text; target {item_id})")
    return {'tier': 3, 'category': None, 'field': None, 'value': None, 'hard': False}


# ── the user's first turn ─────────────────────────────────────────────────────────────────────────────────────

def _forbidden(config, item_row, category):
    """The target's other field values the first turn must not name (whole values of 3+ characters)."""
    row = item_row if item_row is not None else {}
    fields = set(config.get('item_attributes') or {}) | {config.get('col_category'), config.get('opening_field')}
    out = set()
    for f in fields:
        if _is_unset(f):
            continue
        for v in split_values(row.get(f)):
            if len(v) >= 3 and not (category and v.lower() in _variants(category)):
                out.add(v)
    return out


def request_ok(config, text, category, title, item_row):
    """The first turn contains the category (or its singular / plural) and no title, digit or other field value."""
    if not text:
        return False
    if category and not mentions(text, category):
        return False
    if title and not _is_unset(title) and mentions(text, title):
        return False
    if _DIGIT.search(text):
        return False
    return not any(mentions(text, v) for v in _forbidden(config, item_row, category))


_pool_cache, _pool_lock = {}, threading.Lock()


def request_pool(config):
    """{lowercase value: [sentences]} of opening_request_pool_file ('' = no category), or None when unset."""
    path = config.get('opening_request_pool_file')
    if _is_unset(path):
        return None
    with _pool_lock:
        if path not in _pool_cache:
            if not os.path.exists(path):
                raise ConfigError(f"Config error: opening_request_pool_file '{path}' does not exist. Select an existing opening-request pool or unset the key.")
            raw = yaml.safe_load(open(path, encoding='utf-8')) or {}
            _pool_cache[path] = {str(k).lower(): list(v or []) for k, v in raw.items()}
        return _pool_cache[path]


def pool_sha256(config):
    path = config.get('opening_request_pool_file')
    if _is_unset(path) or not os.path.exists(path):
        return None
    return hashlib.sha256(open(path, 'rb').read()).hexdigest()


def pooled_request(config, category, title, item_row):
    """(opening-pool design): the first turn drawn from opening_request_pool_file for the category ('' without
    one): not repeated within a conversation (llm_calls.draw_template, stream 'request_pool'); a sentence that fails
    request_ok against the target is replaced by the next one; '' when none passes (the template sentence is used);
    None when the pool has no sentence for the category (tier 2: the chat model writes it)."""
    pool = request_pool(config)
    if pool is None:
        return None
    from utils import phrase_variants
    sentences = pool.get((category or '').lower())
    if not sentences:
        phrase_variants.note('missing', 'opening_requests')
        return None
    group = f"opening_requests:{(category or '').lower()}"
    for _ in range(len(sentences)):
        _, text = llm_calls.draw_template(config, group, sentences, 'request_pool')
        from utils.utils import fill_phrase
        text = fill_phrase(config, text)            # 11-02 R1: every pooled line is filled
        if request_ok(config, text, category, title, item_row):
            phrase_variants.note('drawn', 'opening_requests')
            return text
    phrase_variants.note('missing', 'opening_requests')
    return ''


def opening_request(config, client_chat, category, title, item_row):
    """(sentence, template_used). From opening_request_pool_file when it has the category (no call);
    otherwise the LLM sees only the category, the verb and the item noun. An error of this call is not caught: it
    stops the conversation, as the opening request always did."""
    pooled = pooled_request(config, category, title, item_row)
    if pooled == '':
        logger.info("opening: no pool sentence passed the check, the template is used")
        return template_request(config, category), True
    if pooled is not None:
        return pooled, False
    from utils.utils import P
    verb, noun = ACTIVITY_VERBS[activity(config)], item_noun(config)
    if category and category_role(config) == 'noun':
        prompt = P(config, 'opening_request_noun_prompt', verb=verb, category=category.lower(),
                   phrase=noun_phrase(category), item_noun=noun)
    elif category:
        prompt = P(config, 'opening_request_prompt', verb=verb, category=category.lower(), item_noun=noun)
    else:
        prompt = P(config, 'opening_request_plain_prompt', verb=verb, item_noun=noun)
    response = llm_calls.chat(client_chat, 'opening_request',
        model=config['chat_model'],
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7,
        max_tokens=40,
        seed=_seed(config, 'request'),
    )
    from utils.text_cleanup import unwrap_quotes
    text = unwrap_quotes(response.choices[0].message.content or '')   # 11-03 D4
    if request_ok(config, text, category, title, item_row):
        return text, False
    logger.info(f"opening: the first turn failed the check, the template is used: {text!r}")
    return template_request(config, category), True


def apply_constraint(cset, opening):
    """The opening category as a constraint of turn 0 (hard in tier 1, and in tier 2 when it is a catalogue value;
    soft otherwise; none in tier 3). Turn 0 counts as parsed: the parser does not add its category again."""
    if opening['tier'] != 3 and opening['field']:
        cset.add(opening['field'], 'in', [opening['value']], opening['hard'], 'request', 0)
    cset.parsed_turns = max(cset.parsed_turns, 1)


def display(config, opening):
    """'horror movie' / 'movie' / (noun role) 'bikini tops': what the user asked for, for the attribute questions of
    static / adaptive."""
    noun = item_noun(config)
    if opening['category'] and category_role(config) == 'noun':
        return opening['category'].lower()
    return f"{opening['category'].lower()} {noun}" if opening['category'] else noun
