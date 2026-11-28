"""
utils.profiles — the user profile in four layers.

  1 demographics      the user's row of users.csv, as is (no LLM)
  2 history stats     liked items of interactions.csv joined with items.csv — like_rule threshold: rating >
                      rating_threshold, implicit: every interaction (dataset config, check_rating_config):
                      long term = all; short term (only with timestamps; short_term_mode) = the short_term_days
                      before the reference date (window), or the last short_term_k liked items up to the reference
                      date (last_k; empty when the user has no more than k of them, so that short term is never
                      the same set as long term); compute_feature_stats over each (deterministic)
  3 vectors           p_long / p_short: mean of the liked items' index vectors (each L2-normalised, averaged,
                      re-normalised; optionally rating-weighted). Computed when the profiles are loaded, never
                      cached, no API call; an empty short term gives p_short None (β = 0 in the hybrid score)
  4 descriptions      long / short preference descriptions written by profile_model from layer 2, cached per
                      user in profile_cache_file (default {index_dir}/user_profiles.csv) under a content key; used only in prompts

The reference date of the short-term window is `profile_reference_date` (auto: the latest timestamp of
interactions.csv, one date for the whole dataset, or a fixed YYYY-MM-DD), never the day of the run: a date that
moves with the run would make profiles, and so runs, impossible to reproduce. `profile_exclude_pairs` (CSV of
user_id,item_id) removes interactions from every layer (target hold-out for experiments).
"""
import hashlib
import json
import logging
import os
import re

import numpy as np
import pandas as pd

from utils import llm_calls
from utils.llm_calls import ConfigError

logger = logging.getLogger(__name__)

PROMPT_VERSION = 2              # bump when the description prompt changes: every cached description is redone
# the description prompt (layer 4); its sha256 is part of the cache key (generation_key; 11-03 E1)
DESCRIBE_PROMPT = ("Based on a user's liked items with the following feature statistics:\n"
                   "Categories (name: count): {genres}\n"
                   "Languages (lang: count): {languages}\n"
                   "Sample titles: {titles}\n"
                   "Summarize the user's preferences in 1-2 sentences for a {domain} system.\n"
                   "Return only the summary.")
DESCRIBE_MAX_TOKENS = 80
CACHE_COLUMNS = ['userid', 'likes_long', 'likes_short', 'cache_key']
DEMOGRAPHIC_SKIP = {'nan', 'none', ''}


def _is_unset(value):
    return value is None or str(value).strip().lower() in ('', 'none', '~', 'null')


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _data_path(config):
    return os.path.join(config['data_path'], config['dataset'])


def _read_optional(config, key):
    name = config.get(key)
    if _is_unset(name):
        return None
    path = os.path.join(_data_path(config), name)
    return pd.read_csv(path, low_memory=False) if os.path.exists(path) else None


CACHE_OWNER = 'cache_owner.json'      # require_fresh_cache: the run that owns the cache directory (11-03 E1)


def check_fresh_cache(config, run_timestamp, resuming):
    """require_fresh_cache (formal runs; 11-03 E1): the directory of profile_cache_file (which also
    holds the tier-2 opening category cache) must be empty when a run starts, and is then marked as this run's
    (cache_owner.json: run timestamp, dataset, mode); a resume (resume_run) may use it only when it is marked as the
    resumed run's. So nothing a smoke run, a test or another run generated is reused. profile_cache_file must be set
    (its default directory is the index directory). Returns the marker's path, or None when the key is not set."""
    if not config.get('require_fresh_cache'):
        return None
    if _is_unset(config.get('profile_cache_file')):
        raise ConfigError("Config error: require_fresh_cache needs 'profile_cache_file' in a directory of its own "
                          "(the default directory is the index directory)")
    folder = os.path.dirname(cache_file(config)) or '.'
    marker = os.path.join(folder, CACHE_OWNER)
    if resuming:
        owner = None
        if os.path.exists(marker):
            with open(marker, encoding='utf-8') as f:
                owner = json.load(f)
        if not owner or str(owner.get('run_timestamp')) != str(run_timestamp):
            raise ConfigError(f"Config error: require_fresh_cache: the cache directory {folder} does not belong to "
                              f"the resumed run {run_timestamp} (owner: {(owner or {}).get('run_timestamp')})")
        return marker
    entries = sorted(os.listdir(folder)) if os.path.isdir(folder) else []
    if entries:
        raise ConfigError(f"Config error: require_fresh_cache: the cache directory {folder} is not empty "
                          f"({len(entries)} entries, e.g. {', '.join(entries[:3])}); a new run needs an empty one "
                          f"(a resume of the run that owns it is allowed: run.py --resume)")
    os.makedirs(folder, exist_ok=True)
    with open(marker, 'w', encoding='utf-8') as f:
        json.dump({'run_timestamp': str(run_timestamp), 'dataset': config.get('dataset'),
                   'mode': config.get('mode_refinement')}, f, indent=1)
    return marker


def profile_model(config):
    """Return the dedicated profile model, falling back to the conversation model."""
    return config.get('profile_model') or config.get('chat_model')


def profile_service(config):
    """(provider, endpoint) of profile_model (11-03 C1): profile_provider / profile_endpoint, else the chat service
    (openai_provider / chat_endpoint). Part of the cache keys of the profile descriptions and the opening categories,
    so the keys do not change with the chat model when profile_model and its service are set."""
    provider = config.get('profile_provider')
    if _is_unset(provider):
        return str(config.get('openai_provider', 'azure')).lower(), config.get('chat_endpoint') or None
    endpoint = config.get('profile_endpoint')
    return str(provider).lower(), (None if _is_unset(endpoint) else str(endpoint))


def check_profile_service(config):
    """Before a profile_model call (a cache miss): the client is the chat client, so profile_model's service must be
    the chat service; otherwise the entry would be keyed with a service that did not write it (ConfigError)."""
    provider, endpoint = profile_service(config)
    chat = (str(config.get('openai_provider', 'azure')).lower(), config.get('chat_endpoint') or None)
    if (provider, endpoint) != chat:
        raise ConfigError(f"Config error: profile_model's service ({provider}, {endpoint}) is not the chat client's "
                          f"({chat[0]}, {chat[1]}); generate the profile cache with that service "
                          f"(scripts/prepare_cache.py) and run with cache_read_only")


MANIFEST = 'cache_manifest.json'      # scripts/prepare_cache.py: what the prepared cache holds (11-03 C1)


def cache_files(config):
    """{file name: path} of the two cached generations (the profile descriptions, the opening categories)."""
    from utils.opening import _cache_path
    path = cache_file(config)
    return {os.path.basename(path): path, 'opening_categories.csv': _cache_path(config)}


def manifest_identity(config, pairs_file):
    """The part of cache_manifest.json a read-only run must match: the pairs file's sha256, profile_model, its
    service (profile_provider / profile_endpoint) and the generation keys of both caches."""
    from utils.opening import category_generation_key
    provider, endpoint = profile_service(config)
    return {'pairs_sha256': _sha256_file(pairs_file) if pairs_file and os.path.exists(pairs_file) else None,
            'profile_model': profile_model(config), 'profile_provider': provider, 'profile_endpoint': endpoint,
            'generation_keys': {'profile_descriptions': description_generation_key(config),
                                'opening_categories': category_generation_key(config)}}


def write_manifest(config, pairs_file, entries, extra=None):
    """cache_manifest.json next to the caches (scripts/prepare_cache.py)."""
    import datetime
    files = {name: _sha256_file(p) if os.path.exists(p) else None for name, p in cache_files(config).items()}
    data = {'pairs_file': pairs_file, **manifest_identity(config, pairs_file), 'entries': entries,
            'files_sha256': files, 'created': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
            **(extra or {})}
    path = os.path.join(os.path.dirname(cache_file(config)) or '.', MANIFEST)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=1, default=str)
    return path, data


def check_cache_manifest(config, pairs_file):
    """cache_read_only (11-03 C1), before anything is read: the cache directory has a cache_manifest.json whose
    pairs sha256, profile_model, service, generation keys and file sha256s match this run (ConfigError otherwise).
    A manifest may opt into ``allow_pair_subset: true``. In that case a different input must be a non-empty
    subset of the registered ``pairs_file``; that original file must still match ``pairs_sha256``. Model,
    generation settings and cache-file hashes remain exact checks, and build_profiles still verifies each
    user's history-based cache key. Without the opt-in the input-file hash must match exactly.
    Returns the manifest."""
    folder = os.path.dirname(cache_file(config)) or '.'
    path = os.path.join(folder, MANIFEST)
    if not os.path.exists(path):
        raise ConfigError(f"Config error: cache_read_only: {path} does not exist; prepare the cache with "
                          f"scripts/prepare_cache.py")
    with open(path, encoding='utf-8') as f:
        manifest = json.load(f)
    have = manifest_identity(config, pairs_file)
    bad = [k for k, v in have.items() if json.dumps(manifest.get(k), sort_keys=True, default=str)
           != json.dumps(v, sort_keys=True, default=str)]
    if 'pairs_sha256' in bad and manifest.get('allow_pair_subset') is True:
        registered = manifest.get('pairs_file')
        if (registered and pairs_file and os.path.isfile(registered) and os.path.isfile(pairs_file)
                and _sha256_file(registered) == manifest.get('pairs_sha256')):
            try:
                columns = ['user_id', 'item_id']
                original = pd.read_csv(registered, dtype=str, keep_default_na=False, usecols=columns)
                requested = pd.read_csv(pairs_file, dtype=str, keep_default_na=False, usecols=columns)
                known = set(original[columns].itertuples(index=False, name=None))
                selected = set(requested[columns].itertuples(index=False, name=None))
                if selected and all(u and i for u, i in selected) and selected <= known:
                    bad.remove('pairs_sha256')
            except (ValueError, OSError, pd.errors.ParserError):
                pass  # A malformed or unregistered input remains a manifest mismatch.
    for name, p in cache_files(config).items():
        sha = _sha256_file(p) if os.path.exists(p) else None
        if sha != (manifest.get('files_sha256') or {}).get(name):
            bad.append(f'{name} sha256')
    if bad:
        raise ConfigError(f"Config error: cache_read_only: the cache in {folder} does not match this run "
                          f"({', '.join(bad)}); prepare it again with scripts/prepare_cache.py")
    return manifest


def read_only(config):
    """cache_read_only (11-03 C1): the profile and opening-category caches are only read."""
    return bool(config.get('cache_read_only'))


def cache_file(config):
    """Resolve the profile cache path, defaulting to user_profiles.csv in the index directory."""
    from utils.retrieval.local_index import index_dir_for
    return config.get('profile_cache_file') or os.path.join(index_dir_for(config), 'user_profiles.csv')


def load_exclusions(config):
    """{(user_id, item_id)} from profile_exclude_pairs (CSV with columns user_id,item_id), as strings."""
    path = config.get('profile_exclude_pairs')
    if _is_unset(path):
        return set()
    df = pd.read_csv(path, dtype=str)
    return set(zip(df['user_id'], df['item_id']))


SHORT_TERM_MODES = ('window', 'last_k')
DEFAULT_SHORT_TERM_MODE, DEFAULT_SHORT_TERM_K = 'last_k', 10   # Configure the number of recent liked items independently of window duration.


def short_term_spec(config):
    """('window', short_term_days) or ('last_k', short_term_k); last_k (k = 10) when short_term_mode is unset."""
    mode = str(config.get('short_term_mode') or DEFAULT_SHORT_TERM_MODE).strip().lower()
    if mode not in SHORT_TERM_MODES:
        raise ConfigError(f"Config error: 'short_term_mode' must be window or last_k, got "
                          f"'{config.get('short_term_mode')}'. Please reconfigure.")
    if mode == 'window':
        return mode, int(config.get('short_term_days') or 30)
    k = int(config.get('short_term_k') or DEFAULT_SHORT_TERM_K)
    if k < 1:
        raise ConfigError(f"Config error: 'short_term_k' must be at least 1, got {k}. Please reconfigure.")
    return mode, k


def short_term_text(config, ref):
    """How the short term is described in prompts, e.g. 'liked in the 30 days before 2020-10-10' or 'the last 5
    liked items up to 2020-10-10'."""
    mode, n = short_term_spec(config)
    return f'liked in the {n} days before {ref}' if mode == 'window' else f'the last {n} liked items up to {ref}'


def reference_date(config, interactions_df):
    """The short-term window's reference date as a Timestamp, or None without timestamps."""
    if interactions_df is None or 'timestamp' not in interactions_df.columns:
        return None
    value = config.get('profile_reference_date') or 'auto'
    if str(value).strip().lower() != 'auto':
        return pd.Timestamp(str(value))
    ts = _parse_timestamps(interactions_df['timestamp'])
    return ts.max() if ts.notna().any() else None


def _parse_timestamps(series):
    ts = pd.to_datetime(series, unit='s', errors='coerce') if pd.api.types.is_numeric_dtype(series) else None
    if ts is None or ts.isna().all():
        ts = pd.to_datetime(series, errors='coerce')
    return ts


def check_timestamps(interactions_df, path):
    """A config error when a non-empty timestamp of interactions.csv does not parse: pandas would turn it into NaT
    without a word (e.g. a column that mixes two date formats), and that interaction would silently leave the short
    term. No timestamp column, or one without any value, means "no timestamps" (only the long term, β = 0)."""
    if interactions_df is None or 'timestamp' not in interactions_df.columns:
        return
    col = interactions_df['timestamp']
    present = col.notna() & (col.astype(str).str.strip() != '')
    if not present.any():
        return
    bad = present & _parse_timestamps(col).isna()
    if bad.any():
        first = [(int(pos) + 2, col.iloc[pos]) for pos in [i for i, b in enumerate(bad.tolist()) if b][:5]]
        shown = '; '.join(f'line {line}: {value!r}' for line, value in first)
        raise ConfigError(f"Config error: {int(bad.sum())} non-empty timestamp(s) in {path} do not parse as a date "
                          f"(first ones, line numbers counting the header as line 1: {shown}). Use one format for the "
                          f"whole column (e.g. YYYY-MM-DD, or Unix seconds), or leave the column empty for no "
                          f"timestamps.")


def compute_feature_stats(subset, col_category, col_title):
    """Feature counts of liked items: categories (top 8), original languages (top 5), sample titles (8)."""
    stats = {}
    if col_category in subset.columns:
        counts = {}
        for val in subset[col_category].dropna().astype(str):
            for g in (x.strip() for x in val.split(',')):
                if g:
                    counts[g] = counts.get(g, 0) + 1
        if counts:
            stats['genres'] = dict(sorted(counts.items(), key=lambda x: (-x[1], x[0]))[:8])
    if 'original_language' in subset.columns:
        langs = subset['original_language'].dropna().value_counts()
        langs = langs.sort_index().sort_values(ascending=False, kind='stable').head(5).to_dict()
        if langs:
            stats['languages'] = {str(k): int(v) for k, v in langs.items()}
    if col_title in subset.columns:
        stats['sample_titles'] = subset[col_title].dropna().astype(str).tolist()[:8]
    return stats


LIKE_RULES = ('threshold', 'implicit')


def like_rule(config):
    """like_rule: threshold ("liked" = rating > rating_threshold; default) or implicit (every interaction
    is liked)."""
    r = config.get('like_rule')
    r = 'threshold' if r is None or str(r).strip() == '' else str(r).strip().lower()
    if r not in LIKE_RULES:
        raise ConfigError(f"Config error: 'like_rule' must be one of {', '.join(LIKE_RULES)}, got {config.get('like_rule')!r}. "
                          f"Please reconfigure.")
    return r


def rating_scale(config):
    """rating_scale [min, max] of the interactions' ratings as floats, or None when unset."""
    v = config.get('rating_scale')
    if v is None:
        return None
    try:
        lo, hi = (float(x) for x in v)
    except (TypeError, ValueError):
        raise ConfigError(f"Config error: 'rating_scale' must be [min, max], got {v!r}. Please reconfigure.")
    if lo > hi:
        raise ConfigError(f"Config error: 'rating_scale' must be [min, max] with min <= max, got {v!r}.")
    return lo, hi


def rating_threshold(config):
    """The threshold of the threshold rule (None for the implicit rule)."""
    if like_rule(config) != 'threshold':
        return None
    t = config.get('rating_threshold')
    if t is None:
        raise ConfigError("Config error: like_rule 'threshold' needs 'rating_threshold' in the dataset config "
                          "(\"liked\" = rating > rating_threshold). Please reconfigure.")
    try:
        return float(t)
    except (TypeError, ValueError):
        raise ConfigError(f"Config error: 'rating_threshold' must be a number, got {t!r}. Please reconfigure.")


def check_rating_config(config, interactions_df=None):
    """At the start of a run: like_rule, rating_scale and rating_threshold are consistent — the threshold
    rule has a threshold, which lies in [min, max) of rating_scale — and, given the interactions, every rating lies
    within rating_scale; profile_vector_weighting rating needs rating_scale. Any problem is a config error
    (ValueError; run_simulation stops with exit code 3)."""
    rule, scale, t = like_rule(config), rating_scale(config), rating_threshold(config)
    if rule == 'threshold' and scale is not None and not (scale[0] <= t < scale[1]):
        raise ConfigError(f"Config error: rating_threshold {t:g} is not within rating_scale [{scale[0]:g}, {scale[1]:g}) "
                         f"(\"liked\" = rating > threshold). Please reconfigure.")
    if str(config.get('profile_vector_weighting') or 'none').lower() == 'rating' and scale is None:
        raise ConfigError("Config error: profile_vector_weighting 'rating' needs 'rating_scale' in the dataset config.")
    col = config.get('col_rating')
    if interactions_df is None or scale is None or col not in interactions_df.columns:
        return
    r = pd.to_numeric(interactions_df[col], errors='coerce')
    bad = interactions_df[r.notna() & ((r < scale[0]) | (r > scale[1]))]
    if len(bad):
        raise ConfigError(f"Config error: {len(bad)} rating(s) in column '{col}' outside rating_scale "
                          f"[{scale[0]:g}, {scale[1]:g}] (e.g. {bad[col].iloc[0]!r}). Please reconfigure.")


def rating_weight(rating, scale):
    """profile_vector_weighting rating: the rating normalised on rating_scale, (r - min) / (max - min); 1 when the
    scale has one value or the rating is missing."""
    if rating is None or scale is None or scale[1] == scale[0]:
        return 1.0
    return (float(rating) - scale[0]) / (scale[1] - scale[0])


def compute_layers(config, users_df, interactions_df, items_df, exclude=frozenset()):
    """Layers 1 and 2 per user id (str). Deterministic: the same inputs give the same dicts."""
    col_userid, col_itemid = config['col_userid'], config['col_itemid']
    col_rating, col_title, col_category = config['col_rating'], config['col_title'], config['col_category']
    implicit = like_rule(config) == 'implicit'
    threshold = rating_threshold(config) if interactions_df is not None else None   # rules matter only with them
    mode, n = short_term_spec(config)
    ref = reference_date(config, interactions_df)

    users = {}
    if users_df is not None:
        for _, row in users_df.iterrows():
            demo = {str(k): (v.item() if hasattr(v, 'item') else v) for k, v in row.items()
                    if k != col_userid and pd.notna(v) and str(v).strip().lower() not in DEMOGRAPHIC_SKIP}
            users[str(row[col_userid])] = {'demographics': demo}
    if interactions_df is not None:
        for uid in interactions_df[col_userid].astype(str).unique():
            users.setdefault(uid, {'demographics': {}})

    items_by_id = items_df.assign(_id=items_df[col_itemid].astype(str)).drop_duplicates('_id').set_index('_id')
    inter = None
    if interactions_df is not None:
        inter = interactions_df.copy()
        inter['_uid'] = inter[col_userid].astype(str)
        inter['_iid'] = inter[col_itemid].astype(str)
        if exclude:
            inter = inter[[(u, i) not in exclude for u, i in zip(inter['_uid'], inter['_iid'])]]
        inter['_ts'] = _parse_timestamps(inter['timestamp']) if 'timestamp' in inter.columns else pd.NaT
        if 'seq' in inter.columns:                # same-day order (the de-duplicated raw order)
            inter['_seq'] = pd.to_numeric(inter['seq'], errors='coerce')

    for uid, prof in users.items():
        rows = inter[inter['_uid'] == uid] if inter is not None else None
        history, liked_long, liked_short = [], [], []
        if rows is not None and len(rows):
            order = ['_ts', '_seq'] if '_seq' in rows.columns else ['_ts', '_iid']   # seq on one day
            rows = rows.sort_values(order, kind='stable', na_position='first')
            for _, r in rows.iterrows():
                rating = r[col_rating] if col_rating in rows.columns else None
                ts = r['_ts']
                title = items_by_id[col_title].get(r['_iid']) if col_title in items_by_id.columns else None
                history.append({'item_id': r['_iid'], 'title': None if pd.isna(title) else str(title),
                                'rating': None if rating is None or pd.isna(rating) else float(rating),
                                'timestamp': None if pd.isna(ts) else ts.strftime('%Y-%m-%d')})
                liked = implicit or (rating is not None and pd.notna(rating) and float(rating) > threshold)
                if liked:
                    liked_long.append(r['_iid'])
                    if ref is not None and pd.notna(ts) and ts <= ref and (
                            mode == 'last_k' or ref - pd.Timedelta(days=n) <= ts):
                        liked_short.append(r['_iid'])      # last_k: every candidate, oldest first
        if mode == 'last_k':
            liked_short = liked_short[-n:] if len(liked_short) > n else []

        def stats(ids):
            subset = items_by_id.loc[[i for i in ids if i in items_by_id.index]]
            return compute_feature_stats(subset, col_category, col_title) if len(subset) else {}

        prof.update({'user_id': uid, 'user_demographic': demographic_text(prof),
                     'history': history, 'liked_long': liked_long, 'liked_short': liked_short,
                     'stats_long': stats(liked_long), 'stats_short': stats(liked_short),
                     'reference_date': None if ref is None else ref.strftime('%Y-%m-%d')})
    return users


def preference_vector(backend, item_ids, weights=None):
    """Mean of the items' index vectors, each L2-normalised first, re-normalised; None if no item is indexed."""
    rows, w = [], []
    index = {s: k for k, s in enumerate(backend.item_id_str)}
    for k, iid in enumerate(item_ids):
        r = index.get(str(iid))
        if r is not None:
            rows.append(r)
            w.append(1.0 if weights is None else float(weights[k]))
    if not rows:
        return None
    v = backend.vectors64[rows]
    v = v / np.linalg.norm(v, axis=1, keepdims=True)
    mean = np.average(v, axis=0, weights=np.asarray(w)) if weights is not None else v.mean(axis=0)
    norm = np.linalg.norm(mean)
    return (mean / norm).tolist() if norm > 0 else None


def attach_vectors(profiles, backend, config):
    """Layer 3 on every profile (in place): p_long, p_short."""
    by_rating = str(config.get('profile_vector_weighting') or 'none').lower() == 'rating'
    scale = rating_scale(config) if by_rating else None
    for prof in profiles.values():
        ratings = {h['item_id']: h['rating'] for h in prof.get('history', [])}
        for key, ids in (('p_long', prof.get('liked_long', [])), ('p_short', prof.get('liked_short', []))):
            w = [rating_weight(ratings.get(i), scale) for i in ids] if by_rating else None
            if w is not None and not sum(w):
                w = None                        # every liked item at the scale's minimum: equal weights
            prof[key] = preference_vector(backend, ids, w) if backend is not None and ids else None
    return profiles


def description_generation_key(config):
    """Describe the model, service, prompt and sampling settings that identify a profile-generation cache entry."""
    provider, endpoint = profile_service(config)
    return llm_calls.generation_key(config, profile_model(config), DESCRIBE_PROMPT, provider=provider,
                                    endpoint=endpoint, temperature=0, max_tokens=DESCRIBE_MAX_TOKENS,
                                    seed=int(config.get('profile_seed') or 0))


def cache_key(config, prof, items_sha, exclude):
    """Hash user history, catalogue, exclusions and generation settings to identify a reusable profile."""
    uid = prof['user_id']
    payload = {
        'interactions': prof['history'], 'items_sha256': items_sha, 'demographics': prof['demographics'],
        'profile_model': profile_model(config), 'prompt_version': PROMPT_VERSION,
        'like_rule': like_rule(config), 'rating_threshold': config.get('rating_threshold'),
        'rating_scale': rating_scale(config), 'short_term_days': config.get('short_term_days') or 30,
        'short_term_mode': short_term_spec(config)[0], 'short_term_k': int(config.get('short_term_k') or DEFAULT_SHORT_TERM_K),
        'reference_date': prof['reference_date'], 'profile_seed': config.get('profile_seed'),
        'excluded': sorted(i for u, i in exclude if u == uid),
        # 11-03 E1: provider, service address, prompt sha256 and sampling parameters
        'generation': description_generation_key(config),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode('utf-8')).hexdigest()


def describe(client_chat, config, stats, site):
    """Layer 4: one preference description from the layer-2 stats ('' without stats). profile_model,
    temperature 0, fixed seed; a failed call falls back to '' (counted)."""
    if not stats:
        return ''
    domain = config.get('role_bot', 'recommender')
    prompt = DESCRIBE_PROMPT.format(genres=stats.get('genres', {}), languages=stats.get('languages', {}),
                                    titles=stats.get('sample_titles', []), domain=domain)
    try:
        response = llm_calls.chat(client_chat, site,
            model=profile_model(config),
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=DESCRIBE_MAX_TOKENS,
            seed=int(config.get('profile_seed') or 0),
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        return llm_calls.fallback(site, e, '', config)


def _read_cache(path):
    if not os.path.exists(path):
        return {}
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    return {r['userid']: r for r in df.to_dict('records')}


def _write_cache(path, rows):
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    tmp = f'{path}.tmp-{os.getpid()}'
    pd.DataFrame(sorted(rows, key=lambda r: r['userid']), columns=CACHE_COLUMNS).to_csv(tmp, index=False)
    os.replace(tmp, path)


def build_profiles(config, client_chat, backend=None, exclude=None, users=None):
    """All four layers for every user of users.csv / interactions.csv. Returns (profiles, info, failures):
    profiles {user_id: dict}; info for the run summary; failures [(user_id, site, error type)] of failed
    description calls. Users whose cache key is unchanged reuse the cached descriptions; the others are
    redone, and only users without failed calls are written back.
    users: only these user ids get a profile (and description calls); the layers of a user do not
    depend on the other users, so each one is the same as in a full build. The cache rows of the other users are
    kept when the cache is written."""
    users_df = _read_optional(config, 'file_users')
    interactions_df = _read_optional(config, 'file_interactions')
    if interactions_df is not None:
        check_timestamps(interactions_df, os.path.join(_data_path(config), config['file_interactions']))
        check_rating_config(config, interactions_df)
    items_path = os.path.join(_data_path(config), config['file_items'])
    path = cache_file(config)
    info = {'file': path, 'sha256': None, 'profile_model': profile_model(config), 'reference_date': None,
            'users': 0, 'regenerated_users': 0, 'cache_written': None}
    if users_df is None and interactions_df is None:
        return {}, info, []
    items_df = pd.read_csv(items_path, low_memory=False)
    items_sha = _sha256_file(items_path)
    exclude = load_exclusions(config) if exclude is None else set(exclude)
    profiles = compute_layers(config, users_df, interactions_df, items_df, exclude)
    if users is not None:
        wanted = {str(u) for u in users}
        profiles = {u: p for u, p in profiles.items() if u in wanted}

    cached = _read_cache(path)
    rows, failures, regenerated, missing = [], [], 0, []
    log = llm_calls.fallback_log()
    for uid in sorted(profiles):
        prof = profiles[uid]
        key = cache_key(config, prof, items_sha, exclude)
        hit = cached.get(uid)
        if hit is not None and hit['cache_key'] == key:
            prof['user_likes_long'], prof['user_likes_short'] = hit['likes_long'], hit['likes_short']
            rows.append(hit)
            continue
        if read_only(config):                     # 11-03 C1: never generated or written in a read-only run
            missing.append(uid)
            continue
        check_profile_service(config)
        regenerated += 1
        n_logged = len(log)
        prof['user_likes_long'] = describe(client_chat, config, prof['stats_long'], 'profile_likes_long')
        prof['user_likes_short'] = describe(client_chat, config, prof['stats_short'], 'profile_likes_short')
        new_failures = [(uid, site, err) for site, err in log[n_logged:]]
        failures += new_failures
        if not new_failures:
            rows.append({'userid': uid, 'likes_long': prof['user_likes_long'],
                         'likes_short': prof['user_likes_short'], 'cache_key': key})
    if missing:
        raise ConfigError(f"Config error: cache_read_only: {len(missing)} user(s) have no cached profile description "
                          f"for this configuration in {path} (first: {', '.join(missing[:3])}); prepare the cache "
                          f"for these pairs with scripts/prepare_cache.py")
    if regenerated:
        if users is not None:                     # a partial build keeps the other users' cached rows
            rows += [r for u, r in cached.items() if u not in profiles]
        _write_cache(path, rows)
    info.update(users=len(profiles), regenerated_users=regenerated, cache_written=bool(regenerated),
                reference_date=next((p['reference_date'] for p in profiles.values() if p['reference_date']), None),
                sha256=_sha256_file(path) if os.path.exists(path) else None)
    attach_vectors(profiles, backend, config)
    return profiles, info, failures


def targets_in_history(profiles, pairs):
    """The (user, target) pairs, unique and in order, whose target is among the user's liked items of the profile
    (after profile_exclude_pairs): the profile, p_long and the descriptions then hold
    the target. Only reported; nothing is changed."""
    out, seen = [], set()
    for user_id, item_id in pairs:
        key = (str(user_id), str(item_id))
        if key in seen:
            continue
        seen.add(key)
        if key[1] in (profiles.get(key[0]) or {}).get('liked_long', []):
            out.append(key)
    return out


def guest_profiles(config, users_df, userid_col):
    """user_guest strategy: layer 1 only (no history, no vectors, no descriptions)."""
    out = {}
    for _, row in users_df.iterrows():
        demo = {str(k): (v.item() if hasattr(v, 'item') else v) for k, v in row.items()
                if k != userid_col and pd.notna(v) and str(v).strip().lower() not in DEMOGRAPHIC_SKIP}
        out[str(row[userid_col])] = {'user_id': str(row[userid_col]), 'demographics': demo,
                                     'user_demographic': demographic_text({'demographics': demo}), 'history': [],
                                     'liked_long': [], 'liked_short': [], 'stats_long': {}, 'stats_short': {},
                                     'user_likes_long': '', 'user_likes_short': '', 'p_long': None, 'p_short': None,
                                     'reference_date': None}
    return out


def demographic_text(prof):
    """Layer 1 as one plain line, e.g. 'birthyear 1990, gender Male, nationality South Korea'."""
    return ', '.join(f'{k} {v}' for k, v in (prof.get('demographics') or {}).items())


# ── Layer selection per (stage, role): ──────────────────────

BOT_PROFILE_ACCESS = ('none', 'history', 'full')
USER_STAGES = {'user_request', 'user_answer', 'user_rejection', 'user_chitchat'}
BOT_STAGES = {'bot_chitchat', 'bot_rec_explanation', 'bot_closing_success'}
NO_PROFILE_STAGES = {'user_answer_attribute', 'bot_question', 'bot_closing_failed', 'query', 'constraints'}
STAGES = USER_STAGES | BOT_STAGES | NO_PROFILE_STAGES
HEADER = 'Background information about the user (NOT part of this conversation; the user has not said any of it):'


def check_bot_profile_access(config):
    """Validate and return the recommender profile-access mode; raise ConfigError if unsupported."""
    value = str(config.get('bot_profile_access') or 'full').strip().lower()
    if value not in BOT_PROFILE_ACCESS:
        raise ConfigError(f"Config error: 'bot_profile_access' must be one of {', '.join(BOT_PROFILE_ACCESS)}, "
                          f"got {config.get('bot_profile_access')!r}.")
    return value


def _counts(d):
    return ', '.join(f'{k} ({v})' for k, v in d.items())


def _split(value):
    return {x.strip().lower() for x in str(value or '').split(',') if x.strip() and str(value).lower() != 'nan'}


def _overlap(stats, target, config):
    """The parts of the stats that overlap with the target item: its categories and its original language."""
    if not stats or target is None:
        return {}
    cats = _split(target.get(config['col_category']))
    lang = str(target.get('original_language') or '').strip().lower()
    out = {}
    genres = {g: n for g, n in (stats.get('genres') or {}).items() if g.lower() in cats}
    if genres:
        out['genres'] = genres
    langs = {l: n for l, n in (stats.get('languages') or {}).items() if lang and str(l).lower() == lang}
    if langs:
        out['languages'] = langs
    return out


def _stats_line(label, stats):
    parts = []
    if stats.get('genres'):
        parts.append(f"categories {_counts(stats['genres'])}")
    if stats.get('languages'):
        parts.append(f"original languages {_counts(stats['languages'])}")
    if stats.get('sample_titles'):
        parts.append(f"liked titles: {'; '.join(stats['sample_titles'])}")
    return f"- {label}: " + '; '.join(parts) if parts else ''


def profile_view(profile, stage, role, config, target=None):
    """The profile background for one prompt: (text, parts). text is '' when nothing may be used (then the prompt
    has no background paragraph). parts lists the profile parts used; it is logged and counted
    (llm_calls.note_profile_use). target: the target item row, for the user's request / answers / rejection
    reasons, which may only mention preferences that overlap with the target."""
    if stage not in STAGES:
        raise ValueError(f'unknown profile stage {stage!r}')
    profile = profile or {}
    ref = profile.get('reference_date')
    recent = short_term_text(config, ref)
    long_s, short_s = profile.get('stats_long') or {}, profile.get('stats_short') or {}
    demo = demographic_text(profile) or str(profile.get('user_demographic') or '').strip()
    if demo.lower() in DEMOGRAPHIC_SKIP:
        demo = ''
    lines, parts = [], []

    def add(part, line):
        if line:
            lines.append(line)
            parts.append(part)

    if stage in NO_PROFILE_STAGES:
        pass
    elif stage in ('user_request', 'user_answer', 'user_rejection'):
        # user_rejection (11-03 R6): the same parts as the request / answers, so that the reason
        # follows the target, plus the liked titles for the tone; no preference summary (desc_long / desc_short)
        add('demographics', demo and f"- Who you are (use only for your tone and wording, never state it): {demo}")
        ol, os_ = _overlap(long_s, target, config), _overlap(short_s, target, config)
        add('stats_long', ol and _stats_line('Your long-term liking that fits what you want now', ol))
        add('stats_short', os_ and _stats_line(f'Your recent liking ({recent}) that fits what you want now', os_))
        if stage == 'user_rejection':
            titles = long_s.get('sample_titles') or []
            add('liked_titles', titles and "- Titles you have liked (use only for your tone and wording, never name "
                f"them): {'; '.join(titles)}")
    else:
        access = 'full' if role == 'user' else check_bot_profile_access(config)
        if access != 'none':
            if access == 'full' and stage != 'bot_rec_explanation':
                hint = ('use only for your tone and wording, never state it' if role == 'user'
                        else 'use only implicitly, for tone, wording and examples; never state age, gender, '
                             'nationality or similar')
                add('demographics', demo and f"- Demographics ({hint}): {demo}")
            add('stats_long', _stats_line('Long-term viewing history (counts of liked items)', long_s))
            if short_s:
                add('stats_short', _stats_line(f'Recent viewing history ({recent})', short_s))
            elif long_s:
                lines.append('- There is no recent viewing history: do not say "recently" or "lately".')
            desc_l = str(profile.get('user_likes_long') or '').strip()
            desc_s = str(profile.get('user_likes_short') or '').strip()
            add('desc_long', desc_l and desc_l.lower() != 'nan'
                and f"- Long-term preference summary (the counts above take precedence): {desc_l}")
            add('desc_short', short_s and desc_s and desc_s.lower() != 'nan'
                and f"- Recent preference summary (the counts above take precedence): {desc_s}")
            if parts and role == 'bot':
                lines.append('- When you mention these preferences, present them as coming from the user\'s '
                             'viewing history, never as something the user said in this conversation.')
    text = (HEADER + '\n' + '\n'.join(lines)) if parts else ''
    llm_calls.note_profile_use(stage, role, parts)
    logger.info(f"profile_use user={profile.get('user_id')} stage={stage} role={role} parts={','.join(parts) or '-'}")
    return text, parts


# ── Checks for personalised text (design §3) ─────────────────────────────────────────────────────────────────

_QUOTED = re.compile(r'["“”«»]([^"“”«»\n]{2,80})["“”«»]')


def _catalogue_titles(backend, config):
    from utils.retrieval.backend import lazy
    col = config['col_title']
    # longest first; ties by the title itself (a set's order depends on PYTHONHASHSEED)
    return lazy(backend, ('titles', col), lambda: sorted({str(it.get(col)).strip() for it in backend.items
                                                          if it.get(col)}, key=lambda t: (-len(t), t)))


_ITALIC = re.compile(r'(?<![\w*_])(\*{1,2}|_{1,2})(?=\S)([^*_\n]{2,80}?)(?<=\S)\1(?![\w*_])')


def _title_cased(span, title):
    """The text span is written like the title: every word capitalised in the title is capitalised in the span."""
    return all(not t[:1].isupper() or s[:1].isupper() for t, s in zip(title.split(), span.split()))


# optional generation (rec_line_mode llm, utils/rec_line.py): an unquoted one-word title right after one of these words (or after one
# of them and one lowercase word) is an ordinary noun ("the rural South", "under the Stars"), not the film
_DETERMINERS = {'the', 'a', 'an', 'this', 'that', 'these', 'those', 'its', 'their', 'his', 'her', 'our', 'your', 'my'}


def _after_determiner(before):
    words = re.findall(r"[A-Za-z'’]+", before)[-2:]
    return bool(words) and (words[-1].lower() in _DETERMINERS or
                            (len(words) == 2 and words[0].lower() in _DETERMINERS and words[1].islower()))


def mentioned_titles(text, backend, config, determiners=False):
    """Titles a generated sentence mentions (#34 / #32): every quoted span and every markdown
    italic or bold span ("*Trumbo*"; a name set off this way counts as a title even when it is not in the catalogue);
    catalogue titles of two or more words found unquoted only when written as titles (whole words, each word that is
    capitalised in the title capitalised in the text: "you'd love The Mark" counts, "missed the mark" does not);
    and one-word catalogue titles found capitalised and not as the first word of a sentence (names.COMMON words and
    the catalogue's category values excepted: "a Western vibe" names a genre, not the film Western). determiners
    (optional generation recommendation line only; False = default generation): such a one-word title right after a determiner is not counted."""
    from utils.names import COMMON
    from utils.retrieval.backend import lazy
    cat = config.get('col_category')
    categories = lazy(backend, ('category_words', cat), lambda: {
        p.strip().lower() for it in backend.items for p in re.split(r'[,|;/]', str(it.get(cat) or '')) if p.strip()})
    text = text or ''
    found = {m.group(1).strip() for m in _QUOTED.finditer(text)}
    found |= {m.group(2).strip() for m in _ITALIC.finditer(text)}
    lowered = text.lower()
    for title in _catalogue_titles(backend, config):
        words = title.split()
        if len(words) >= 2:
            for m in re.finditer(r'(?<!\w)' + re.escape(title.lower()) + r'(?!\w)', lowered):
                if _title_cased(text[m.start():m.end()], title):
                    found.add(title)
                    break
        elif len(words) == 1 and title[:1].isupper() and title.lower() not in COMMON and len(title) > 2 and \
                title.lower() not in categories:
            for m in re.finditer(r'(?<![\w\'’])' + re.escape(title) + r'(?![\w\'’])', text):
                before = text[:m.start()].rstrip(' "“*_(')
                if before and before[-1] not in '.!?:;\n' and not (determiners and _after_determiner(before)):
                    found.add(title)                    # not the first word of a sentence
                    break
    return found


def titles_allowed(text, profile, backend, config, extra=(), determiners=False):
    """design §3: a title the recommender mentions must be in the user's history and in the catalogue (`extra`:
    also allowed, e.g. the accepted item in the closing, or the titles the recommender recommended earlier in this
    conversation). True when every mentioned title is allowed."""
    if backend is None or not text:
        return True
    catalogue = {t.lower() for t in _catalogue_titles(backend, config)}
    history = {str(h.get('title')).lower() for h in (profile or {}).get('history', []) if h.get('title')}
    allowed = (history & catalogue) | {str(e).lower() for e in extra}
    return all(t.lower() in allowed for t in mentioned_titles(text, backend, config, determiners))


def similar_liked_item(profile, item_id, backend, config):
    """The user's liked item most similar to item_id (cosine of the index vectors), if it shares a category with it
    and the cosine is at least history_similarity_threshold; else None. Returns (title, cosine)."""
    liked = (profile or {}).get('liked_long') or []
    if backend is None or not liked:
        return None
    index = {s: k for k, s in enumerate(backend.item_id_str)}
    r = index.get(str(item_id))
    if r is None:
        return None
    cat, col_title = config['col_category'], config['col_title']
    v = backend.vectors64[r] / np.linalg.norm(backend.vectors64[r])
    cats = _split(backend.items[r].get(cat))
    best = None
    for iid in liked:
        k = index.get(str(iid))
        if k is None or k == r or not (cats & _split(backend.items[k].get(cat))):
            continue
        cos = float(v @ (backend.vectors64[k] / np.linalg.norm(backend.vectors64[k])))
        if best is None or cos > best[1]:
            best = (str(backend.items[k].get(col_title)), cos)
    threshold = config.get('history_similarity_threshold')
    if threshold is None:                       # set per dataset; unset = never
        return None
    return best if best is not None and best[1] >= float(threshold) else None


def note_use(profile, stage, role, parts):
    """Log and count one use of the profile outside profile_view (e.g. the verified similar title)."""
    llm_calls.note_profile_use(stage, role, parts)
    logger.info(f"profile_use user={(profile or {}).get('user_id')} stage={stage} role={role} "
                f"parts={','.join(parts) or '-'}")
