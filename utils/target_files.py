"""
utils.target_files — per-target files written offline by profile_model ( batch 3): the plot premise's
tags (premise_tags_file) and the offline attributes' values (offline_attribute_values_file). Both are read by the
user side only (they hold the target's data); the recommender and the code that chooses the questions never call
this module (the development validation record scans for it).

A set file must hold every target of the run: quick_start checks the tasks before any conversation is dispatched
(ConfigError otherwise). Unset: the user side extracts at run time with profile_model (the library default).
"""
import hashlib
import json
import os
import threading

import pandas as pd

from utils.llm_calls import ConfigError

KEYS = {'premise_tags_file': 'tags', 'offline_attribute_values_file': 'values'}
_cache = {}
_lock = threading.Lock()


def _unset(value):
    return value is None or str(value).strip().lower() in ('', 'none', '~', 'null')


def path_of(config, key):
    value = config.get(key)
    return None if _unset(value) else str(value).strip()


def meta_path(path):
    return f'{path}.meta.json'


def _sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def load(config, key):
    """{'path', 'sha256', 'rows': {item id: value}, 'meta'} for premise_tags_file (value: the list of tags) or
    offline_attribute_values_file (value: {attribute: value or None}); None when the key is unset."""
    path = path_of(config, key)
    if path is None:
        return None
    with _lock:
        if path in _cache:
            return _cache[path]
        if not os.path.exists(path):
            raise ConfigError(f"Config error: {key} '{path}' does not exist. Write it with the bundled resources described in resources/imdb_ext/README.md, or unset "
                              f"{key} (the user side then extracts at run time). Please reconfigure.")
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
        _check_one_row(df, key, path)
        rows = {}
        if KEYS[key] == 'tags':
            if not {'item_id', 'tags'} <= set(df.columns):
                raise ConfigError(f"Config error: {key} '{path}' needs the columns item_id, tags. Please reconfigure.")
            for r in df.itertuples(index=False):
                rows[str(r.item_id)] = [t for t in json.loads(r.tags or '[]') if isinstance(t, str)]
        else:
            if not {'item_id', 'attribute', 'value'} <= set(df.columns):
                raise ConfigError(f"Config error: {key} '{path}' needs the columns item_id, attribute, value. Please "
                                  f"reconfigure.")
            for r in df.itertuples(index=False):
                rows.setdefault(str(r.item_id), {})[r.attribute] = r.value.strip() or None
        meta = None
        if os.path.exists(meta_path(path)):
            with open(meta_path(path), encoding='utf-8') as f:
                meta = json.load(f)
        info = {'path': path, 'sha256': _sha(path), 'rows': rows, 'meta': meta}
        _cache[path] = info
        return info


def _check_one_row(df, key, path):
    """One row per target (per target and attribute in the values file) and one part per target (J1): a target written twice is a ConfigError, not silently overwritten by file order."""
    if 'item_id' not in df.columns:
        return
    cols = ['item_id'] + (['attribute'] if KEYS[key] != 'tags' and 'attribute' in df.columns else [])
    dup = df[df.duplicated(cols, keep=False)]
    parts = df.groupby('item_id')['part'].nunique() if 'part' in df.columns else pd.Series(dtype=int)
    twice = sorted(set(dup['item_id']) | set(parts[parts > 1].index))
    if twice:
        raise ConfigError(f"Config error: {len(twice)} target(s) appear more than once in {key} '{path}' (e.g. "
                          f"{', '.join(twice[:3])}); each target has one row (per attribute), in one part. Please "
                          f"rewrite the file.")


def lookup(config, key, item_id):
    """The file's entry for the target (the user side only); ConfigError when the target is not in the file."""
    info = load(config, key)
    if info is None:
        return None
    if str(item_id) not in info['rows']:
        raise ConfigError(f"Config error: target {item_id} is not in {key} '{info['path']}'. "
                          f"Select matching resources (resources/imdb_ext/README.md), or unset {key}.")
    return info['rows'][str(item_id)]


def check_targets(config, item_ids):
    """Start-up check (quick_start, before dispatching): every target of the run is in each set file."""
    for key in KEYS:
        info = load(config, key)
        if info is None:
            continue
        missing = sorted({str(i) for i in item_ids if i is not None} - set(info['rows']))
        if missing:
            raise ConfigError(f"Config error: {len(missing)} target(s) of this run are not in {key} '{info['path']}' "
                              f"(first: {', '.join(missing[:3])}). Select matching resources "
                              f"(resources/imdb_ext/README.md) or unset {key}. Please reconfigure.")



def summary_info(config, key):
    try:
        info = load(config, key)
    except ConfigError:
        return None
    if info is None:
        return None
    meta = info.get('meta') or {}
    return {'file': info['path'], 'sha256': info['sha256'], 'targets': len(info['rows']),
            'generated_by': meta.get('model')}
