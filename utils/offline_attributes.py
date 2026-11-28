"""Load offline attribute definitions for adaptive questioning; target_files reads per-item values.

Attributes that decide a choice of an item type but are not catalogue columns (a movie's tone, a coat's fit) are
generated once per item type, offline, by profile_model (the matching offline resources described in data/imdb_ext/README.md attributes) and kept in a
file the run reads:

  offline_attributes_file   CSV type,key,display_name,description,duplicate_of,reason,within_type_duplicate_of,rank,
                            used (dataset config; unset:
                            no offline attributes, adaptive asks the schema attributes only). key: the internal name
                            (the values file is keyed by it); display_name: the natural-language name that enters
                            every prompt and the dialogue (lowercase words, single spaces; 11-01,
                            rule 2); duplicate_of: the schema attribute it repeats in meaning (judged offline by
                            profile_model, then the synonym table; rule 1), empty when none;
                            within_type_duplicate_of: the kept attribute of the same type it repeats (F1b); rank: the
                            kept attributes by their weight on the user's choice, 1 first (F1b); used = false: a
                            duplicate, or left out by the selection. max_offline_attributes_per_type: the first K by
                            rank of each type (null: all). Next to it <file>.meta.json: the generating and
                            judging model, prompt sha256, data sha256, date, per type the results. The run summary
                            gives the file's sha256.
  item_type_field           the catalogue column of the item types (H&M product_type); unset: the whole dataset is
                            one type, every row of the file applies (imdb_ext: "movie").

Paper Eq. 2: the recommender takes the attributes of the type the user named in the dialogue (the opening
category), never the target's type; a category that names no type of the file gives no offline attribute
(counted type_unmatched).
"""
import hashlib
import json
import os
import threading

import pandas as pd

from utils import llm_calls
from utils.llm_calls import ConfigError

COLUMNS = ('type', 'key', 'display_name', 'description', 'duplicate_of', 'reason', 'within_type_duplicate_of',
           'rank', 'used')
REQUIRED = ('type', 'key', 'used')                 # display_name: derived from the key when absent
_cache = {}
_lock = threading.Lock()


def _unset(value):
    return value is None or str(value).strip().lower() in ('', 'none', '~', 'null')


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def norm(text):
    """An attribute name compared ignoring case, '_' / '-' and repeated spaces."""
    return ' '.join(str(text).strip().lower().replace('_', ' ').replace('-', ' ').split())


def natural_name(text):
    """A natural-language attribute name: every character that is not a letter becomes a space, lowercase, single
    spaces ('character_arc' -> 'character arc', 'colorName' -> 'color name')."""
    import re
    text = re.sub(r'(?<=[a-z])(?=[A-Z])', ' ', str(text))
    return ' '.join(re.sub(r'[^A-Za-z]+', ' ', text).lower().split())


def display_name(config, key, item_type=None):
    """The name of an offline attribute in the prompts and the dialogue: its display_name in the file (the key made
    natural when absent; 11-01, rule 2). item_type: the type the conversation's offline
    attributes come from (for_category's match; 11-02 R5, K2): the file's row of that type and key, since one key
    may have a different display name per type ("structure": blazer structure for blazers, bag structure for bags);
    without it (one type, or no type field) the name by key when the option is disabled."""
    info = load(config) or {}
    if item_type is not None:
        name = info.get('typed_names', {}).get((norm(item_type), key))
        if name:
            return name
    return info.get('names', {}).get(key) or natural_name(key)


def max_per_type(config):
    """max_offline_attributes_per_type (b, 11-01): an integer of at least 1, or null (no limit);
    the first K offline attributes of each type by rank are used. ConfigError for 0, a negative number, a non-integer,
    a string or a boolean."""
    value = config.get('max_offline_attributes_per_type')
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ConfigError(f"Config error: 'max_offline_attributes_per_type' must be an integer of at least 1 (the most "
                          f"offline attributes of one item type) or null, got {value!r}. Please reconfigure.")
    return value


def type_field(config):
    value = config.get('item_type_field')
    return None if _unset(value) else str(value).strip()


def attributes_file(config):
    value = config.get('offline_attributes_file')
    return None if _unset(value) else str(value).strip()


def meta_path(path):
    return f'{path}.meta.json'


def load(config):
    """The offline attributes file as {'path', 'sha256', 'types': {type (normalized): [attribute,...]} (used rows
    only, file order), 'all_types', 'attributes', 'meta'}; None when offline_attributes_file is unset.
    ConfigError when it is set but missing or malformed (with the command that writes it)."""
    path = attributes_file(config)
    if path is None:
        return None
    with _lock:
        if path in _cache:
            return _cache[path]
        if not os.path.exists(path):
            raise ConfigError(f"Config error: offline_attributes_file '{path}' does not exist. "
                              f"Select the supplied offline attributes (data/imdb_ext/README.md), or unset "
                              f"offline_attributes_file to use schema attributes only. Please reconfigure.")
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
        missing = [c for c in REQUIRED if c not in df.columns]
        if missing:
            raise ConfigError(f"Config error: offline_attributes_file '{path}' lacks the column(s) "
                              f"{', '.join(missing)} (expected {', '.join(COLUMNS)}). Please reconfigure.")
        bad = sorted({v for v in df['used'] if v.strip().lower() not in ('true', 'false')})
        if bad:
            raise ConfigError(f"Config error: offline_attributes_file '{path}': 'used' must be true or false, got "
                              f"{', '.join(bad[:3])}. Please reconfigure.")
        types, names, ranks, typed_names = {}, {}, {}, {}
        for n, row in enumerate(df.to_dict('records')):
            key = row['key'].strip()
            if row['used'].strip().lower() == 'true' and key:
                lst = types.setdefault(norm(row['type']), [])
                if key not in lst:
                    lst.append(key)
                names[key] = natural_name(row.get('display_name') or key)
                # 11-02 R5 (K2): the display name of this type's key (one key may be named differently per type)
                typed_names[(norm(row['type']), key)] = names[key]
                rank = str(row.get('rank') or '').strip()
                ranks[(norm(row['type']), key)] = (int(float(rank)) if rank else 10 ** 6, n)
        limit = max_per_type(config)
        for t, lst in types.items():          # by rank (file order without one), the first K (F1b)
            lst.sort(key=lambda k: ranks[(t, k)])
            if limit is not None:
                del lst[limit:]
        meta = None
        if os.path.exists(meta_path(path)):
            with open(meta_path(path), encoding='utf-8') as f:
                meta = json.load(f)
        info = {'path': path, 'sha256': sha256_file(path), 'types': types, 'names': names, 'typed_names': typed_names,
                'all_types': len({norm(t) for t in df['type']}),
                'attributes': sum(len(v) for v in types.values()), 'meta': meta}
        _cache[path] = info
        return info


def check_offline_config(config):
    """Start-up check: item_type_field names a catalogue column (checked against the items when they are loaded,
    see check_type_column); max_offline_attributes_per_type is valid; offline_attributes_file, when set, can be
    read."""
    max_per_type(config)
    load(config)


def check_type_column(config, df_items):
    field = type_field(config)
    if field is not None and df_items is not None and field not in df_items.columns:
        raise ConfigError(f"Config error: item_type_field '{field}' is not a column of the items. Please "
                          f"reconfigure.")


def for_category(config, category):
    """The offline attributes for the type the user named (Eq. 2: the dialogue's category, never the target's):
    (attributes, matched). Without item_type_field, every used row of the file applies (one type); with it, the
    category must name a type of the file (ignoring case), else ([], False). ([], True) without a file."""
    info = load(config)
    if info is None:
        return [], True
    if type_field(config) is None:
        out = []
        for attrs in info['types'].values():
            out += [a for a in attrs if a not in out]
        return out, True
    if category is None or norm(category) not in info['types']:
        return [], False
    return list(info['types'][norm(category)]), True


def answer_value(config, client_chat, attribute, item_info, details, item_type=None):
    """The user side (it reads the target): the target's value of an offline attribute (decision 2f; second
    review B1). With offline_attribute_values_file: the file's value for the target (written offline by
    profile_model from the same details; no call). Without it: extracted now from the details by profile_model, so
    the answer does not change with the chat model. None when the text does not say (the user then answers no
    particular requirement, a pass turn). Never used by the recommender."""
    from utils.target_files import lookup, path_of
    if path_of(config, 'offline_attribute_values_file') is not None:
        row = item_info.iloc[0] if hasattr(item_info, 'iloc') and not item_info.empty else item_info
        values = lookup(config, 'offline_attribute_values_file', row.get(config['col_itemid'])) or {}
        return values.get(attribute)
    from utils.profiles import profile_model
    from utils.utils import extract_attribute_value
    return extract_attribute_value(config, client_chat, attribute, item_info, details, model=profile_model(config),
                                   item_type=item_type)


def summary_info(config):
    """The run summary's file part of the offline_attributes block (None without a file)."""
    try:
        info = load(config)
    except ConfigError:
        return None
    if info is None:
        return None
    meta = info.get('meta') or {}
    return {'file': info['path'], 'sha256': info['sha256'], 'item_type_field': type_field(config),
            'types': info['all_types'], 'types_with_attributes': len(info['types']),
            'attributes_used': info['attributes'], 'generated_by': meta.get('model'),
            'prompt_sha256': meta.get('prompt_sha256')}
