"""
utils.user_variants — the variant pools of the user's fixed lines (requirement reranking.9): the rejection without a reason (user_rejections), the acceptance (user_acceptance_single), the no-preference
answers (adaptive_no_preference, plot_no_preference_replies). Written once by
the offline phrase preparation process (profile_model, the same checks as the recommender's pools) into
user_phrase_variants_file; read here without an LLM call.

pool(config, group, base): the templates `base` followed by the variants of the activity's group (general when the
activity has none), without duplicates (lowercase letters and placeholders compared). The caller draws from the result
with llm_calls.draw_template (not repeated until the pool is exhausted), so with the key unset the list and every draw
are those of default generation. The use is counted in the run summary (rc2_checks.user_variants).
"""
import os
import re
import threading

import yaml

from utils import llm_calls

_cache, _lock = {}, threading.Lock()


def _load(path):
    with _lock:
        if path not in _cache:
            _cache[path] = yaml.safe_load(open(path, encoding='utf-8')) or {}
        return _cache[path]


def _key(text):
    return re.sub(r'[^a-z0-9{}]+', '', str(text).lower())


def pool(config, group, base):
    """`base` and the variants of user_phrase_variants_file's `group` for the activity; `base` when the key is unset."""
    path = (config or {}).get('user_phrase_variants_file')
    if path in (None, '', '~'):
        return base
    if not os.path.exists(str(path)):
        llm_calls.note_rc2('user_variants', 'file_missing')
        return base
    from utils.opening import activity
    groups = (_load(str(path)) or {}).get(group) or {}
    entries = groups.get(activity(config)) or groups.get('general') or []
    out, seen = list(base), {_key(b) for b in base}
    for e in entries:
        for v in e.get('variants') or []:
            if _key(v) not in seen:
                seen.add(_key(v))
                out.append(v)
    llm_calls.note_rc2('user_variants', group)
    return out
