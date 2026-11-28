"""
The order in which the recommender asks about attributes in static and adaptive mode (attribute_order): a difficulty parameter.

  random                one draw of the planned attributes per conversation (random stream 'attribute_order'); the
                        default (system.yaml). Adaptive planning combines schema and configured offline definitions
  schema                the planned order of static mode: the order of askable_attributes (unset: of item_attributes;
                        for static mode)
  llm                   Adaptive mode uses model proposals filtered to the askable schema; no offline
                        definitions are added on this path. Static mode keeps its schema order
  discriminative_desc   before each question, the attribute whose values are most spread over the current candidate
                        pool first (entropy, highest first): the questions that narrow the pool most come first
  discriminative_asc    the same, lowest first: the least useful questions first

Paper Eq. 2: the recommender sees the dialogue and the catalogue only. This module gets the attribute names, the
items of a candidate pool retrieved for the current dialogue, and the config; it has no target argument (a source
scan in the development validation record checks that). Attributes without a catalogue column (plot, tone,...) have no
entropy and keep their planned order after the column attributes; ties keep the planned order.
"""
import math
from collections import Counter

from utils import llm_calls

ORDERS = ('random', 'schema', 'llm', 'discriminative_desc', 'discriminative_asc')
DEFAULT = 'random'                  # = configs/system/system.yaml
MISSING = ('', 'nan', 'none', 'null')


def attribute_order(config):
    """The configured order, one of ORDERS (DEFAULT when not set); ConfigError for anything else."""
    value = config.get('attribute_order')
    if value in (None, ''):
        return DEFAULT
    value = str(value).strip().lower()
    if value not in ORDERS:
        raise llm_calls.ConfigError(f"Config error: 'attribute_order' must be one of {', '.join(ORDERS)}; got "
                                    f"{config.get('attribute_order')!r}. Please reconfigure.")
    return value


def is_dynamic(config):
    """True when the order is recomputed before each question from the current candidate pool."""
    return attribute_order(config).startswith('discriminative')


def planned(config, attributes):
    """The order fixed at the start of the conversation: the planned one (schema / llm), or one random draw of it."""
    attributes = list(attributes)
    if attribute_order(config) == 'random':
        llm_calls.rng(config, 'attribute_order').shuffle(attributes)
    return attributes


def _values(config, attribute, item):
    from utils.ranges import field_spec, user_value
    if field_spec(config, attribute):
        v = user_value(attribute, item, config)          # a range field: its label, as the user would say it
        return [] if v is None else [str(v)]
    v = item.get(attribute)
    if isinstance(v, (list, tuple)):
        parts = [str(x) for x in v]
    else:
        parts = str(v).split(',') if v is not None else []
    return [p.strip().lower() for p in parts if p.strip().lower() not in MISSING]


def entropy(config, attribute, pool):
    """Shannon entropy (bits) of the attribute's values over the pool items (a multi-valued field counts each
    value); items without a value count as one more value 'missing'. None when no pool item has the attribute as a
    key (a non-column attribute) or the pool is empty."""
    if not pool or not any(attribute in item for item in pool):
        return None
    counts = Counter()
    for item in pool:
        vals = _values(config, attribute, item)
        for v in vals or ['\0missing']:
            counts[v] += 1.0 / max(1, len(vals))
    total = sum(counts.values())
    return -sum(c / total * math.log2(c / total) for c in counts.values() if c > 0)


def next_attribute(config, remaining, pool=None):
    """The attribute to ask about next among `remaining` (in their planned order)."""
    remaining = list(remaining)
    order = attribute_order(config)
    if not remaining or order not in ('discriminative_desc', 'discriminative_asc'):
        return remaining[0] if remaining else None
    scored = [(entropy(config, a, pool), k, a) for k, a in enumerate(remaining)]
    with_value = [s for s in scored if s[0] is not None]
    if not with_value:
        return remaining[0]
    sign = -1 if order == 'discriminative_desc' else 1
    return min(with_value, key=lambda s: (sign * round(s[0], 9), s[1]))[2]
