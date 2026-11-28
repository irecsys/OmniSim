"""
utils.derived — columns derived from the items CSV by code.

A dataset config may name columns computed from another column with a function, e.g. H&M:

    derived_columns:
      product_type: {from: item_type, function: utils.hm.preprocessor.clean_item_type}

They are added when the index is built (utils.retrieval.local_index) and when the items are loaded
(utils.dataset.Dataset), with the same function, so data/ is never rewritten and both see the same values. The
function gets one cell value and returns a string; it must be deterministic. A derived column that the CSV already
has is computed again (the function is the source of truth).
"""
import importlib

import pandas as pd

from utils.llm_calls import ConfigError


def derived_columns(config):
    """{name: (source column, function)} of the dataset's derived_columns ({} when unset). A spec without `from` or
    `function`, or a function that cannot be imported, is a configuration error."""
    spec = config.get('derived_columns') or {}
    if not isinstance(spec, dict):
        raise ConfigError(f"Config error: 'derived_columns' must be a mapping, got {spec!r}. Please reconfigure.")
    out = {}
    for name, s in spec.items():
        if not isinstance(s, dict) or not s.get('from') or not s.get('function'):
            raise ConfigError(f"Config error: derived column '{name}' needs 'from' and 'function', got {s!r}.")
        module, _, attr = str(s['function']).rpartition('.')
        try:
            fn = getattr(importlib.import_module(module), attr)
        except (ImportError, AttributeError, ValueError) as e:
            raise ConfigError(f"Config error: derived column '{name}': cannot import {s['function']!r} ({e}).")
        out[name] = (s['from'], fn)
    return out


def add_derived_columns(config, df):
    """df with the derived columns added (in place; returned for convenience). A missing source column is a
    configuration error; an empty source value gives ''."""
    for name, (source, fn) in derived_columns(config).items():
        if source not in df.columns:
            raise ConfigError(f"Config error: derived column '{name}' needs the column '{source}', which the items "
                              f"file does not have.")
        df[name] = [fn(v) if pd.notna(v) and str(v).strip() else '' for v in df[source]]
    return df
