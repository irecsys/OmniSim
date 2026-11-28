"""Prepare profile and opening-category caches for subsequent read-only simulation runs.

For the users and targets of the configured pairs file (input_pairs_file, or --pairs), in the directory of
profile_cache_file, which must be empty (require_fresh_cache; the directory is then marked as this preparation's):
  - the profile descriptions of the pairs' users (utils.profiles.build_profiles; layer 4, profile_model)
  - the tier-2 opening category of every target that needs one (utils.opening.category_from_text; profile_model)
No dialogue is made. The calls go to the chat client, so the chat service must be profile_model's service
(profile_provider / profile_endpoint; checked). Then cache_manifest.json: the pairs file and its sha256, profile_model,
profile_provider, profile_endpoint, the generation keys of both caches (llm_calls.generation_key), the entries, the
sha256 of each cache file, the time. A run with cache_read_only: true checks the manifest at start-up and only reads
the caches (any chat model: the keys hold profile_model and its service, not the chat model).

A script, as the other generation steps (the matching offline resources described in data/imdb_ext/README.md, scripts/build_local_index.py): run.py makes
dialogues. cache_read_only in the config is ignored here.

Exit status: 0 done; 3 a configuration error; 1 a failed call (failed users are not cached; the manifest is not
written, so a read-only run refuses the directory).

Usage:
    python scripts/prepare_cache.py --config "configs/imdb_ext/imdb_ext.yaml /path/to/profile-service.yaml /path/to/fresh-cache.yaml"

The overlays must select the matching profile-generation service and an empty,
writable profile_cache_file directory with require_fresh_cache: true. Do not use
resources/imdb_ext/profiles as an output directory. The bundled default cache
already exists and does not need this preparation step.
"""
import argparse
import datetime
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils import llm_calls, llm_replay, opening, profiles          # noqa: E402
from utils.configurator import Config                               # noqa: E402
from utils.llm_calls import ConfigError                             # noqa: E402


def _pairs(path):
    df = pd.read_csv(path, dtype=str)
    user_col = 'user_id' if 'user_id' in df.columns else df.columns[0]
    item_col = 'item_id' if 'item_id' in df.columns else df.columns[1]
    return list(zip(df[user_col].astype(str), df[item_col].astype(str)))


def prepare(config, client_chat, pairs_file):
    """Generate both caches for the pairs and write the manifest. Returns (manifest path, manifest)."""
    from utils.dataset import Dataset
    if not config.get('require_fresh_cache'):
        raise ConfigError("Config error: prepare_cache needs require_fresh_cache: true (an empty cache directory)")
    config['cache_read_only'] = False
    profiles.check_profile_service(config)
    stamp = datetime.datetime.now().strftime('%Y%m%d%H%M%S')
    profiles.check_fresh_cache(config, stamp, False)
    pairs = _pairs(pairs_file)
    dataset = Dataset(config)
    dataset.load_data()
    df = dataset.df_items
    col = config['col_itemid']
    items = df.drop_duplicates(col).set_index(df.drop_duplicates(col)[col].astype(str))
    users = sorted({u for u, _ in pairs})
    summary = llm_calls.RunSummary(config)
    llm_calls.activate_run(summary)
    try:
        built, info, failures = profiles.build_profiles(config, client_chat, None, users=users)
        if failures:
            raise SystemExit(f'prepare_cache: {len(failures)} description call(s) failed '
                             f'(users {sorted({str(u) for u, _, _ in failures})}); nothing more is written')
        categories, failed = {}, []
        for item in sorted({i for _, i in pairs}):
            row = items.loc[item].to_dict() if item in items.index else None
            text = opening.tier2_text(config, row)
            if text is None:
                continue
            phrase = opening.category_from_text(config, client_chat, item, text)
            (categories.__setitem__(item, phrase) if phrase is not None else failed.append(item))
        if failed:
            raise SystemExit(f'prepare_cache: {len(failed)} opening category call(s) failed (items {failed[:5]})')
    finally:
        llm_calls.activate_run(None)
    entries = {'pairs': len(pairs), 'users': len(users), 'profile_descriptions': info['users'],
               'opening_categories': len(categories)}
    calls = dict(summary.outside.calls)
    return profiles.write_manifest(config, pairs_file, entries,
                                   extra={'prepared_at_run_timestamp': stamp, 'calls': calls,
                                          'reference_date': info.get('reference_date')})


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--config', required=True, help='space-separated YAML files, later ones override')
    ap.add_argument('--pairs', default=None, help='pairs file (default: the config input_pairs_file)')
    args = ap.parse_args(argv)
    config = Config(config_file_list=args.config.split())
    pairs_file = args.pairs or config.get('input_pairs_file')
    if args.pairs:
        config['input_pairs_file'] = args.pairs
    from utils.utils import get_openai_clients
    try:
        llm_replay.start(config)
        client_chat, _ = (llm_replay.replay_clients(config) if llm_replay.active() == 'replay'
                          else get_openai_clients(config))
        path, manifest = prepare(config, client_chat, pairs_file)
        llm_replay.finish()
    except ConfigError as e:
        print(str(e), file=sys.stderr)
        return 3
    print(json.dumps({'manifest': path, 'entries': manifest['entries'], 'calls': manifest['calls'],
                      'files_sha256': manifest['files_sha256']}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
