"""
utils.quick_start
=================
Main simulation orchestrator for OmniSim.

Entry point:  ``run_simulation(config_file_list,...)``

Workflow
--------
1. Load and merge configuration (system defaults + dataset overrides).
2. Open the local retrieval index (built from the items CSV if missing).
3. Load dataset (items, users, interactions) and build/restore user profiles.
4. Dispatch conversation generation across strategy queues
   (user_item_pairs / item_list / user_guest / items) using a thread pool.
5. Write completed dialogues to ``chats/{dataset}/{mode}/{strategy}/{run_ts}/``.
"""

import io
import warnings
import time
import os
import json
import hashlib
import random
import traceback
import threading
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed

from logging import getLogger
from datetime import datetime
from openai import AuthenticationError, APIConnectionError, OpenAIError, RateLimitError

from utils import llm_calls
from utils.llm_calls import ConfigError
from utils.logger import init_logger
from utils.utils import init_seed, get_openai_clients
from utils.configurator import Config
from utils.dataset import Dataset
from utils.simulator import simulate_free, simulate_static, simulate_adaptive



warnings.filterwarnings("ignore")


def _pair_columns(pairs_df):
    """(user column, item column) of a pairs CSV, as the user_item_pairs strategy reads them."""
    user_col = 'user_id' if 'user_id' in pairs_df.columns else ('userid' if 'userid' in pairs_df.columns else None)
    item_col = 'item_id' if 'item_id' in pairs_df.columns else ('product_id' if 'product_id' in pairs_df.columns
                                                                else None)
    return user_col, item_col


def _check_targets_in_history(config, user_profiles, summary, logger):
    """user_item_pairs: count the pairs whose target is still among the user's liked
    items after profile_exclude_pairs; WARNING with the first 5 and the run summary ('target_in_history'). The run
    goes on and the preference vectors are not changed."""
    from utils import profiles as _profiles
    path = config.get('input_pairs_file')
    if _is_empty(path) or not os.path.exists(path):
        return
    pairs_df = pd.read_csv(path, dtype=str)
    user_col, item_col = _pair_columns(pairs_df)
    if user_col is None or item_col is None:
        return
    pairs = list(zip(pairs_df[user_col], pairs_df[item_col]))
    found = _profiles.targets_in_history(user_profiles, pairs)
    exclude = config.get('profile_exclude_pairs')
    exclude = None if _is_empty(exclude) else exclude
    summary.target_history_result(path, exclude, len(set(pairs)), found)
    if found:
        first = ', '.join(f'{u}/{i}' for u, i in found[:5])
        logger.warning(f"{len(found)} of {len(set(pairs))} (user, target) pairs have the target among the user's "
                       f"liked items (after profile_exclude_pairs: {exclude or 'none'}), so the profile and p_long "
                       f"hold the target; first: {first}. Leave them out with "
                       f"profile_exclude_pairs.")


def _check_tasks_in_history(strategy, tasks, user_profiles, summary, logger):
    """the E3 check for the tasks a strategy is about to dispatch (item_list draws its users at random, so a
    user may own the item): WARNING with the first 5 and the run summary ('target_in_history' by_strategy). Only
    reported; the tasks are dispatched as they are."""
    if not user_profiles:
        return
    from utils import profiles as _profiles
    pairs = [(str(p['user_id']), str(p['target_item_id'])) for _, p in tasks if p.get('user_id') is not None]
    found = _profiles.targets_in_history(user_profiles, pairs)
    summary.target_history_strategy(strategy, len(set(pairs)), found)
    if found:
        first = ', '.join(f'{u}/{i}' for u, i in found[:5])
        logger.warning(f"{strategy}: {len(found)} of {len(set(pairs))} (user, target) tasks have the target among the "
                       f"user's liked items, so the profile and p_long hold the target; first: "
                       f"{first}.")


def _strategies_to_run(config, strategies_override=None):
    """The generation strategies of this run, from the input keys (and --strategy)."""
    strategies_to_run = []
    if not _is_empty(config.get('input_pairs_file')):
        strategies_to_run.append('user_item_pairs')
    if not _is_empty(config.get('input_items_file')):
        strategies_to_run.append('item_list')
    if not _is_empty(config.get('input_users_file')):
        strategies_to_run.append('user_guest')
    if not _is_empty(config.get('guestuser_randomitem_records')):
        strategies_to_run.append('items')
    if not strategies_to_run:
        strategies_to_run.append('items')
    if strategies_override:
        strategies_to_run = [s for s in strategies_override if s in strategies_to_run or s in ('items', 'item_list', 'user_item_pairs', 'user_guest')]
    return strategies_to_run


def _check_read_only_categories(config, df_items):
    """cache_read_only (11-03 C1): every target of the pairs file that needs a tier-2 category has it in the cache;
    a missing one stops the run at start-up (a config error), before any conversation."""
    from utils import opening
    path = config.get('input_pairs_file')
    if _is_empty(path) or not os.path.exists(path) or df_items is None:
        return
    pairs_df = pd.read_csv(path, dtype=str)
    _, item_col = _pair_columns(pairs_df)
    if item_col is None:
        return
    col = config['col_itemid']
    items = df_items.drop_duplicates(col).set_index(df_items.drop_duplicates(col)[col].astype(str))
    rows = {i: items.loc[i].to_dict() for i in pairs_df[item_col].dropna().astype(str).unique() if i in items.index}
    missing = opening.missing_categories(config, rows)
    if missing:
        raise ConfigError(f"Config error: cache_read_only: {len(missing)} target(s) have no cached opening category "
                          f"(first: {', '.join(missing[:3])}); prepare the cache with scripts/prepare_cache.py")


def _profile_users(config, strategies_override=None):
    """The user ids that need a profile when the run has only user_item_pairs: the users of the pairs
    file, so description calls are made for them only; None (every user) otherwise — item_list and user_guest draw
    their users during the run."""
    if _strategies_to_run(config, strategies_override) != ['user_item_pairs']:
        return None
    path = config.get('input_pairs_file')
    if _is_empty(path) or not os.path.exists(path):
        return None
    pairs_df = pd.read_csv(path, dtype=str)
    user_col, _ = _pair_columns(pairs_df)
    return None if user_col is None else set(pairs_df[user_col].dropna().astype(str))


def _is_empty(val):
    return val is None or str(val).strip().lower() in ('none', '~', 'null', '')


SIMULATION_FUNCS = {
    "free": simulate_free,
    "static": simulate_static,
    "adaptive": simulate_adaptive,
}


# ERROR logged when a quota error (llm_calls.is_quota_exhausted) stops the run, per stop reason
_QUOTA_LOG = {
    llm_calls.THETA_403_STOP:
        "ThetaEdgeCloud returned HTTP 403 (provider {provider}, {task}): treated as the quota being used up. "
        "This may be only the 10-minute window (100 requests per 10 minutes, back after a few minutes) or the daily "
        "quota. No further conversation is started in this run (remaining tasks and later strategies are skipped, see "
        "the run summary). Reduce the request rate or use fewer --num-workers, then "
        "rerun the unfinished tasks. Error: {error}",
    llm_calls.OPENAI_DAILY_STOP:
        "Daily rate limit reached (RateLimitError, provider {provider}, {task}): the per-day limit is used up and resets "
        "the next day. No further conversation is started in this run (remaining tasks and later strategies are "
        "skipped, see the run summary). Rerun the unfinished tasks tomorrow or with another API key. Error: {error}",
    llm_calls.OPENAI_QUOTA_STOP:
        "insufficient_quota (RateLimitError, provider {provider}, {task}): the account's quota is used up and does not "
        "come back by itself. No further conversation is started in this run (remaining tasks and later strategies "
        "are skipped, see the run summary). Check the account's quota / billing, then rerun the unfinished tasks. "
        "Error: {error}",
    llm_calls.COMPAT_401_STOP:
        "HTTP 401 (AuthenticationError, provider {provider}, {task}): the endpoint rejected the key. No further "
        "conversation is started in this run (remaining tasks and later strategies are skipped, see the run summary). "
        "Check chat_api_key_env and the key, then rerun the unfinished tasks. Error: {error}",
    llm_calls.COMPAT_402_STOP:
        "HTTP 402 (payment required, provider {provider}, {task}): the endpoint requires payment for further use. "
        "No further conversation is started in this run (remaining tasks and later strategies are skipped, see the "
        "run summary). Check the account's billing, then rerun the unfinished tasks. Error: {error}",
    llm_calls.COMPAT_403_STOP:
        "HTTP 403 (PermissionDeniedError, provider {provider}, {task}): the key may not use this model or endpoint, "
        "or its quota (e.g. a trial key's) is used up. No further conversation is started in this run (remaining "
        "tasks and later strategies are skipped, see the run summary). Check the key's permissions and quota, then "
        "rerun the unfinished tasks. Error: {error}",
}


def _task_rng(config, strategy, purpose='tasks'):
    """The main thread's draws of a sampling strategy (items / item_list / user_guest): a generator of its own,
    fixed by the run's seed and the strategy, so the task list does not depend on the draws of the conversations
    or of an earlier strategy."""
    return random.Random(f"{config.get('seed')}|{strategy}|{purpose}")


def task_keys(tasks):
    """[(identity key, repeat number)] of the tasks, in order: n counts the earlier tasks of the same user and item
    (the task-list order, which does not depend on threads), the key is llm_calls.identity_key."""
    seen, out = {}, []
    for _, params in tasks:
        user, item = params.get('user_id'), params.get('target_item_id')
        n = seen.get((str(user), str(item)), 0)
        seen[(str(user), str(item))] = n + 1
        mode = str(params['config'].get('mode_refinement') or 'unknown').strip().lower()
        out.append((llm_calls.identity_key(user, item, mode, n), n))
    return out


def _run_parallel(sim_func, tasks, num_workers, chat_folder, logger, total):
    """Run simulation tasks in parallel using a thread pool.
    tasks: list of (identifier, params_dict)
    """
    if tasks:                                  # per-target offline files hold every target (tier 2 batch 3)
        from utils.target_files import check_targets
        check_targets(tasks[0][1]['config'], [params.get('target_item_id') for _, params in tasks])
    counter = [0]
    lock = threading.Lock()
    abort_flag = threading.Event()             # used only without a run summary (_run_parallel called directly)
    stop_reason = [None]
    summary = llm_calls.active_run()           # run summary (None when called outside run_simulation)
    strategy = tasks[0][1]['config'].get('generation_strategy') if tasks else None
    if summary is not None:
        summary.dispatched(strategy, len(tasks))

    def _stop_if_fail(e):
        if summary is not None and summary.on_llm_error == 'fail' and llm_calls.is_llm_error(e):
            if not summary.stop.is_set():
                logger.error(f"on_llm_error: fail — a conversation stopped on an LLM / embedding error; "
                             f"no further conversation is started")
            summary.stop.set()

    def _dropped(identifier, e):
        # conversations stopped inside simulate_* are merged by llm_calls.conversation; count the rest here
        if summary is not None and not getattr(e, 'omnisim_merged', False):
            summary.dropped_outside(strategy, llm_calls.task_id(), e)     # the task key (identity)

    def _dispatch_stopped():
        """Why no new task may start (a quota error, llm_calls.is_quota_exhausted): for the whole run when there is a run summary,
        so later strategies are skipped too (as with on_llm_error: fail); else for this call only."""
        if summary is not None:
            return (summary.dispatch_stop or {}).get('reason')
        return stop_reason[0] if abort_flag.is_set() else None

    def _stop_dispatch(reason, identifier, provider):
        stop_reason[0] = reason
        abort_flag.set()
        if summary is not None:
            summary.stop_dispatch(reason, identifier, provider)

    def _run_one(identifier, params):
        reason = _dispatch_stopped()
        if reason:
            if summary is not None:
                summary.skipped(strategy, reason)
            return
        if summary is not None and summary.stop.is_set():      # on_llm_error: fail
            summary.skipped(strategy, 'on_llm_error=fail')
            return
        try:
            sim_func(**params)
        except BaseException as e:
            if isinstance(e, RateLimitError):
                logger.warning(f"Error processing {identifier}: {llm_calls.sanitize(e)}")
            else:
                msg = llm_calls.mask_secrets(f"Error processing {identifier}: {e}\n{traceback.format_exc()}")
                logger.warning(msg)
                print(msg, flush=True)
            # (the tmp file of a dropped conversation stays where it is, as it always did: the old cleanup glob
            # never matched tmp names; a resume moves it to incomplete/, utils.resume)
            _dropped(identifier, e)
            _stop_if_fail(e)
            # a quota / rate-limit error of the provider that made the call stops the whole run
            provider = llm_calls.provider_of(e, params['config'])
            reason = llm_calls.is_quota_exhausted(e, provider)
            fail_mode_stop = summary is not None and summary.stop.is_set()   # on_llm_error: fail stops on its own
            if reason and not _dispatch_stopped() and not fail_mode_stop:
                logger.error(_QUOTA_LOG[reason].format(provider=provider, task=identifier, error=llm_calls.sanitize(e)))
                _stop_dispatch(reason, identifier, provider)
        with lock:
            counter[0] += 1
            if counter[0] % 10 == 0:
                logger.info(f"{counter[0]} conversations completed out of {total}")

    state = getattr(summary, 'state', None)     # a resumable run (utils.resume)

    def _run_task(identifier, params, task_key, repeat):
        if state is not None and task_key in state.skip:        # complete in an earlier attempt of this run
            summary.resumed(state.restored(task_key))
            return
        llm_calls.set_task(task_key, repeat)    # the conversation's random streams use the repeat number
        try:
            _run_one(identifier, params)
        finally:
            llm_calls.set_task(None)

    keyed = [(ident, params, key, n) for (ident, params), (key, n) in zip(tasks, task_keys(tasks))]
    if state is not None:
        state.begin_strategy(strategy, chat_folder, [key for _, _, key, _ in keyed])
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        futures = {executor.submit(_run_task, ident, params, key, n): ident for ident, params, key, n in keyed}
        for f in as_completed(futures):
            pass  # exceptions are caught inside _run_one

    return counter[0]


def _open_local_backend(config, config_file_list, logger):
    """Load the local index; build it first if it is missing (only precomputed/cached vectors),
    then check that it was built with the config's embedding provider/model."""
    from utils.retrieval.backend import LocalBackend
    from utils.retrieval.local_index import (EmbeddingsNeeded, build_local_index, check_embedding_space,
                                             index_dir_for, load_config)

    index_dir = index_dir_for(config)
    if not os.path.exists(os.path.join(index_dir, 'meta.json')):
        logger.warning(f"Local index '{index_dir}' not found — building it now ...")
        files = ' '.join(config_file_list or [])
        try:
            build_local_index(load_config(config_file_list or []), index_dir, config_files=config_file_list,
                              max_embed_items=0)
        except EmbeddingsNeeded as e:
            execution = ('local embedding model' if e.plan['provider'] == 'sentence-transformers'
                         else 'configured remote embedding interface')
            raise RuntimeError(
                f"Could not build the local index '{index_dir}' for dataset '{config['dataset']}': {e}.\n"
                "The items CSV has no precomputed embedding column (precomputed_embedding_col), so the vectors "
                f"must be computed with the {execution}; automatic building only uses existing vectors. "
                "Build the index explicitly (computed vectors are cached in the index directory; the CSV is "
                "not modified):\n"
                f"  python run.py --config \"{files}\" --build-index\n"
                "To see how many items would be embedded first:\n"
                f"  python scripts/build_local_index.py --config \"{files}\" --dry-run") from e
        except ConfigError:
            raise
        except Exception as e:
            raise RuntimeError(
                f"Could not build the local index '{index_dir}' for dataset '{config['dataset']}': {e}") from e
        logger.info(f"Local index '{index_dir}' built.")
    backend = LocalBackend(index_dir)
    check_embedding_space(backend.meta, config, index_dir, logger)
    logger.info(f"Opened local index '{index_dir}' ({backend.n} items).")
    return backend


def _log_field_schema(config, backend, summary, logger):
    """The fields the constraint parser may constrain (utils.constraints.field_schema): logged and put into the run
    summary at the start of the run; a WARNING when no field can be a hard constraint."""
    from utils.constraints import field_schema, schema_rows
    rows = schema_rows(field_schema(backend, config))
    summary.field_schema = rows
    logger.info("Constraint fields: " + ("; ".join(
        f"{r['field']} ({r['type']}, {'hard' if r['hard'] else 'soft'}"
        + (f", {r['values']} values" if r['values'] is not None else "") + ")" for r in rows) or "none"))
    if not any(r['hard'] for r in rows):
        logger.warning(f"No constraint field can be hard for dataset '{config.get('dataset')}': the index has neither "
                       f"release_year nor the category column '{config.get('col_category')}', so the parser's "
                       f"constraints only add keywords to the query")


# keys removed in a user config that still has one gets a WARNING, not an error
REMOVED_KEYS = {
    'annotation': 'it was never read',
    'show_profile_note': 'the profile note "(Note: ...)" is no longer generated',
    'min_votes': 'v2.1 G8: set min_votes and count_field under the rating field of range_fields in the dataset config',
}


def check_removed_keys(config, logger):
    """A WARNING for each key of REMOVED_KEYS (with a reason) still in the config: it no longer has any effect."""
    for key, why in REMOVED_KEYS.items():
        if key in config:
            logger.warning(f"Config key '{key}' no longer has any effect ({why}); remove it from your config.")


def check_bm25_details_field(config):
    """bm25_details_field cannot be changed: the index builder always names the BM25 field 'bm25_details'
    (utils.retrieval.local_index.BM25_DETAILS_FIELD). Absent or 'bm25_details': fine; any other value is a config
    error (checked before retrieval starts)."""
    value = config.get('bm25_details_field')
    if value is not None and value != 'bm25_details':
        raise ConfigError(f"Config error: 'bm25_details_field' cannot be changed (the index always calls its BM25 "
                          f"field 'bm25_details'), got {value!r}; remove the key from your config.")


def check_retrieval_backend(config, logger):
    """Validate that retrieval uses the local index.

    An absent retrieval_backend key selects local retrieval. The value local is
    accepted with a deprecation warning; any other value raises ConfigError."""
    value = config.get('retrieval_backend')
    if value is None:
        return
    if value == 'local':
        logger.warning("Config key 'retrieval_backend' is deprecated: OmniSim v2 always uses the local index. "
                       "Remove the key from your config.")
        return
    if value == 'elasticsearch':
        raise ConfigError("Config error: retrieval_backend 'elasticsearch' is no longer supported. OmniSim v2 removed "
                          "Elasticsearch and uses the built-in local index; remove the key from your config, "
                          "or check out the v1.x branch (or tag v1.0) for the Elasticsearch version.")
    raise ConfigError(f"Config error: 'retrieval_backend' must be 'local' (deprecated, can be removed), got {value!r}.")


def _sample_guest_items(backend, config, itemid, size):
    """user_guest: up to `size` random items → (item rows, item_pool of id strings), drawn with the run's seed
    ."""
    from utils.retrieval import sampling
    rows = sampling.sample_items(backend, size, seed=_task_rng(config, 'user_guest', 'items').randrange(2 ** 32))
    return rows, [str(r.get(itemid)) for r in rows]


def run_simulation(config_file_list=None, mode_override=None, strategies_override=None,
                   num_workers_override=None, chats_per_entry_override=None, pairs_file_override=None,
                   resume_run=None):
    """ entry of the running.

    Returns the run summary (dict; exit_code is 3 for an aborted run, failed startup
    or aborted/dropped/skipped tasks, 1 for a crash/interruption, otherwise 0), which is also written to {outputs_folder}/{dataset}/{mode}/run_summary_{run_ts}.json.
    A configuration error (ConfigError) found once the run summary exists stops the run with status
    aborted at 'config'; one found before (reading the config files) is raised, and run.py exits with 3.
    """
    llm_calls.deactivate_run()
    try:
        _run_simulation(config_file_list, mode_override, strategies_override,
                        num_workers_override, chats_per_entry_override, pairs_file_override, resume_run)
    except ConfigError as e:
        summary = llm_calls.active_run()
        if summary is None:
            raise
        getLogger().error(f"Run stopped before any conversation was dispatched: {e}")
        summary.aborted('config', e)
    except llm_calls.RunAborted as e:
        getLogger().error(f"Run stopped before any conversation was dispatched: {e}")
        llm_calls.active_run().aborted(e.stage, e.error, file=e.file)
    except BaseException as e:
        summary = llm_calls.active_run()
        if summary is not None:
            summary.crashed(e)
            if summary.state is not None:
                getLogger().error(f"The run stopped; continue it with the same config and --resume "
                                  f"{summary.state.run_ts} (complete conversations are kept)")
            _finish_run(summary)
        raise
    return _finish_run(llm_calls.active_run())


def _finish_run(summary):
    try:
        from utils import llm_replay
        llm_replay.finish()                    # a recording is rewritten in key order
        data = summary.write()
        if summary.state is not None:          # the attempt's end line (utils.resume)
            summary.state.finish(data, sum(summary.outside.calls.values()))
        return data
    finally:
        llm_calls.deactivate_run()


def _run_simulation(config_file_list, mode_override, strategies_override,
                    num_workers_override, chats_per_entry_override, pairs_file_override, resume_run=None):
    # load configurations
    config = Config(config_file_list=config_file_list)

    # CLI --mode overrides yaml value
    if mode_override:
        config['mode_refinement'] = mode_override
    if num_workers_override is not None:
        config['num_workers'] = int(num_workers_override)
    if chats_per_entry_override is not None:
        config['chats_per_entry'] = int(chats_per_entry_override)
    if pairs_file_override is not None:
        config['input_pairs_file'] = pairs_file_override
    if resume_run is not None:
        config['resume_run'] = str(resume_run)
    init_seed(config['seed'])

    # logger initialization
    log_filepath = init_logger(config)
    logger = getLogger()
    filename = os.path.splitext(log_filepath)[0]
    summary = llm_calls.RunSummary(config, config_file_list)
    llm_calls.activate_run(summary)
    llm_calls.check_on_llm_error(config)
    from utils.profiles import check_bot_profile_access
    check_bot_profile_access(config)
    from utils.opening import check_opening_config
    check_opening_config(config)
    from utils.plot import check_plot_config
    check_plot_config(config)                     # plot_mode / free_user_facets: a config error stops here
    from utils.utils import check_askable_attributes, check_attribute_synonyms
    check_attribute_synonyms(config)              # attribute_synonyms must map to item_attributes keys
    check_askable_attributes(config)              # askable_attributes must list item_attributes keys
    from utils.offline_attributes import check_offline_config
    check_offline_config(config)                  # offline_attributes_file, when set, can be read (tier 2 batch 3)
    from utils.local_embeddings import check_local_embeddings_config
    check_local_embeddings_config(config)         # local embedding model settings
    from utils.profiles import check_rating_config
    if not _is_empty(config.get('file_interactions')) and not config.get('users_as_guest'):
        check_rating_config(config)               # like_rule / rating_scale / rating_threshold
    from utils.profiles import short_term_spec
    short_term_spec(config)                       # short_term_mode / short_term_k: a config error stops here

    # Validate hybrid scoring parameters
    for param in ('weight_es_score', 'weight_user_taste_short'):
        val = config[param]
        if val is not None:
            try:
                val = float(val)
            except (TypeError, ValueError):
                raise ConfigError(f"Config error: '{param}' must be a number between 0 and 1, got '{config[param]}'. Please reconfigure.")
            if not (0.0 <= val <= 1.0):
                raise ConfigError(f"Config error: '{param}' must be between 0 and 1, got {val}. Please reconfigure.")
    check_retrieval_backend(config, logger)
    check_removed_keys(config, logger)
    check_bm25_details_field(config)
    from utils.retrieval.local_search import check_pool_size
    check_pool_size(config)                       # candidate_pool_size
    from utils.retrieval.gate import check_gate_config
    check_gate_config(config)                     # gate_mode / gate_quantile / gate_calibration (C3)
    from utils.simulator import max_questions, max_total_rounds
    max_questions(config)                         # an integer of at least 1 (11-01): 0 or no value stops here
    max_total_rounds(config)                      # null: automatic; a set value below it is a config error
    from utils.simulator import max_consecutive_offline_pass
    max_consecutive_offline_pass(config)          # an integer of at least 1 or null (second review B6)
    from utils.simulator import max_rec_after_exhaustion
    max_rec_after_exhaustion(config)              # an integer of at least 1 or null (second review B7)
    from utils.constraints import soft_filter_fields, soft_filter_min_candidates
    soft_filter_min_candidates(config)            # an integer >= 0 (optional generation structure variant GS3, 11-11)
    soft_filter_fields(config)                    # a list of field names or null (GS3)
    from utils.simulator import rec_requirements_rerank
    rec_requirements_rerank(config)               # true / false, constraint_match_code_fields a mapping (requirement reranking)
    from utils.reaction import check_t25
    check_t25(config)                             # T25 (11-14): two switches, rejection_reaction_max_rewrites >= 1
    from utils.question_order import attribute_order
    attribute_order(config)                       # attribute_order (C4): a config error stops here

    logger.info(config)
    logger.info(config['library_name'] + ' version ' + str(config['library_version']))

    # load dataset
    timer_begins = time.time()
    dataset = Dataset(config)
    dataset.load_data()
    from utils.plot import set_genre_words
    set_genre_words(config, dataset.df_items)    # premise_genre_field: the genre words of the plot tags (11-01)
    from utils import text_cleanup               # the catalogue titles whose quotes a dialogue line keeps (11-03 D4)
    if config.get('col_title') in dataset.df_items.columns:
        text_cleanup.set_titles(config, dataset.df_items[config['col_title']].dropna().astype(str))
    from utils.offline_attributes import check_type_column
    check_type_column(config, dataset.df_items)  # item_type_field names a column of the items (tier 2 batch 3)
    interactions = None
    if not _is_empty(config.get('file_interactions')) and not config.get('users_as_guest'):
        from utils.profiles import _read_optional
        try:
            interactions = _read_optional(config, 'file_interactions')
        except Exception:                         # a malformed file stops the run at the profiles, when the option is disabled
            interactions = None
    if interactions is not None:
        check_rating_config(config, interactions)  # every rating within rating_scale

    # create OpenAI instances; replay (llm_replay_file): no client, every response from the recording
    from utils import llm_replay
    llm_replay.start(config)
    if llm_replay.active() == 'replay':
        client_chat, client_embeddings = llm_replay.replay_clients(config)
    else:
        client_chat, client_embeddings = get_openai_clients(config)
    # testing OpenAI clients
    try:
        response = llm_calls.chat(client_chat, 'startup_check',
            model=config["chat_model"],
            messages=[{"role": "user", "content": "Hello!"}],
            max_tokens=50,                    # smoke replies are at most ~9 tokens
        )
        logger.info("Connected to OpenAI.")
    except AuthenticationError as e:
        logger.error("Authentication failed: check your API key or endpoint.")
        llm_calls.startup_failed(e)
    except APIConnectionError as e:
        logger.error("Connection error: unable to reach Azure OpenAI service.")
        llm_calls.startup_failed(e)
    except OpenAIError as e:
        if config.get('chat_send_seed', True) and 'seed' in str(e).lower():
            # every chat request carries a seed (chat_send_seed); an endpoint that rejects it
            err = ValueError(f"Config error: the chat endpoint rejected the 'seed' parameter "
                             f"({llm_calls.sanitize(e)}); set chat_send_seed: false for this provider")
            logger.error(str(err))
            llm_calls.startup_failed(err)
        logger.error(f"OpenAI API error: {llm_calls.sanitize(e)}")
        llm_calls.startup_failed(e)
    except Exception as e:
        logger.error(f"Unexpected error in OpenAI chat mode: {llm_calls.sanitize(e)}")
        llm_calls.startup_failed(e)

    # open the retrieval backend
    backend = _open_local_backend(config, config_file_list, logger)
    _log_field_schema(config, backend, summary, logger)

    # the run timestamp (resume_run, run.py --resume: the interrupted run's, so its folders are continued;
    # item 6); known before the profiles since 11-03 E1 (require_fresh_cache marks the cache directory with it)
    resuming = not _is_empty(config.get('resume_run'))
    run_timestamp = str(config.get('resume_run')) if resuming else datetime.now().strftime("%Y%m%d%H%M%S")

    # User profiles (utils/profiles.py): demographics and history stats from the data files, preference vectors
    # from the index, descriptions from the per-user content-keyed cache (regenerated where the key changed)
    user_profiles = {}
    from utils import profiles as _profiles
    profile_cache = _profiles.cache_file(config)
    if _profiles.read_only(config):
        # 11-03 C1: a prepared cache (scripts/prepare_cache.py), only read; require_fresh_cache is not checked
        _profiles.check_cache_manifest(config, config.get('input_pairs_file'))
        logger.info(f"cache_read_only: the prepared cache in {os.path.dirname(profile_cache) or '.'} matches")
        _check_read_only_categories(config, dataset.df_items)
    else:
        fresh_cache = _profiles.check_fresh_cache(config, run_timestamp, resuming)   # formal runs (#55)
        if fresh_cache:
            logger.info(f"require_fresh_cache: cache directory {os.path.dirname(fresh_cache)} belongs to run "
                        f"{run_timestamp}")
    try:
        user_profiles, profile_info, failures = _profiles.build_profiles(
            config, client_chat, backend, users=_profile_users(config, strategies_override))
        if failures:
            users = sorted({str(u) for u, _, _ in failures})
            logger.warning(f"User profiles: {len(failures)} LLM call(s) failed for users {users}; their descriptions "
                           f"were not updated in the profile cache, this run uses the incomplete profiles in memory")
        summary.profile_result(profile_info, failures)
        if user_profiles:
            logger.info(f"User profiles: {len(user_profiles)} users, {profile_info['regenerated_users']} regenerated, "
                        f"profile_model {profile_info['profile_model']}, reference date "
                        f"{profile_info['reference_date']}, cache {profile_info['file']}")
        else:
            logger.info("No user/interaction files found — proceeding without user profiles")
    except llm_calls.LLMCallFailed as e:
        raise llm_calls.RunAborted('profiles', e, file=profile_cache) from e     # on_llm_error: fail
    except ConfigError:
        raise                                     # a config error (e.g. timestamps): aborted at 'config'
    except Exception as e:
        # any other error (a malformed users / interactions / items file, an unreadable cache) stops the run too:
        # running on without profiles would silently change every dialogue
        logger.error(f"User profiles could not be built ({type(e).__name__}): {llm_calls.sanitize(e)}")
        raise llm_calls.RunAborted('profiles', e, file=profile_cache) from e

    if user_profiles:
        _check_targets_in_history(config, user_profiles, summary, logger)

    # run simulation with different strategies
    # Set a run-level timestamp so all conversations in this run go to the same subfolder (run_timestamp, above)
    from utils import resume as _resume
    try:
        summary.state = _resume.RunState(config, run_timestamp, summary, logger)
    except ConfigError:
        # a refused resume writes its own summary, never over the interrupted run's
        config['run_timestamp'] = f"{datetime.now().strftime('%Y%m%d%H%M%S')}-refused-resume-{run_timestamp}"
        raise
    config['run_timestamp'] = run_timestamp

    strategies_to_run = _strategies_to_run(config, strategies_override)
    logger.info(f'Strategies to run: {strategies_to_run}')
    logger.info('Start producing simulated conversations...')

    mode_refinement = config['mode_refinement'].strip().lower()
    try:
        sim_func = SIMULATION_FUNCS[mode_refinement]
    except KeyError:
        raise ValueError(f"Unknown mode: {mode_refinement}")

    num_workers = int(config.get('num_workers') or 8)
    logger.info(f'Using {num_workers} parallel workers')

    chat_folders = {}   # strategy -> its output folder, for the closing log lines only
    for generation_strategy in strategies_to_run:
        config['generation_strategy'] = generation_strategy
        chat_folder = os.path.join(config['outputs_folder'], config['dataset'], config['mode_refinement'], generation_strategy, run_timestamp) + os.sep
        chat_folders[generation_strategy] = chat_folder
        logger.info(f'--- Running strategy: {generation_strategy} ---')

        if generation_strategy == 'items':
            # Strategy 1: Random items for guest users
            num_chats = config['guestuser_randomitem_records'] or 40
            valid_items = dataset.df_items[
                dataset.df_items[dataset.itemid].notna() &
                (dataset.df_items[dataset.itemid].astype(str).str.strip() != '') &
                (dataset.df_items[dataset.itemid].astype(str).str.lower() != 'nan')
            ]
            tasks = []
            draws = _task_rng(config, 'items')
            for i in range(num_chats):
                sample_row = valid_items.iloc[draws.randrange(len(valid_items))]
                sample_item_id = sample_row[dataset.itemid]
                params = {
                    "config": config, "dataset": dataset, "user_id": None,
                    "target_item_id": sample_item_id, "client_chat": client_chat,
                    "client_embeddings": client_embeddings, "backend": backend, "user_profiles": user_profiles
                }
                tasks.append((f"item {sample_item_id}", params))
            count = _run_parallel(sim_func, tasks, num_workers, chat_folder, logger, num_chats)
            logger.info(f'Done. Generated {count} guest user conversations.')

        elif generation_strategy == 'item_list':
            # Strategy 2: Generate N conversations per item
            input_file = config['input_items_file']
            if not input_file or not os.path.exists(input_file):
                logger.error(f"Input items file not found: {input_file}")
            else:
                items_df = pd.read_csv(input_file)
                col = 'item_id' if 'item_id' in items_df.columns else items_df.columns[0]
                item_ids = items_df[col].dropna().astype(str).tolist()
                n_per_item = int(config.get('chats_per_entry') or 1)
                total = len(item_ids) * n_per_item

                has_users = dataset.df_users is not None and not dataset.df_users.empty
                if has_users:
                    all_user_ids = dataset.df_users[dataset.userid].dropna().astype(str).tolist()
                    logger.info(f'Generating {n_per_item} conversation(s) per item with random users ({total} total)')
                else:
                    logger.info(f'Generating {n_per_item} anonymous conversation(s) per item ({total} total)')

                tasks = []
                draws = _task_rng(config, 'item_list')
                for item_id in item_ids:
                    sampled_users = draws.sample(all_user_ids, min(n_per_item, len(all_user_ids))) if has_users else [None] * n_per_item
                    for user_id in sampled_users:
                        params = {
                            "config": config, "dataset": dataset, "user_id": user_id,
                            "target_item_id": item_id, "client_chat": client_chat,
                            "client_embeddings": client_embeddings, "backend": backend, "user_profiles": user_profiles
                        }
                        tasks.append((f"item {item_id}", params))
                _check_tasks_in_history('item_list', tasks, user_profiles, summary, logger)
                count = _run_parallel(sim_func, tasks, num_workers, chat_folder, logger, total)
                logger.info(f'Done. Generated {count} item-based conversations.')

        elif generation_strategy == 'user_item_pairs':
            # Strategy 3: Generate N conversations per user-item pair
            input_file = config['input_pairs_file']
            if not input_file or not os.path.exists(input_file):
                logger.error(f"Input pairs file not found: {input_file}")
            else:
                pairs_df = pd.read_csv(input_file)
                n_per_pair = int(config.get('chats_per_entry') or 1)
                total = len(pairs_df) * n_per_pair
                logger.info(f'Generating {n_per_pair} conversation(s) per pair for {len(pairs_df)} pairs ({total} total)')
                tasks = []
                for i, row in pairs_df.iterrows():
                    user_id = row.get('user_id') if 'user_id' in row else (row.get('userid') if 'userid' in row else None)
                    item_id = row.get('item_id') if 'item_id' in row else (row.get('product_id') if 'product_id' in row else None)
                    for _ in range(n_per_pair):
                        params = {
                            "config": config, "dataset": dataset, "user_id": user_id,
                            "target_item_id": item_id, "client_chat": client_chat,
                            "client_embeddings": client_embeddings, "backend": backend, "user_profiles": user_profiles
                        }
                        tasks.append((f"user {user_id} item {item_id}", params))
                count = _run_parallel(sim_func, tasks, num_workers, chat_folder, logger, total)
                logger.info(f'Done. Generated {count} user-item pair conversations.')

        elif generation_strategy == 'user_guest':
            # Strategy 4: Users + items sampled from the local index
            if dataset.df_users is None or dataset.df_users.empty:
                logger.error("user_guest strategy requires file_users to be set in config.")
                continue

            input_users_file = config.get('input_users_file')
            if input_users_file and not _is_empty(input_users_file) and os.path.exists(input_users_file):
                users_df = pd.read_csv(input_users_file)
                col = 'user_id' if 'user_id' in users_df.columns else users_df.columns[0]
                user_ids = users_df[col].dropna().astype(str).tolist()
                logger.info(f"Loaded {len(user_ids)} users from {input_users_file}")
            else:
                user_ids = dataset.df_users[dataset.userid].dropna().tolist()
            n_per_user = int(config.get('chats_per_user') or config.get('chats_per_entry') or 5)
            total = len(user_ids) * n_per_user

            from utils.profiles import guest_profiles
            demo_profiles = guest_profiles(config, dataset.df_users, dataset.userid)    # demographics only

            try:
                rows, item_pool = _sample_guest_items(backend, config, dataset.itemid, min(total * 3, 1000))
            except Exception as e:
                logger.error(f"Failed to sample items from the local backend: {e}")
                continue

            if not rows:
                logger.error("No items found in the local index.")
                continue

            dataset.df_items = pd.DataFrame(rows)

            tasks = []
            draws = _task_rng(config, 'user_guest')
            for user_id in user_ids:
                sampled = draws.sample(item_pool, min(n_per_user, len(item_pool)))
                for item_id in sampled:
                    params = {
                        "config": config, "dataset": dataset, "user_id": user_id,
                        "target_item_id": item_id, "client_chat": client_chat,
                        "client_embeddings": client_embeddings, "backend": backend, "user_profiles": demo_profiles,
                    }
                    tasks.append((f"user {user_id} item {item_id}", params))
            count = _run_parallel(sim_func, tasks, num_workers, chat_folder, logger, total)
            logger.info(f'Done. Generated {count} user-guest conversations.')

    logger.info('Simulated conversations were saved to one folder per strategy:')
    for generation_strategy, chat_folder in chat_folders.items():
        logger.info(f'  {generation_strategy}: {chat_folder}')
    logger.info('filename pattern is: {user_id}-{item_id}-{number_turns}-{rec_attempts}-{succeed}-{timestamp}.txt')


