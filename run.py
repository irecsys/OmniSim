"""
Command-line entry point: run the dialogue simulation, or build the local index (--build-index).

--config takes one or more YAML files separated by spaces; later files override earlier ones.
Exit codes: 0 completion, including target misses and counted fallbacks; 3 an aborted run, failed startup
check, or aborted/dropped/skipped tasks. Inspect error and fallback counters even when the code is 0. Argument parsing errors exit 2; unexpected uncaught exceptions normally exit 1.
Unknown CLI arguments are ignored by parse_known_args; this is not strict option validation.

Usage:
    python run.py --config configs/imdb/imdb.yaml --build-index
    python run.py --config configs/imdb/imdb.yaml
    python run.py --config configs/imdb/imdb.yaml --mode adaptive --chats-per-entry 1 --num-workers 1
    python run.py --config configs/imdb/imdb.yaml --resume 20261030120000   # continue an interrupted run
"""
import argparse
import logging
import sys

from utils.llm_calls import ConfigError
from utils.quick_start import check_bm25_details_field, check_retrieval_backend, run_simulation


def build_index(config_file_list):
    """--build-index: build the local index (index_dir, else index/{dataset}) from the items CSV."""
    from utils.retrieval.local_index import build_local_index, index_dir_for, load_config
    cfg = load_config(config_file_list)
    check_retrieval_backend(cfg, logging.getLogger())
    check_bm25_details_field(cfg)
    from utils.local_embeddings import check_local_embeddings_config
    check_local_embeddings_config(cfg)
    build_local_index(cfg, index_dir_for(cfg), config_files=config_file_list, show_progress=True)


def exit_code(summary):
    """run.py's exit code from the run summary returned by run_simulation."""
    return int((summary or {}).get('exit_code', 0))


def main(argv=None):
    """Return the summary exit code, or 3 for a caught ConfigError (also for --build-index).

    Completed runs can return 0 with counted fallbacks; inspect the summary. Aborted
    runs/startup failures and aborted, dropped or skipped tasks return 3. Argument
    parser errors raise SystemExit(2); unexpected exceptions are not hidden.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/imdb/imdb.yaml')
    parser.add_argument('--mode', type=str, choices=['free', 'static', 'adaptive'],
                        help='Override mode_refinement in config (free | static | adaptive)')
    parser.add_argument('--strategy', type=str,
                        help='Run only specific strategies, comma-separated (e.g. item_list,user_guest)')
    parser.add_argument('--build-index', action='store_true',
                        help='Build the local retrieval index from the items CSV, then exit')
    parser.add_argument('--num-workers', type=int, default=None,
                        help='Override num_workers in config')
    parser.add_argument('--chats-per-entry', type=int, default=None,
                        help='Override chats_per_entry in config')
    parser.add_argument('--pairs-file', type=str, default=None,
                        help='Override input_pairs_file in config')
    parser.add_argument('--resume', type=str, default=None, metavar='RUN_TIMESTAMP',
                        help='Continue an interrupted run (same config): complete conversations are kept, the '
                             'others run again from their start (utils/resume.py)')

    args, _ = parser.parse_known_args(argv)

    config_file_list = args.config.strip().split(' ') if args.config else None

    try:
        if args.build_index:
            build_index(config_file_list)
            return 0
        strategies = [s.strip() for s in args.strategy.split(',')] if args.strategy else None
        summary = run_simulation(config_file_list=config_file_list, mode_override=args.mode,
                                 strategies_override=strategies,
                                 num_workers_override=args.num_workers,
                                 chats_per_entry_override=args.chats_per_entry,
                                 pairs_file_override=args.pairs_file,
                                 resume_run=args.resume)
    except ConfigError as e:                     # before the run summary exists, or --build-index
        logging.getLogger().error(str(e))
        print(str(e), file=sys.stderr)
        return 3
    return exit_code(summary)


if __name__ == '__main__':
    sys.exit(main())
