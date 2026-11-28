"""
User Profile Builder — command-line entry for the profile cache (utils/profiles.py).

Builds layers 1-2 from users.csv / interactions.csv / items.csv and writes the layer-4 preference descriptions
(written by profile_model, temperature 0, fixed seed) to profile_cache_file (default {index_dir}/user_profiles.csv), under content keys.
Only users whose cache key changed are regenerated. Preference vectors (layer 3) are computed when a run loads
the profiles and are never cached. run.py does the same at the start of every run, so this script is optional.

Usage:
    python utils/user_profile_builder.py --config "configs/system/system.yaml configs/imdb/imdb.yaml"
"""

import argparse
import os
import sys

# allow imports from project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils import profiles
from utils.configurator import Config
from utils.utils import get_openai_clients


def build_user_profiles(config_file_list: list):
    """Build or refresh the profile cache of the dataset in the config. Returns (profiles, info, failures), as
    utils.profiles.build_profiles (without preference vectors: no index is opened here)."""
    config = Config(config_file_list=config_file_list)
    client_chat, _ = get_openai_clients(config)
    return profiles.build_profiles(config, client_chat, backend=None)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Build or refresh the user profile cache')
    parser.add_argument('--config', type=str, required=True,
                        help='Config YAML files, space separated (e.g. "configs/imdb/imdb.yaml")')
    args, _ = parser.parse_known_args()
    _, info, failures = build_user_profiles(args.config.strip().split(' '))
    print(f"{info['users']} users, {info['regenerated_users']} regenerated, profile_model {info['profile_model']}, "
          f"reference date {info['reference_date']}, cache {info['file']} (sha256 {info['sha256']})")
    if failures:
        print(f"{len(failures)} LLM call(s) failed for users {sorted({str(u) for u, _, _ in failures})}: "
              f"their descriptions were not written")
    sys.exit(3 if failures else 0)          # 3: LLM calls failed
