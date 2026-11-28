# Runtime configuration and Python interfaces

See the [generated module reference](api-docs/index.html) for signatures/docstrings and the [setup guide](../SETUP.md) for complete installation and one-pair commands. All commands run from the repository root.

## Configuration loading

`utils.configurator.Config(config_file_list=[...])` loads `configs/system/system.yaml` first and overlays the supplied YAML files in order. The constructor uses YAML loading without invoking the legacy string-evaluation helper. Later files replace whole top-level values (nested mappings are not deep-merged). Missing and null values use the fallback passed to Config.get. Unknown keys are retained; this is not schema-based rejection. Load trusted configuration.

`python run.py --config "configs/imdb_ext/imdb_ext.yaml examples/local/service.yaml"` uses the same loading order. Use `--mode free|static|adaptive`, `--strategy user_item_pairs|item_list|user_guest|items`, `--num-workers`, `--chats-per-entry` and `--pairs-file` to override supported settings; inspect `run.py --help` for exact choices. A one-conversation example must restrict its input to one entry, not only set chats-per-entry.

## Important settings

| Setting | Meaning / options |
|---|---|
| `data_path`, `dataset`, `file_items` | Dataset directory and catalogue filename; item metadata is required. |
| `file_users`, `file_interactions` | Optional profile inputs, relative to data_path/dataset unless absolute. Use the bundled matching histories. |
| `input_pairs_file`, `input_items_file`, `input_users_file` | Paths from the working directory to strategy inputs in data/. |
| `profile_exclude_pairs` | Held-out user/item pairs removed from profile history; never substitute an unrelated split's exclusion file. |
| `openai_provider`, `chat_endpoint`, `chat_model` | Chat provider/service; see README. `chat_api_key_env` names an environment variable, not a key value. |
| `embeddings_provider` | API embeddings or `sentence-transformers`; the vector space must match the index. |
| `embeddings_local_path`, `embeddings_allow_download` | Local model directory; downloads are disabled unless explicitly enabled. |
| `index_dir` | Local index directory; default index/{dataset}. |
| `retrieval_backend` | The distributed runtime uses the local SQLite/vector backend. |
| `candidate_pool_size`, `max_similar_items` | Candidate pool and returned items; retain calibration consistency when changing pool size. |
| `gate_mode`, `gate_quantile`, `threshold_similarity` | Quantile or absolute gate. A quantile table is tied to the model/pool/opening resources; do not reuse it for another setup. |
| `attribute_order` | `random`, `schema`, `llm`, `discriminative_desc`, `discriminative_asc`. |
| `offline_attributes_file` | Optional type-level attribute CSV. Unset uses schema attributes. |
| `premise_tags_file`, `offline_attribute_values_file` | User-side per-target resources; all selected targets must be covered. See resources/imdb_ext/README.md for coverage. |
| `profile_model`, `profile_provider`, `profile_endpoint` | Optional separate profile-generation service; unset uses the chat service. |
| `profile_cache_file`, `cache_read_only` | Writable profile cache, or a separately prepared read-only cache with a matching manifest. |
| `bot_profile_access` | `full`, `history`, `none`; controls what profile background the recommender prompt receives. |
| `max_rec_attempts`, `max_questions`, `max_total_rounds` | Recommendation/consecutive-question/total-round bounds. A null total bound is derived from the first two. |
| `num_workers`, `chats_per_entry` | Concurrency and repetition per input; neither reduces the input list. |
| `outputs_folder`, `log_path_outputs` | Dialogue/summary and log roots. |
| `on_llm_error` | Error policy; inspect summaries and exit codes, never treat error fallbacks as successful validation. |

The commented [system config](../configs/system/system.yaml) is the full setting reference; [imdb_ext config](../configs/imdb_ext/imdb_ext.yaml) supplies the dataset schema and model identity. Prompts and phrase pools live under configs/prompts and dataset YAML resources. Preserve resource contents when using their calibrated gate tables.

## Dataset presets

- `configs/imdb/imdb.yaml`: existing movie dataset with precomputed catalogue vectors.
- `configs/hm/hm.yaml`: existing H&M dataset; unzip the catalogue first. `hm_local.yaml` selects local model vectors and its matching resources.
- `configs/imdb_ext/imdb_ext.yaml`: the bundled default user/item pairs with matching read-only resources.
- `configs/presets/efficient.yaml` and `quality.yaml`: optional generation behavior overlays; inspect their settings before selecting one. The README example retains the default retrieval, gate and conversation budgets and selects one pair.

## Python entry points

Use `utils.quick_start.run_simulation` for orchestration and `utils.configurator.Config` for config loading. The [generated API](api-docs/index.html) documents their actual signatures and side effects. There is no `omnisim` import namespace or packaged console command in this source distribution.

`utils.plot` supplies target premise/tag helpers used by the simulator; it is retained despite its historical filename. Retrieval, profiles, constraints, prompt helpers, run summaries and optional record/replay support are runtime modules. No recordings are shipped. Judge/evaluation tools are outside this runtime distribution.

## Caches and recovery

`python scripts/prepare_cache.py --help` describes cache preparation; it can call the configured profile service and requires an empty output cache. A read-only cache must match its pairs and configuration. A changed source revision/resource hash can invalidate an old cache or resume state even when text comments alone changed. Keep run artifacts with the exact revision used for that run.

For a failed run, inspect `run_summary_*.json` and logs before using `run.py --resume <timestamp>`. Inputs and configuration must match the original run. The generated reference describes errors and data formats without invoking models when built.

## Recommendation and safety-limit validation


`max_rec_attempts` is the maximum number of recommendation turns that actually
show items (default 6). Each such turn counts once, regardless of `rec_top_n`;
questions, empty retrievals and individual model calls do not increment it.
`max_recommendations` is not a recognized alias. An unused YAML key does not
override `max_rec_attempts`.

`max_questions` is the maximum consecutive question count and must be an integer
of at least 1 (booleans are rejected). The main-loop safety limit defaults to
`max_rec_attempts * (max_questions + 1) + 1`. `max_total_rounds: null` selects
that automatic value. An explicit value is converted with `int()` and rejected
if conversion fails or it is below the automatic value; use a YAML integer or
null. The current implementation does not separately enforce a positive-integer
validator for `max_rec_attempts`, so use a positive YAML integer as documented.

A valid short-run overlay is:

```yaml
max_rec_attempts: 1
max_questions: 1
max_total_rounds: 5  # lower bound is 1 * (1 + 1) + 1 = 3
```

If `max_rec_attempts` stays at 6 and `max_questions` is 1, the lower bound is 13,
so `max_total_rounds: 5` is rejected before dispatch. These limits bound one
dialogue; also restrict the input to one pair and use one worker / one chat per
entry to run a single task. A normal bounded dialogue may end without hitting
the target; this is different from a configuration or model-service error.


## Read-only cache subsets

A prepared cache manifest can explicitly set `allow_pair_subset: true`. Its
`pairs_file` must remain available and match the recorded `pairs_sha256`. A
selected input may then contain a non-empty subset of those exact user/item
pairs. This does not relax the model/service, generation settings, cache-file
hashes or per-user history keys. Other inputs and malformed files are rejected.
Manifests without this flag continue to require the original input-file hash.

The default imdb_ext config uses bundled read-only profile resources. Its manifest explicitly permits verified non-empty subsets of `data/imdb_ext/user_item_pairs.csv`; use `--pairs-file` to select one without changing retrieval or cache settings.

## Index build observation

Explicit CLI builds show dataset/provider/model, item/cache/missing counts, coarse embedding progress and write stages. `utils.retrieval.local_index.build_local_index(..., show_progress=True)` enables the same stderr output for Python callers; the default is quiet. Completed matching embedding-cache batches survive interrupted builds. Reuse requires the same item text and model/space identity; progress does not change batches, keys, vectors or index format. See [SETUP](troubleshooting.md#reuse-a-compatible-index) for complete-index reuse and initial-build cost.

## CLI selection, service fields and numeric ranges

`run.py --strategy` accepts comma-separated `user_item_pairs`, `item_list`,
`user_guest`, and `items`. It filters unsupported strategy names rather than
raising a strict validation error. Unknown CLI arguments are ignored by
`run.py` and `utils/user_profile_builder.py`; the three scripts under `scripts/`
use strict argparse parsing. Check spelling against `--help`.

`chats_per_entry` repeats each pair; item-list sampling is capped by the available
users when user data exists. `user_guest` uses `chats_per_user` first, then
`chats_per_entry`, then 5, capped by its sampled item pool. `items` uses
`guestuser_randomitem_records` (fallback 40). None of these limits the input file
itself. Relative data filenames resolve under `data_path/dataset`; input-list,
resource and output paths resolve from the working directory, not the YAML's folder.

A generic chat overlay should omit `chat_extra_body`. Only add supported fields
for the selected service, for example `chat_template_kwargs: {enable_thinking: false}`
inside `chat_extra_body` for a compatible Qwen server. This mapping is merged
shallowly into requests; call-site extra-body keys take precedence. Startup thinking
checks still apply. See the [setup guide’s Qwen section](../SETUP.md#qwen-and-other-service-specific-settings); arbitrary reasoning
models and service-specific fields are not universally supported.

`range_fields` supplies inclusive numeric intervals, labels, missing-value rules
and relaxation steps to `utils.ranges`. Constraints/filtering and configured
reranking consume these intervals; user answers and candidate-based question
ordering consume labelled values. It does not generate question text: question
wording comes from pools/prompts. `release_year` supports the implemented year
phrases, not arbitrary date parsing. Rating labels follow their configured order;
`hard: false` keeps that field soft and `min_votes` can mark a value unavailable.

### Path and preparation details

Keep the trailing separator in `data_path` (for example `data/`): Dataset currently
constructs its directory by concatenating data_path and dataset. Index construction
uses path joining, so an index build alone does not validate this simulation path.
This is a current implementation constraint, not a promise of path normalization.

`prepare_cache.py` requires a new empty cache directory and a chat service matching
the configured profile model/provider/endpoint; it can make preparation calls.
Do not direct it at bundled read-only resources. `user_profile_builder.py` prepares
profile descriptions only; it does not create the opening-category cache or the
complete read-only manifest. Neither tool is needed to regenerate the bundled
release default profile resources.

### Completion versus error-free validation

`RunSummary.exit_code()` returns 3 for an aborted run, failed startup check, or
aborted/dropped/skipped tasks; 1 for a recorded crash/interruption; otherwise 0.
A completed run can contain counted fallbacks or failed profile descriptions and
still return 0. Check the summary's errors, fallbacks, profile failures and saved
outputs, not just the exit code. Normal target misses are distinct from service
errors; error fallbacks do not pass example acceptance.

### Compatibility checks and their limits

Quantile startup validation checks model/revision, candidate-pool size, query/signal,
monotone quantiles and the configured opening-pool hash; lambda_bm25 is checked for
base_top. It does not compare a catalogue checksum. Keep the calibration's original
catalogue and resources; do not treat passing startup as proof that a new dataset
is calibrated. Index loading checks row counts and embedding-space metadata, not
whether a separately edited source CSV still matches the saved index. Rebuild after
changing the catalogue, or explicitly compare the source SHA recorded in meta.json
before reusing it. No compatibility checks should be disabled to force reuse.
