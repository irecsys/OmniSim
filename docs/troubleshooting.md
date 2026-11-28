# Troubleshooting and optional installation

Run commands from the project root. Return to [SETUP](../SETUP.md).

## Optional installations

In a **new** venv, alternatives to the recommended lock are:

- Default local-model run with core ranges plus pinned optional embeddings: `python -m pip install -r requirements.txt -r requirements-local-embeddings.txt`.
- Core only: `python -m pip install -r requirements.txt`, or `python -m pip install -r requirements_locked.txt` for exact core versions. This is insufficient for default local-model imdb_ext until embedding dependencies are installed.

Do not combine alternative locks in one verification environment. The CPU lock does not install CUDA; other Python/OS combinations are not covered by its validation.

## SQLite and CLI checks

```bash
.venv/bin/python run.py --help
.venv/bin/python -c 'import sqlite3; c=sqlite3.connect(":memory:"); c.execute("create virtual table t using fts5(x)"); print("FTS5 OK")'
```

If SQLite lacks FTS5, use a Python build with that extension enabled.

## Reuse a compatible index

If you already have a complete compatible index, **skip rebuilding**. Set `index_dir` in the local service overlay to its directory if it is not `index/imdb_ext`. Before reuse, check data and model identity with the snippet below; it reads metadata, not vectors, and computes no embeddings:

```bash
.venv/bin/python - <<'PYCODE'
from pathlib import Path
import hashlib, json
from utils.configurator import Config
from utils.retrieval.local_index import check_embedding_space
cfg = Config(['configs/imdb_ext/imdb_ext.yaml', 'examples/local/service.yaml'])
index = Path(cfg.get('index_dir') or 'index/imdb_ext')
meta = json.loads((index / 'meta.json').read_text())
items = Path(cfg.get('data_path', 'data/')) / cfg['dataset'] / cfg.get('file_items_for_index', cfg['file_items'])
assert hashlib.sha256(items.read_bytes()).hexdigest() == meta['source']['sha256'], 'Catalogue changed'
assert meta['n_items'] == 42437, 'Wrong default catalogue size'
check_embedding_space(meta, cfg, str(index))
print('Catalogue and embedding identity match; keep the matching schema/prompt configuration too.')
PYCODE
```

Keep the complete catalogue, schema, model and calibrated opening pool together. Startup does not independently compare the catalogue SHA. A different catalogue requires a matching index and calibration; do not bypass those checks.

## Model, service and cache errors

- Model identity mismatch: check the local path, revision and weights digest. The download tool creates `WEIGHTS_SHA256`; keep it with the matching weights. Do not replace the identity or disable checks.
- Authentication failure: check the endpoint, model and the key environment variable's name and nonempty value. Configuration does not start a service.
- Thinking detected or unsupported field: use only settings supported by your service; see [Qwen settings](../SETUP.md#qwen-and-other-service-specific-settings). A service that rejects seeds may need `chat_send_seed: false`.
- Read-only cache mismatch: check the original pairs, histories, resources and profile-generation identity. `profile_endpoint` and `profile_model` record cached generation, not your dialogue service. A valid read-only cache does not contact that endpoint; do not change its provenance or regenerate by default.
- Configuration surprises: system defaults load first, then later YAML replaces whole top-level values; supported CLI keys override those values. Relative paths start at the working directory. `data_path` needs a trailing separator. See [configuration reference](API.md).

## Inspect a failed run

Read the summary and transcript. For a single pair, check completed status, dispatched/saved=1, aborted/dropped/skipped=0, `llm_errors.total=0` and `fallbacks.total=0`. Prepared profiles should report `regenerated_users=0`, no failed users and `cache_written=false`. Inspect abort/error details before retrying; do not treat an error fallback as a successful service response. Normal target misses do not imply program failure.
