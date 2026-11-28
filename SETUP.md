# Installation and first run

Use **imdb_ext** to generate one free-mode dialogue. Run all subsequent commands from the project root.

## 1. Get the project

```bash
git clone --branch v3.0.0 https://github.com/irecsys/OmniSim.git
cd OmniSim
```

## 2. Create the environment

The recommended CPU environment was validated with Python 3.10.22 on Ubuntu 22.04 x86_64. Install Python 3.10 and Git first; model weights are downloaded separately.

```bash
python3.10 -m venv .venv
.venv/bin/python -m pip install -r requirements-local-embeddings_locked.txt
.venv/bin/python -m pip check
```

Success: `pip check` reports no broken requirements. For ordinary dependencies or core-only installation, see [optional installations](docs/troubleshooting.md#optional-installations).

## 3. Use the prepared imdb_ext dataset

This guide uses **imdb_ext**, which includes 42,437 movies, 800 users and 300 user–item pairs, together with the interaction histories needed to run the example. The first run below selects just one pair.

The dataset comes with prepared user profiles, offline attributes, target tags and utterance resources for the supplied example pairs. **You do not need to regenerate these resources or run LLM preprocessing.**

You still need to download the embedding model and configure a compatible chat service, as described below. Different data or user–item pairs may need additional prepared resources; see [resource coverage](resources/imdb_ext/README.md).

## 4. Prepare the local embedding model

If these exact weights are already available, set the path and skip downloading. Otherwise, obtain any required access at [the model page](https://huggingface.co/google/embeddinggemma-2) and use your Hugging Face login/environment for authentication.

```bash
export OMNISIM_EMBEDDINGS_PATH="$HOME/models/embeddinggemma-2"
.venv/bin/python scripts/fetch_embedding_model.py \
  --model google/embeddinggemma-2 \
  --revision f9972ac22e696a105c482202646979e33e4b5a1e \
  --expect-sha256 197a32965d4b1105faf060417baa899e193fb73cd401f42ec9295234d5553d79 \
  --out "$OMNISIM_EMBEDDINGS_PATH"
```

Success: the download exits with code 0 and the expected weights digest.

## 5. Configure your chat service and select one pair

You need an accessible compatible chat service, its endpoint and model name, and an API key if required. These commands do not start a server. Confirm supported request parameters and service costs with your provider.

```bash
export OMNISIM_CHAT_ENDPOINT='https://YOUR_CHAT_SERVER/v1/'
export OMNISIM_CHAT_MODEL='YOUR_CHAT_MODEL'
```

For an authenticated service, use hidden input to keep the key out of shell history:

```bash
read -r -s -p 'Chat API key: ' YOUR_CHAT_KEY
printf '\n'
export YOUR_CHAT_KEY
export OMNISIM_CHAT_API_KEY_ENV=YOUR_CHAT_KEY
```

`OMNISIM_CHAT_API_KEY_ENV` holds the variable **name**, not the key. For a service without authentication, leave it unset. Generate the one-pair input and service overlay:

```bash
.venv/bin/python - <<'PYCODE'
import csv, os
from pathlib import Path
import yaml
Path('examples/local').mkdir(parents=True, exist_ok=True)
with open('data/imdb_ext/user_item_pairs.csv', newline='') as source:
    rows = csv.DictReader(source)
    first = next(rows)
    with open('examples/local/one_pair.csv', 'w', newline='') as target:
        out = csv.DictWriter(target, fieldnames=rows.fieldnames)
        out.writeheader()
        out.writerow(first)
settings = {
    'openai_provider': 'openai_compatible',
    'chat_endpoint': os.environ['OMNISIM_CHAT_ENDPOINT'],
    'chat_model': os.environ['OMNISIM_CHAT_MODEL'],
    'chat_api_key_env': os.environ.get('OMNISIM_CHAT_API_KEY_ENV'),
    'embeddings_local_path': os.environ['OMNISIM_EMBEDDINGS_PATH'],
}
Path('examples/local/service.yaml').write_text(yaml.safe_dump(settings))
print('One pair selected; service overlay contains no credential value.')
PYCODE
```

Success: `examples/local/one_pair.csv` contains one pair. Rerunning this command replaces the overlay; reapply any optional additions afterwards.

### Qwen and other service-specific settings

The generic snippet sends no `chat_extra_body`. **After generating service.yaml but before any model call**, append this only for a Qwen service that documents support for it:

```bash
cat >> examples/local/service.yaml <<'YAML'
chat_extra_body:
  chat_template_kwargs:
    enable_thinking: false
YAML
```

Do this once, or edit the existing key rather than adding duplicate YAML keys. Startup rejects thinking markers/reasoning fields for `openai_compatible`. A service rejecting request seeds may need `chat_send_seed: false`. Other providers/fields belong in a deliberate service-specific overlay; see [system configuration](configs/system/system.yaml).

## 6. Build the index

```bash
.venv/bin/python scripts/build_local_index.py --config "configs/imdb_ext/imdb_ext.yaml examples/local/service.yaml"
```

The index is saved under `index/imdb_ext/`. First CPU construction can take over an hour; progress is displayed, and time depends on your machine. This configuration computes embeddings locally without embedding API calls. If interrupted, retain the saved cache and rerun the same command; matching cached batches reduce repeat work. Do not run two builders on the same directory.

Already have an index? Follow [compatible-index reuse](docs/troubleshooting.md#reuse-a-compatible-index) before skipping this step.

## 7. Generate the first dialogue

Once the model, service overlay and index are ready:

```bash
.venv/bin/python run.py --config "configs/imdb_ext/imdb_ext.yaml examples/local/service.yaml" --pairs-file examples/local/one_pair.csv --strategy user_item_pairs --mode free --num-workers 1 --chats-per-entry 1
```

This runs one pair, one worker and one dialogue. Change `--mode free` to `static` or `adaptive` to try another mode. Keep `--pairs-file`: `--chats-per-entry 1` alone still processes all 300 pairs.

## 8. Inspect the result

- Dialogue: `chats/imdb_ext/free/user_item_pairs/<timestamp>/`.
- Summary: `chats/imdb_ext/free/run_summary_<timestamp>.json`.
- Logs: `logs/`.

Confirm the run completed, one dialogue was saved, and `llm_errors.total` and `fallbacks.total` are zero. Read the dialogue as well: reaching the normal budget without finding the target can be a normal outcome. Exit code 0 alone does not prove an error-free run. Other modes use their own output directory.

## 9. Troubleshooting and next steps

For missing models, authentication, cache or index errors, see [troubleshooting](docs/troubleshooting.md). The [API guide](docs/API.md) describes parameters and custom data.

Other inputs: [original IMDb](configs/imdb/imdb.yaml) and [H&M preparation](docs/hm_pipeline.md). After inspecting one dialogue, omit `--pairs-file` deliberately to run the full configured pair input.
