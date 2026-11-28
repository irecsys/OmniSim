# Reusable IMDb resources

These files preserve previously generated outputs; this packaging does not call an
LLM to regenerate them. Resources are read-only inputs. Indexes and run outputs go
to writable `index/`, `chats/` and `logs/` directories.

| Resource | Key and coverage | Consumer |
|---|---|---|
| `offline_attributes.csv` | `(type, key)`; movie attribute definitions, six definition rows, three currently enabled attributes | Adaptive attribute selection |
| `offline_attribute_values.csv` | `(item_id, attribute)`; 7,535 values across 1,507 movies, including explicit unavailable values | User-side adaptive answers |
| `premise_tags.csv` | `item_id`; 1,507 movies | User-side premise/theme wording |
| `profiles/user_profiles.csv` | `userid` plus exact history/configuration `cache_key`; 800 user descriptions | Profile text, with statistics/vectors computed locally |
| `profiles/opening_categories.csv` | `item_id` with a generation/content key; three cached fallback categories | Openings whose catalogue category is unavailable |
| `profiles/cache_manifest.json` | The default 300 registered pairs and generation/cache-file identity | Read-only startup and subset verification |
| `*.meta.json` | Generation model, prompt/data identity and resource checksums | Provenance and applicable scope |

The default 300 pairs (288 targets) have matching value/tag rows and profile coverage.
Of 864 enabled-attribute entries, 83 explicitly have no available value; those yield
no particular preference. Target tags include 278 tagged, 9 rejected and one
genre-only record. Row coverage does not mean every attribute or tag is usable.
The 1,507-target coverage is **not** the entire 42,437-movie catalogue. Equal rows
from compatible prior resources were deduplicated; no conflicting values were
silently selected. Non-runtime partition labels were removed.

The text resources were generated with `qwen-3.8-27b`. Profiles retain their original
model/provider/endpoint, prompt, seed and user-history identities. The endpoint in
`profile_endpoint` identifies the cached generation; loading a valid read-only cache
does not contact that endpoint. Your dialogue model/service can differ, but do not
change the profile-generation identity to pretend the cached text came from another
model. Cache misses or mismatches are errors. The 500 additional matching user rows
are retained for reuse; the bundled manifest registers only the default 300 pairs.
A different input/history needs independently verified matching cache metadata.

No preference vectors, full index, model weights, raw call recordings or machine
paths are bundled as profile resources. User statistics and preference vectors are
computed locally from the supplied histories and freshly built index. Held-out
target interactions stay excluded.

Opening and attribute-question YAML pools remain in `configs/imdb_ext/`; their
metadata is here. General prompt/phrase pools remain in `configs/prompts/`.
`gate_calibration` stays in the dataset YAML because it is configuration: its numeric
table, model/revision, candidate pool and opening-pool hash are preserved. It applies
to the full bundled catalogue and fixed model, not an arbitrary model or a reduced
catalogue. For other configurations use an appropriate calibration or explicitly
choose a separately justified absolute gate.

See [dataset sources](../../data/imdb_ext/README.md) and [setup guide](../../SETUP.md).

Source attribution, processing and unresolved data license evidence are documented in [dataset sources](../../data/README.md). The code license does not grant rights to these data-derived resources.
