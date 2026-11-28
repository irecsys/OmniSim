# OmniSim v3.0.0

OmniSim generates personalized conversational recommendation dialogues between an LLM user and an LLM recommender, grounded in a local item catalogue.

## Installation and first run

**[Start here: installation, service setup and your first dialogue](SETUP.md).** The guide follows the **imdb_ext** example input, limits the first run to one pair, and explains which resources are prepared, which model/service you must provide, and how to check the output.

## Capabilities

- Free, static and adaptive dialogue modes, with configurable prompts and utterance pools.
- Local SQLite FTS5/BM25 and vector retrieval, with model/data compatibility requirements.
- User profiles, target exclusions and reusable offline attribute/tag resources.
- Single-task or batch generation, run summaries, recording/replay and resume support.

See [configuration and Python interfaces](docs/API.md), [generated API reference](docs/api-docs/index.html), and [documentation maintenance](docs/README.md).

## Files and resources

- `run.py`, `utils/`, `scripts/`: runtime and supporting entry points.
- `configs/`: configuration and language resources; use the branch-specific default path in SETUP.
- `data/`: movie and H&M inputs. `data/imdb_ext/` contains the default catalogue, pairs, histories and exclusions; `resources/imdb_ext/` contains reusable preprocessing outputs.
- `docs/`: usage, API and H&M preparation documentation. Model weights and locally built indexes are separate inputs/outputs.

Prepared resources cover the registered default input, not every possible target in the catalogue. Custom data needs matching resources. See [dataset sources](data/imdb_ext/README.md) and [resource coverage](resources/imdb_ext/README.md).

## License and citation

Code: [Apache-2.0](LICENSE). Dataset and model conditions are separate; code licensing does not grant upstream redistribution rights. Cite the v3.0.0 software using [CITATION.cff](CITATION.cff). See [CHANGELOG.md](CHANGELOG.md) for current changes and explicitly historical release entries.

## Related publication

Yong Zheng and Jian Zhang.
*OmniSim: A LLM-Powered Open-Source Simulator for Generating Personalized and Adaptive Conversational Recommendation Dialogues.*
UMAP 2026. https://doi.org/10.1145/3774935.3812730

This paper describes the original OmniSim v1.0 demo; it does not
describe the changes introduced in v3.0.0.

Dataset attribution and license boundaries: [data sources and processing](data/README.md).
