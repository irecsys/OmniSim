# OmniSim 3 evaluation dialogues

This branch contains **3,000 generated dialogues** used in the OmniSim 3 evaluation and identifiers for **6,999 reference dialogues**. The reference dialogue text is obtained from the original dataset providers; each dataset directory explains how to retrieve the exact selected records.

This data branch is independent of the software's `main` branch and version tags. For the simulator and installation instructions, see [OmniSim v3.0.0](https://github.com/irecsys/OmniSim/tree/v3.0.0). This branch is not an installable software distribution. Future software releases should be made from the software branch, without merging this data branch.

## Contents

| Directory | Model / source | Dialogues | Included |
|---|---|---:|---|
| [qwen-free-500](generated/qwen-free-500/) | Qwen 3.8 27B, free | 500 | Dialogue text |
| [qwen-static-500](generated/qwen-static-500/) | Qwen 3.8 27B, static | 500 | Dialogue text |
| [qwen-adaptive-500](generated/qwen-adaptive-500/) | Qwen 3.8 27B, adaptive | 500 | Dialogue text |
| [gemma4-free-500](generated/gemma4-free-500/) | Gemma 4 31B, free | 500 | Dialogue text |
| [gemma4-static-500](generated/gemma4-static-500/) | Gemma 4 31B, static | 500 | Dialogue text |
| [gemma4-adaptive-500](generated/gemma4-adaptive-500/) | Gemma 4 31B, adaptive | 500 | Dialogue text |
| [ReDial](reference-samples/redial/) | Human dialogues | 1,500 | IDs and extraction instructions |
| [INSPIRED](reference-samples/inspired/) | Human dialogues | 999 | IDs and extraction instructions |
| [PEARL](reference-samples/pearl/) | Synthetic dialogues | 1,500 | IDs and extraction instructions |
| [DistillRecDial](reference-samples/distillrecdial/) | Synthetic dialogues | 1,500 | IDs and extraction instructions |
| [MD-DICER](reference-samples/md_dicer/) | Synthetic dialogues | 1,500 | IDs and extraction instructions |

Each model contributes 1,500 dialogues across the three modes. All six groups use the same 500 user–target pairs. These are the formal evaluation groups, not the 300-pair software example or development runs. Both successful and unsuccessful dialogues are included. Generation used the frozen development snapshot identified in `manifest.json`, before the public software release; the dialogues have not been regenerated with the release tag.

## LLM judge prompts

The original [H and R evaluation prompts](LLM-judge-prompts/) are available verbatim, with a short guide to their scoring dimensions and use.

## Download

```bash
git clone --single-branch --branch eval-dialogue-omnisim3 https://github.com/irecsys/OmniSim.git omnisim3-dialogues
cd omnisim3-dialogues
```

Use a commit-specific URL when citing this collection, because the branch may receive additional materials or corrections. Existing evaluation files should not be silently replaced; additions or corrections should be documented with their own provenance.

## Dialogue format

Each generated directory has `dialogues.jsonl`, `samples.csv` and a README. Each JSON line contains:

- `dialogue_id`: unique public identifier.
- `pair_id`: anonymous alignment key shared across all six groups; not a source user ID.
- `model`, `mode`: recorded generation-service model identifier and interaction mode.
- `target_item_id`, `target_accepted`: evaluation metadata, kept separate from dialogue text. Do not supply target labels as recommender inputs.
- `turns`: ordered objects with `speaker` (`seeker` or `recommender`), `text` and `text_masked`.

`text` and `text_masked` are preserved exactly from the normalized evaluation corpus. Normalization merges adjacent messages by speaker and standardizes text; `text_masked` is the existing title-masked evaluation view. Neither field is a new paraphrase. These dialogue files omit generation prompts, service settings, API recordings, source user identifiers and internal diagnostics. They are dialogue corpora, not raw API traces or a complete experiment replay package.

For example, with Python 3.10 or later:

```python
import json
from pathlib import Path
path = Path('generated/qwen-free-500/dialogues.jsonl')
with path.open(encoding='utf-8') as stream:
    dialogue = json.loads(next(stream))
for turn in dialogue['turns']:
    print(f"{turn['speaker']}: {turn['text']}")
```

`manifest.json` records counts, file hashes and the hashes of the frozen evaluation inputs. `SHA256SUMS` covers the published data, documentation and extraction helper. No model call or new sampling is needed to read this collection.

## Reference samples

Start with the README inside each `reference-samples/` directory. It links the original dataset, lists exact source-file checksums, explains ID semantics and provides a command using [the extraction helper](tools/extract_reference.py). The helper uses only the Python standard library and selects original records after checking hashes. It does not redistribute, download or normalize external dialogue text.

ReDial, PEARL, DistillRecDial and MD-DICER each contribute the frozen 1,500-dialogue sample. INSPIRED contributes all 999 eligible dialogues in the evaluated source files. IDs based on physical line numbers are valid only with the recorded source bytes. The released selection identifies the dialogue-level comparison sample; it is not a set of downstream train/test splits or the OmniSim 2.1.0 baseline corpus.

## Sources and reuse

The OmniSim dialogues were generated by the authors using Qwen and Gemma with the movie catalog and prepared resources described in the [software data documentation](https://github.com/irecsys/OmniSim/blob/v3.0.0/data/README.md). The catalog draws on [The Movies Dataset](https://www.kaggle.com/datasets/rounakbanik/the-movies-dataset) and [IMDb user ratings on IEEE DataPort](https://doi.org/10.21227/br41-bd49). Source-user identifiers and profiles are not included in this dialogue export.

External datasets retain their original attribution and terms; their READMEs link their providers. The software's Apache-2.0 license does not automatically license third-party data or model outputs. This collection does not assert that unresolved upstream redistribution permissions have been obtained; see the linked data documentation. No new blanket data license is assigned here.

For questions about this collection, contact Yong Zheng at yzheng66@illinoistech.edu.
