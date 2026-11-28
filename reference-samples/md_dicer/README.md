# md_dicer: evaluation sample identifiers

This directory identifies **1500** reference dialogues used in the evaluation. It does not redistribute their dialogue text.

## Obtain the original data

Download the dataset from [its original source](https://www.kaggle.com/datasets/googleai/md-dicer), following the source's access instructions and terms. Extract it locally. `source_files.json` lists the exact source filenames and SHA-256 checksums recorded during evaluation; the current upstream version may differ. Keep the directory structure shown in that file. A matching name alone is insufficient.

## Locate the selected conversations

`sample_ids.csv` contains the evaluation ID, original split, sampling stratum, source file and either the native ID or original line number. The suffix in `md_dicer:<number>` is a **1-based physical line number** in the original `md_dicer.jsonl`, not a user ID and not a row number after filtering. This sample contains at most one dialogue per source user. The exact file SHA-256 is essential.

From the root of this branch, use the extraction helper with Python 3.10 or later (standard library only):

```bash
python3 tools/extract_reference.py --sample-dir reference-samples/md_dicer --source-root /path/to/md_dicer --output /path/to/md_dicer-selected.jsonl
```

The helper verifies every source-file checksum and refuses to overwrite its output. It returns one record per selection with `dialogue_id` and `raw_record`; it does not fetch data or call a model. For INSPIRED, `raw_record` is the ordered list of source TSV rows. Put the output outside this checkout.

These are **raw selected records**. The paper's evaluation merges consecutive same-speaker messages, applies its text/title normalization and filters before sampling; those transformed external dialogue texts are not distributed here. Membership is exactly the frozen selection, not a fresh random sample. `stratum` records the original sampling bin, not a train/test assignment. If a checksum differs, obtain the matching source version rather than reusing line numbers or silently bypassing verification.
