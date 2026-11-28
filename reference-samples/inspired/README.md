# inspired: evaluation sample identifiers

This directory identifies **999** reference dialogues used in the evaluation. It does not redistribute their dialogue text. INSPIRED uses all 999 eligible dialogues in the evaluated files, rather than a 1,500-dialogue sample.

## Obtain the original data

Download the dataset from [its original source](https://github.com/sweetpeach/Inspired), following the source's access instructions and terms. Extract it locally. `source_files.json` lists the exact source filenames and SHA-256 checksums recorded during evaluation; the current upstream version may differ. Keep the directory structure shown in that file. A matching name alone is insufficient.

## Locate the selected conversations

`sample_ids.csv` contains the evaluation ID, original split, sampling stratum, source file and either the native ID or original line number. `source_id` is the original `dialog_id`. Select **all TSV rows** with that ID from the indicated split; keep the original row order. Each output record of the extraction helper groups these rows into one dialogue.

From the root of this branch, use the extraction helper with Python 3.10 or later (standard library only):

```bash
python3 tools/extract_reference.py --sample-dir reference-samples/inspired --source-root /path/to/inspired --output /path/to/inspired-selected.jsonl
```

The helper verifies every source-file checksum and refuses to overwrite its output. It returns one record per selection with `dialogue_id` and `raw_record`; it does not fetch data or call a model. For INSPIRED, `raw_record` is the ordered list of source TSV rows. Put the output outside this checkout.

These are **raw selected records**. The paper's evaluation merges consecutive same-speaker messages, applies its text/title normalization and filters before sampling; those transformed external dialogue texts are not distributed here. Membership is exactly the frozen selection, not a fresh random sample. `stratum` records the original sampling bin, not a train/test assignment. If a checksum differs, obtain the matching source version rather than reusing line numbers or silently bypassing verification.
