# H&M: from the raw data to the local index

The repository ships the H&M items ready to use: `data/hm/hm.zip` contains `hm.csv` (3,246 products)
with a precomputed 1536-dim `embedding_vector` column (`text-embedding-3-small`). That is the normal way
to use the dataset and needs no API key:

```bash
unzip -o data/hm/hm.zip -d data/hm/
python run.py --config configs/hm/hm.yaml --build-index
```

`configs/hm/hm.yaml` sets `precomputed_embedding_col: embedding_vector`, so building the index only reads
the vectors from the CSV. Using the shipped vectors preserves the original item-vector input; reproducing any study also requires its matching code, configuration and services.

The rest of this page describes how `hm.csv` is produced from the raw scrape, for when you need to
regenerate it or adapt the preprocessing.

## 1. Get the raw data

The raw product file is not shipped with this repository. `hm.csv` was built from the H&M product data
used to prepare the shipped catalogue; the raw export is not an installation prerequisite. The steps below record how it was processed, for readers who have
a file with the same columns (`productId`, `productName`, `brandName`, `price`, `colorName`, `mainCatCode`,
`details`, `materials`; the file used for the shipped `hm.csv` had 9,677 rows, one per product colour).
Below it is called `/path/to/work/raw_handm.csv`.

## 2. Preprocess

```bash
python utils/hm/preprocessor.py --input /path/to/work/raw_handm.csv --output /path/to/work/data/hm/hm.csv
```

> **Always pass `--input` and `--output` explicitly, with the output outside `data/hm/`.** The defaults
> of `utils/hm/preprocessor.py` are inconsistent: the `HMPreprocessor` class writes to `data/hm/hm.csv`
> by default and would overwrite the shipped file (and its vectors).

The preprocessor maps `mainCatCode` to `gender` / `item_type` / `gender_type`, merges colour variants of the
same product name into one row, and builds `description`. It selects the catalogue columns used by this pipeline, without `embedding_vector`.
Rebuilding from a different raw export is a new data preparation step, not a guarantee
of equality with the bundled catalogue.

## 3. Build the index (computes the embeddings)

The preprocessed CSV has no vector column, so the index builder computes the vectors from
`embedding_fields` (`gender item_type productName colorName details`) with `embeddings_provider` /
`embeddings_model` from `configs/system/system.yaml`. With the base H&M/system configuration this uses the configured Azure embedding interface;
charges depend on that service. The local-model overlay instead computes vectors locally.
Use --dry-run to inspect the current item/cache counts and estimated computation batches.

Point the dataset at the work directory with a small override config, `/path/to/work/work.yaml`:

```yaml
data_path: /path/to/work/data/
index_dir: /path/to/work/index/hm
```

Then preview and build:

```bash
python scripts/build_local_index.py --config "configs/hm/hm.yaml /path/to/work/work.yaml" --dry-run
python run.py --config "configs/hm/hm.yaml /path/to/work/work.yaml" --build-index
```

- `--dry-run` reports how many items would be embedded (and the number of requests and tokens); it sends
  nothing and writes nothing. `scripts/build_local_index.py --max-embed-items N` refuses to start if
  more than N items need embedding.
- The CSV is never modified. The computed vectors are cached in `embedding_cache.db` in the index
  directory, keyed by item id, embedding text and model; rebuilding the index (for example after changing
  `bm25_tokenizer`) only embeds new or changed items.
- The automatic build in `run.py` (when the index is missing) permits precomputed or cached vectors only;
  missing vectors stop it before local or remote computation and require an explicit build.

Recomputed vectors can differ from the shipped vectors when service/model behavior changes; rankings may then differ. Reusing the shipped vectors preserves the vector input, but does not by itself guarantee a byte-identical index or reproduce a published experiment.
