# Processed IMDb movie data

The default input is `user_item_pairs.csv` (300 pairs, 300 users, 288 distinct targets).
Use it with the accompanying `items.csv` (42,437 movies), `users.csv` (800 users),
`interactions.csv` and `profile_exclude_pairs.csv`. The exclusions preserve held-out
interactions; do not substitute unrelated histories or exclusions. These are existing
processed inputs, not newly sampled data or generated conversations.

## Sources, processing and licensing

Movie metadata: Rounak Banik, [The Movies Dataset](https://www.kaggle.com/datasets/rounakbanik/the-movies-dataset), whose source listing labels it CC0: Public Domain. Ratings: Vahid Baghi (2020), [IMDb Users' Ratings Dataset](https://doi.org/10.21227/br41-bd49), IEEE DataPort; no explicit redistribution license was found in the reviewed materials.

We align metadata and ratings by IMDb ID, format the catalogue and histories, select the example pairs and preserve target exclusions. Offline profiles, attributes, tags and utterances are prepared for these inputs. Source user identifiers remain. See [full source citations, processing and license boundaries](../README.md); code Apache-2.0 does not cover third-party data, and inclusion does not claim separate redistribution authorization.

## Running the default input

Load `configs/imdb_ext/imdb_ext.yaml`. Precomputed attributes, tags and profile
descriptions are in [resources/imdb_ext](../../resources/imdb_ext/README.md);
question and opening pools remain YAML under `configs/`. The default 300 pairs
are covered, including their target exclusions. No private files are required.

Build a local index from the complete bundled catalogue with the configured embedding
model, then provide a chat service. Follow the [setup guide](../../SETUP.md) to
select one pair without starting a batch. The read-only profile manifest accepts
verified subsets of the default input; it still checks original input identity,
profile generation settings and individual user/history cache keys.

Custom targets outside the provided resource coverage, changed histories, or changed
profile generation settings require matching resources. Missing or incompatible
read-only profiles fail explicitly rather than silently making preprocessing calls.
Do not disable validation to reuse them. The full-catalogue gate table is not valid
for a different catalogue or embedding setup.
