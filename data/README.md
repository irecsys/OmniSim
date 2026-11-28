# Dataset sources and processing

The Apache-2.0 license covers OmniSim code, **not third-party datasets or model outputs**. The notes below distinguish recorded sources, our processing and the licensing evidence available for this distribution. Inclusion is not a statement that separate redistribution permission has been obtained. No new license is assigned to upstream data or derived resources.

## imdb_ext

- Movie metadata: Rounak Banik, **The Movies Dataset**, [Kaggle source](https://www.kaggle.com/datasets/rounakbanik/the-movies-dataset). Its source listing labels the dataset **CC0: Public Domain**; it credits TMDB and GroupLens. That listing is not a license for the separately sourced IEEE ratings.
- Ratings: Vahid Baghi (2020), **IMDb Users' Ratings Dataset**, IEEE DataPort, [doi:10.21227/br41-bd49](https://doi.org/10.21227/br41-bd49), [original dataset page](https://ieee-dataport.org/open-access/imdb-users-ratings-dataset). No explicit redistribution license was found in the source materials reviewed. “Open Access” and availability for download are not treated as redistribution authorization.
- OmniSim processing: align movie metadata and ratings by IMDb ID, select and format the catalogue/users/histories and example user–item pairs, retain matching target exclusions, and prepare offline attributes, tags, utterances and cached user descriptions. The prepared profiles derive from the supplied histories; associated source user identifiers remain in the inputs. Generated resources do not resolve missing upstream licensing evidence.

## Original imdb example

- Movie metadata: **IMDb Metadata**, [Kaggle listing by serdarsozturk](https://www.kaggle.com/datasets/serdarsozturk/imdb-metadata).
- Ratings: Vahid Baghi's IEEE DataPort dataset cited above.
- OmniSim processing: the original example retains 200 movies, 20 users and 56 interactions, formatted for the simulator with precomputed item vectors. User demographics are simulated.
- The source URLs and processing description are retained from the preceding public version. An explicit redistribution license for this metadata source was not established in the reviewed materials; the CC0 label for Rounak Banik's different dataset is not applied here.

## H&M example

- Product source: **H&M Product Dataset**, [Kaggle listing by niharpatel03](https://www.kaggle.com/datasets/niharpatel03/h-and-m-product-dataset). This recorded source is a product dataset, not the H&M recommendation competition dataset.
- OmniSim processing: normalize product categories, merge colour variants and compose descriptions from the source fields; retain 3,246 products with precomputed vectors in `hm.zip`. Users and interactions are simulated. The raw product export is not shipped; see [the preparation steps](../docs/hm_pipeline.md).
- The source and simulated-user description are retained from the preceding public version. No explicit redistribution license was established in the reviewed source materials. No competition license or code license is substituted for it.

## Prepared resources and citation

Attribute/tag/utterance resources and cached profiles are processed/generated inputs, not new source datasets. Their preparation and coverage are documented with the resources; a generated-text provenance record does not itself grant rights to the source data. Third-party data, service and model terms remain separate from the code license.

Please cite the applicable source datasets above and [OmniSim software](../CITATION.cff) when using these examples. Missing license evidence is stated as unresolved; this document does not claim a grant from the data owners.
