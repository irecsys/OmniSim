# Documentation

- [Installation and a one-pair example](../SETUP.md)
- [Configuration and usage reference](API.md)
- [H&M data preparation](hm_pipeline.md)
- [Generated Python API reference](api-docs/index.html)

## Rebuild the API reference

Use a documentation-only virtual environment (Python 3.10 or later):

```bash
python3 -m venv .venv-docs
.venv-docs/bin/python -m pip install -r docs/requirements-api-docs.txt
.venv-docs/bin/python docs/build_api_docs.py
```

The executable script `./docs/build_api_docs.py` also works with the environment activated, including when invoked by absolute path. It discovers the shipped run.py, utils and scripts modules automatically and uses MkDocs plus mkdocstrings-python to extract docstrings and signatures statically (`allow_inspection: false`, `force_inspection: false`). It does not import runtime modules, require application dependencies, load models or call services.

A temporary build must succeed before the existing site is replaced. The `.generated-api-docs` marker protects unrelated contents; do not remove it or edit the generated HTML. Edit source docstrings and rebuild. `SOURCE_DATE_EPOCH` defaults to 0 for reproducible timestamps within the same dependency environment.

Open `api-docs/index.html` locally, or serve it for browser search:

```bash
python3 -m http.server 8000 --bind 127.0.0.1 --directory docs/api-docs
```

Then open http://127.0.0.1:8000/. This serves local documentation; it does not publish the library. Comments/docstrings describe current behavior in English. Resource/settings changes require their own runtime verification.
