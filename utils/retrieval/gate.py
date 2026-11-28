"""
Gate signals: how sure the retrieval is, from the candidate pool alone (paper Eq. 2: no target).

Each signal is computed from the scored candidates of one retrieval (local_search trace 'candidates': cos_norm,
bm25_raw, base_score); larger means "more sure". the recorded retrieval calibration compares them on the
development users' first turns; the quantile gate (C3) uses one of them.

  base_top    max base score (the absolute gate's signal, compared with τ)
  cos_top     max normalised cosine (1 + cos) / 2, before any BM25 min-max normalisation
  cos_margin  cos_top minus the mean of the next MARGIN_K - 1 cosines
  cos_z       cos_top as a z score within the pool
  bm25_top    max raw BM25 (FTS5, not normalised; 0 when nothing matches)
  bm25_top_sqrtlen  bm25_top / sqrt(number of whitespace-separated words of the scored text) (second
              batch): raw BM25 grows with the query length, so a table made on the opening request alone would hold
              almost no later retrieval; divided by the square root of the length, the held share of retrievals 1-4
              stays near q (offline evaluation)

In a run the BM25 signals are computed on the gate text (the simulator passes the dialogue part of the query,
utils.dialogue.query_text: the user's request and answer turns, without the parser's keywords and soft constraints;
), not on the retrieval query.
"""
import numpy as np

SIGNALS = ('base_top', 'cos_top', 'cos_margin', 'cos_z', 'bm25_top', 'bm25_top_sqrtlen')
BM25_SIGNALS = ('bm25_top', 'bm25_top_sqrtlen')
QUERY = 'opening'                 # the gate table's text: the opening request (the first retrieval of a run)
MARGIN_K = 10


def signals(candidates, words=None):
    """{signal: value} of one retrieval's candidates; {} when there is none. words: the number of words of the text
    the BM25 scores were computed on (bm25_top_sqrtlen; at least 1)."""
    if not candidates:
        return {}
    cos = np.sort(np.asarray([c['cos_norm'] for c in candidates], dtype=float))[::-1]
    rest = cos[1:MARGIN_K]
    std = float(cos.std())
    bm25_top = float(max((c['bm25_raw'] or 0.0) for c in candidates))
    return {
        'base_top': float(max(c['base_score'] for c in candidates)),
        'cos_top': float(cos[0]),
        'cos_margin': float(cos[0] - rest.mean()) if rest.size else 0.0,
        'cos_z': float((cos[0] - cos.mean()) / std) if std > 0 else 0.0,
        'bm25_top': bm25_top,
        'bm25_top_sqrtlen': bm25_top / float(np.sqrt(max(1, int(words or 1)))),
    }


# ── the gate  ─────────────────────────────────────────────────────────────────────────────────────
#
# gate_mode absolute: the absolute gate, max base score < threshold_similarity (τ) -> no recommendation this round
#           (local_search, unchanged; the legacy replays run it).
# gate_mode quantile: the signal of the dataset config's gate_calibration below its gate_quantile-th quantile ->
#           no recommendation this round, and only while the recommender can still ask a question
#           (simulator; so a held round never leaves a dialogue without anything to do). The table is made on the
#           development users' opening requests (gate_calibration.query: opening; of tier 2), so
#           q = gate_quantile is the share of first retrievals that are held; later retrievals have longer texts
#           and are only approximately at q (bm25_top_sqrtlen keeps them close; the runs report the held share
#           per retrieval).

MODES = ('absolute', 'quantile')


def gate_mode(config):
    """Validate and return the configured retrieval gate mode."""
    mode = str(config.get('gate_mode') or 'absolute').strip().lower()
    if mode not in MODES:
        from utils.llm_calls import ConfigError
        raise ConfigError(f"Config error: 'gate_mode' must be one of {', '.join(MODES)}, got "
                          f"{config.get('gate_mode')!r}. Please reconfigure.")
    return mode


def threshold(config):
    """quantile mode: the signal value below which a round is held (None: q = 0, never held)."""
    q = float(config.get('gate_quantile') or 0.0)
    if q <= 0:
        return None
    table = (config.get('gate_calibration') or {})['quantiles']
    return float(np.interp(q, np.linspace(0.0, 1.0, len(table)), table))


def check_gate_config(config, top_k=None):
    """Startup check of gate_mode / gate_quantile / gate_calibration (ConfigError). quantile needs the dataset
    config's gate_calibration for the configured embedding model, candidate pool size and (for base_top) λ."""
    from utils.llm_calls import ConfigError
    from utils.retrieval.local_search import pool_size
    if gate_mode(config) != 'quantile':
        return
    try:
        q = float(config.get('gate_quantile') or 0.0)
    except (TypeError, ValueError):
        q = -1.0
    if not 0.0 <= q < 1.0:
        raise ConfigError(f"Config error: 'gate_quantile' must be a number in [0, 1), got "
                          f"{config.get('gate_quantile')!r}. Please reconfigure.")
    cal = config.get('gate_calibration')
    if not cal or not cal.get('quantiles'):
        raise ConfigError("Config error: gate_mode quantile needs a compatible gate_calibration table; this dataset has none, so only "
                          "gate_mode absolute is available. Please reconfigure.")
    if cal.get('signal') not in SIGNALS:
        raise ConfigError(f"Config error: gate_calibration.signal must be one of {', '.join(SIGNALS)}, got "
                          f"{cal.get('signal')!r}.")
    if cal.get('query') != QUERY:
        raise ConfigError(f"Config error: gate_calibration was made on {cal.get('query') or 'opening + first answer'!r}"
                          f" texts, but the gate is calibrated on the opening request ({QUERY!r}; opening-only calibration); "
                          f"supply a compatible calibration table.")
    table = [float(x) for x in cal['quantiles']]
    if len(table) < 2 or any(b < a for a, b in zip(table, table[1:])):
        raise ConfigError('Config error: gate_calibration.quantiles must be at least two non-decreasing numbers.')
    top_k = int(top_k or config.get('max_similar_items') or 10)
    expected = {'embeddings_model': config.get('embeddings_model'),
                'embeddings_revision': config.get('embeddings_revision'),
                'candidate_pool_size': pool_size(config, top_k)}
    if cal['signal'] in ('base_top',):
        expected['lambda_bm25'] = float(config.get('lambda_bm25', 0.3))
    for key, value in expected.items():
        have = cal.get(key)
        same = (str(have) == str(value)) if key != 'lambda_bm25' else float(have) == float(value)
        if not same:
            raise ConfigError(f"Config error: gate_calibration was made with {key} {have!r}, but this run uses "
                              f"{value!r}; supply a compatible calibration table or "
                              f"use gate_mode absolute.")
    # (opening-pool design): the first turns come from the opening pool, so the table must be made on that pool
    from utils.opening import pool_sha256
    pool = pool_sha256(config)
    if pool is not None and cal.get('opening_pool_sha256') != pool:
        raise ConfigError(f"Config error: the first turns come from opening_request_pool_file "
                          f"'{config.get('opening_request_pool_file')}' (sha256 {pool[:12]}…), but gate_calibration "
                          f"was made on {'another pool' if cal.get('opening_pool_sha256') else 'other first turns'}; "
                          f"supply a calibration table for this pool.")


def describe(config):
    """The run summary's gate block."""
    mode = gate_mode(config)
    if mode == 'absolute':
        return {'mode': mode, 'threshold_similarity': config.get('threshold_similarity')}
    cal = config.get('gate_calibration') or {}
    return {'mode': mode, 'gate_quantile': float(config.get('gate_quantile') or 0.0), 'signal': cal.get('signal'),
            'threshold': threshold(config), 'calibration_query': cal.get('query'), 'calibration_n': cal.get('n'),
            'calibration_utterances_sha256': cal.get('utterances_sha256'),
            'note': 'gate_quantile is the held share of the development first retrievals (opening request); '
                    'later retrievals are approximate (gate.by_retrieval)'}
