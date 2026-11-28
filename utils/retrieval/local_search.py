"""Retrieve catalogue candidates using cosine similarity, BM25 and user profiles.

The pipeline blends reference vectors into the query, applies structural filters,
and finds exact nearest neighbors over the remaining items. BM25 scores those
candidates; hybrid scoring combines text relevance with profile similarity. The
configured absolute or quantile gate can suppress a recommendation. Sorting is
stable, with catalogue row order breaking ties.

An absent query embedding returns the first eligible items. The candidate pool
uses candidate_pool_size or three times top_k. return_pool exposes the full ranked
pool for requirement reranking without changing scores. Normal retrieval returns
only top_k items. Injected retrieval functions support offline fixture validation."""
import numpy as np

from utils import llm_calls
from utils.retrieval.bm25 import bm25_raw_scores   # replacement point R3
from utils.retrieval.filters import build_mask
from utils.retrieval.gate import BM25_SIGNALS, gate_mode, signals as gate_signals
from utils.utils import cosine_sim, normalize_bm25, normalize_cosine


def knn_query(embedding_vector):
    """The unit query vector the kNN score is computed with (plain L2 normalisation)."""
    q = np.asarray(embedding_vector, dtype=np.float64)
    return q / np.linalg.norm(q)


def knn_candidates(backend, embedding_vector, mask, fetch_k):
    """Replacement point R1: top fetch_k rows of the masked index by cosine score (1 + v·q̂) / 2.

    Returns (rows, scores as Python floats), ordered by (score desc, row_idx asc).
    """
    rows = np.flatnonzero(mask)
    if rows.size == 0:
        return rows, []
    q = knn_query(embedding_vector)
    s = (1.0 + backend.vectors64[rows] @ q) / 2.0
    order = np.lexsort((rows, -s))[:fetch_k]
    return rows[order], s[order].tolist()


def pool_size(config, top_k):
    """Return candidate_pool_size, or three times top_k when unset.

    Configuration validation requires the selected pool to be at least top_k."""
    size = config.get('candidate_pool_size')
    return int(size) if size not in (None, '', 0) else top_k * 3


def check_pool_size(config):
    """Startup check: candidate_pool_size is unset or an integer >= max_similar_items."""
    size, top_k = config.get('candidate_pool_size'), int(config.get('max_similar_items') or 10)
    if size in (None, ''):
        return
    try:
        ok = int(size) == float(size) and int(size) >= top_k
    except (TypeError, ValueError):
        ok = False
    if not ok:
        raise llm_calls.ConfigError(f"Config error: 'candidate_pool_size' must be an integer >= max_similar_items "
                                    f"({top_k}) or ~, got {size!r}. Please reconfigure.")


def search_items_local(config, backend, embedding_vector, top_k,
                       user_long_embedding=None, user_short_embedding=None,
                       excluded_ids=None, query_text=None,
                       year_range=None, exclude_genres=None,
                       require_any_genre=None, reference_embeddings=None,
                       trace=None, attribute_filters=None, numeric_ranges=None, gate=None,
                       require_genre_groups=None, return_pool=False):
    """Local equivalent of utils.utils.search_items_by_embedding.

    trace: optional dict, filled with the internals (candidates, scores, exit path) for the
    fixture replay. Callers in the dialogue flow do not pass it.
    gate: optional dict. In gate_mode quantile its 'threshold' (None: never held) replaces τ:
    the round is held (returns []) when the gate signal of utils.retrieval.gate is below it; the simulator passes a
    threshold only while it can still ask. Filled with 'signal' (the value, None without candidates) and 'held'
    (in either mode: the gate returned [] although there were candidates). 'off': True skips any gate.
    return_pool (optional generation rec_requirements_rerank, 11-13): True returns every candidate of the pool (fetch_k), in the same
    order, instead of the first top_k; the pool, the scores and the gate are unchanged.
    """
    col_itemid   = config['col_itemid']
    col_category = config['col_category']
    if embedding_vector is not None and len(embedding_vector) != backend.vectors.shape[1]:
        space = backend.meta['spaces']['text']
        raise ValueError(
            f"The query embedding has dimension {len(embedding_vector)}, but the local index "
            f"'{backend.index_dir}' holds {backend.vectors.shape[1]}-dim vectors (built with provider "
            f"'{space.get('provider')}', model '{space.get('model')}'). The config's embeddings_provider / "
            f"embeddings_model must be the ones the index was built with; otherwise delete the index "
            f"directory and rebuild it with `python run.py --config \"<your config files>\" --build-index`.")

    # ── Reference embedding blending  ───────────────────
    if reference_embeddings and embedding_vector is not None:
        ref_avg   = np.mean(reference_embeddings, axis=0).tolist()
        alpha_ref = config.get('reference_blend_weight', 0.3)
        embedding_vector = [
            (1 - alpha_ref) * q + alpha_ref * r
            for q, r in zip(embedding_vector, ref_avg)
        ]
    if trace is not None:
        trace['query_blended'] = embedding_vector if reference_embeddings else None

    # ── Hard filters ──────────────────────────────────────────────────────────
    empty_reasons = []      # filters that leave nothing for a structural reason: logged, no effect
    mask = build_mask(backend, config, excluded_ids=excluded_ids, year_range=year_range,
                      exclude_genres=exclude_genres, require_any_genre=require_any_genre, reasons=empty_reasons,
                      attribute_filters=attribute_filters, numeric_ranges=numeric_ranges,
                      require_genre_groups=require_genre_groups)
    for reason, value, column in empty_reasons:
        llm_calls.note_empty_filter(reason, value, column, config.get('dataset'))

    # ── Fallback when no embedding is available  ─────────────────
    if embedding_vector is None:
        if trace is not None:
            trace['exit_path'] = 'early_return_747'
        attr_keys = list(config.get('item_attributes', {}).keys())
        return [
            {k: src.get(k)
             for k in [col_itemid, config['col_title'], config['col_details'], col_category] + attr_keys
             if k in src}
            for src in (backend.items[r] for r in np.flatnonzero(mask)[:top_k])
        ]

    # ── Step 1: kNN → S̃_cos(q, i) ─────────────────────────────────────────────
    fetch_k = pool_size(config, top_k)
    rows, scores = knn_candidates(backend, embedding_vector, mask, fetch_k)
    knn_scores  = {}   # item_id → S̃_cos(q, i)
    knn_sources = {}   # item_id → stored fields
    knn_rows    = {}   # item_id → row_idx
    for r, s in zip(rows.tolist(), scores):
        iid = backend.item_ids[r]
        if iid is not None:
            knn_scores[iid]  = s
            knn_sources[iid] = backend.items[r]
            knn_rows[iid]    = r

    # ── Step 2: BM25 over the candidates → S̃_BM25 ─────────────────────────────
    bm25_scores_norm = {}
    raw_bm25_scores = {}
    if query_text and knn_scores:
        raw_bm25_scores = bm25_raw_scores(backend, config, query_text, list(knn_rows.values()))
        bm25_scores_norm = normalize_bm25(raw_bm25_scores)

    # ── Step 3 & 4: S̃_base and S̃_hybrid ──
    lam   = config.get('lambda_bm25', 0.3)
    alpha = config.get('weight_es_score', 0.7)
    beta  = config.get('weight_user_taste_short', 0.3) if user_short_embedding is not None else 0.0

    attr_keys = list(config.get('item_attributes', {}).keys())
    candidates = []

    for iid, cos_score in knn_scores.items():
        source = knn_sources[iid]

        # base score: S̃_base = λ · S̃_BM25 + (1 − λ) · S̃_cos
        bm25_score = bm25_scores_norm.get(iid, 0.0)
        base_score = lam * bm25_score + (1 - lam) * cos_score

        # hybrid score: add user preference signal when profile is available
        if user_long_embedding is not None:
            item_embedding = backend.item_embedding(knn_rows[iid])
            if item_embedding:
                long_sim = normalize_cosine(cosine_sim(item_embedding, user_long_embedding))
                if user_short_embedding is not None:
                    short_sim = normalize_cosine(cosine_sim(item_embedding, user_short_embedding))
                    profile_sim = beta * short_sim + (1 - beta) * long_sim
                else:
                    profile_sim = long_sim
                score = alpha * base_score + (1 - alpha) * profile_sim
            else:
                score = base_score  # no stored embedding — fall back to base score
        else:
            score = base_score  # no user profile → pure retrieval score

        entry = {
            config['col_itemid']:   iid,
            config['col_title']:    source.get(config['col_title']),
            config['col_category']: source.get(config['col_category']),
            "score": score,
            "_base_score": base_score,
        }
        for key in attr_keys:
            val = source.get(key)
            if val is not None and str(val).strip() not in ('', 'nan', 'NaN', 'None'):
                entry[key] = val
        candidates.append(entry)

    if trace is not None:
        trace.update({
            'lam': lam, 'alpha': alpha, 'beta': beta, 'fetch_k': fetch_k,
            'n_candidates': len(candidates),
            'max_base_score': max((c['_base_score'] for c in candidates), default=None),
            'candidates': [{'item_id': c[col_itemid], 'cos_norm': knn_scores[c[col_itemid]],
                            'bm25_raw': raw_bm25_scores.get(c[col_itemid]),
                            'bm25_norm': bm25_scores_norm.get(c[col_itemid]),
                            'base_score': c['_base_score'], 'hybrid_score': c['score']}
                           for c in candidates],
        })

    # ── gate ──────────────────────────────────────────────────────────────────────
    if gate is not None or gate_mode(config) == 'quantile':
        signal = None
        if candidates:
            name = (config.get('gate_calibration') or {}).get('signal') or 'base_top'
            # the BM25 signals on the gate text when the caller gives one (the dialogue part of the query, without
            # the parser's keywords: ); the same candidate pool, the scoring above is unchanged
            gate_text = (gate or {}).get('text')
            gate_bm25, words = raw_bm25_scores, len(str(query_text or '').split())
            if gate_text is not None and name in BM25_SIGNALS:
                gate_bm25 = bm25_raw_scores(backend, config, gate_text, list(knn_rows.values())) if gate_text else {}
                words = len(gate_text.split())
            signal = gate_signals([{'cos_norm': knn_scores[c[col_itemid]],
                                    'bm25_raw': gate_bm25.get(c[col_itemid]),
                                    'base_score': c['_base_score']} for c in candidates], words=words)[name]
        if gate is not None:
            gate.update({'signal': signal, 'held': False})
    if gate is not None and gate.get('off'):
        pass
    # gate['can_hold'] False (the recommender cannot ask now, so it must recommend):
    # the gate's decision is only reported (gate['would_hold']) and the candidates are returned
    elif gate_mode(config) == 'quantile':
        limit = (gate or {}).get('threshold')
        would_hold = bool(candidates) and limit is not None and signal < limit
        if gate is not None:
            gate['would_hold'] = would_hold
        if not candidates or (would_hold and (gate or {}).get('can_hold', True)):
            if gate is not None:
                gate['held'] = bool(candidates)
            if trace is not None:
                trace['exit_path'] = 'gate_failed'
            return []
    # ── τ gate on max(S̃_base) over all fetch_k candidates  ────────
    elif not candidates or max(c["_base_score"] for c in candidates) < config['threshold_similarity']:
        if gate is not None:
            gate['would_hold'] = bool(candidates)
        if not (candidates and gate is not None and not gate.get('can_hold', True)):
            if gate is not None:
                gate['held'] = bool(candidates)
            if trace is not None:
                trace['exit_path'] = 'gate_failed'
            return []
    if trace is not None:
        trace['exit_path'] = 'gate_passed'

    # Strip the internal bookkeeping field before returning
    for c in candidates:
        c.pop("_base_score", None)

    # Final ranking by hybrid score (descending)
    candidates.sort(key=lambda x: x['score'], reverse=True)
    return candidates if return_pool else candidates[:top_k]
