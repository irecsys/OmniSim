"""
utils.simulator
===============
Conversation simulation engines for OmniSim.

Three modes are provided, each corresponding to a different interaction strategy:

* ``simulate_free``     — open-ended; user describes preferences in natural language.
* ``simulate_static``  — schema-driven; bot asks about predefined metadata attributes.
* ``simulate_adaptive`` — schema plus offline attributes, or configured LLM planning.

All three modes share the same hybrid retrieval and user-profile scoring logic
(see ``utils.utils.search_items_by_embedding``).
"""

import logging
import threading
import datetime
import re
import os
import yaml
import pandas as pd

from utils.configurator import Config
from utils.dialogue_files import TS_FORMAT, tmp_dialogue_name
from utils.dataset import Dataset
from utils import llm_calls, reaction, rec_line, user_variants, offline_attributes, opening, phrase_variants, plot, question_order
from utils import ack_question
from utils.line_checks import KNOWN_ITEM, LISTING
from utils.negation import negated, target_values
from utils.ranges import DIGITS, exact_hits, exact_patterns, mask_exact, user_value
from utils.names import catalogue_text, item_text, unknown_names
from utils.utils import (
    generate_chit_chat, generate_rejection_explanation, generate_recommendation_explanation,
    generate_user_responses_free_mode, generate_user_responses_free_facets, generate_user_acceptance,
    generate_bot_closing_failed,
    extract_attribute_value, extract_attributes_for_asking,
    rephrase_attribute_to_natural_language,
    search_items_by_embedding,
    rephrase_phrase, _truncate_msg,
    generate_bot_closing_success, closing_success_template,
    P, phrase_group, fill_phrase, item_summary,
)
from utils.profiles import titles_allowed
from utils.retrieval.gate import gate_mode, threshold as gate_threshold
from utils.dialogue import turn, to_messages, query_text, user_turns, without_chit_tag
from utils.dialogue import query_text as dialogue_text   # _do_recommendation's argument query_text shadows it
from utils.constraints import (ConstraintSet, field_schema, parse_search_request, relax, relaxed_count,
                               soft_filter_min_candidates, soft_filters)

def _load_phrases(key: str, config=None) -> list:
    """A phrase list of the phrase template file (utils.utils.load_phrases: phrase_templates_file), or []."""
    from utils.utils import load_phrases
    return load_phrases(config, key) or []


# ---------------------------------------------------------------------------
# File I/O
# ---------------------------------------------------------------------------

def write_chat_to_file(file_path, name, message, config=None, role=None):
    """Append one utterance line to the conversation file.

    Creates parent directories on first write.  When *config* and *role* are
    supplied the message is first passed through ``_clean_for_output`` to strip
    the optional chit-chat marker according to the show_chit_chat_tag config flag.

    Args:
        file_path: Absolute or relative path to the ``.txt`` conversation file.
        name: Speaker label written before the colon (e.g. ``"Bot"``, ``"User"``).
        message: Utterance text to append.
        config: OmniSim config object (optional; enables output cleaning).
        role: ``"bot"`` or ``"user"`` (optional; used by ``_clean_for_output``).
    """
    if config is not None and role is not None:
        message = _clean_for_output(config, role, message)
    _check_placeholders(name, message)
    dir_name = os.path.dirname(file_path)
    if dir_name:
        os.makedirs(dir_name, exist_ok=True)
    with open(file_path, "a", encoding="utf-8") as f:
        f.write(f"{name}: {message}\n")


UNFILLED = re.compile(r'\{[A-Za-z_][A-Za-z0-9_]*\}')


def _check_placeholders(name, message):
    """11-02 R1: a turn with a placeholder left in it ({item_noun}, {attribute},...) is a defect of the line's
    path; it is written as it is but logged as an ERROR and counted (run summary placeholder_unfilled)."""
    found = UNFILLED.findall(str(message or ''))
    if found:
        logging.getLogger().error(f"placeholder left unfilled in a {name} turn: {sorted(set(found))}: {message!r}")
        llm_calls.note_flow('placeholder_unfilled')


def _clean_for_output(config, role, message):
    """Strip the optional chit-chat marker from an utterance before writing to disk:
    ``show_chit_chat_tag=False`` removes the ``[chit-chat]`` prefix from bot turns. ( removed
    ``show_profile_note``: the profile note "(Note:...)" is no longer generated.)
    """
    result = message
    if role == "bot" and not config.get('show_chit_chat_tag', False):
        result = re.sub(r'^\[chit-chat\]\s*', '', result)
    if role in ("bot", "user"):
        # 11-03 D4: the LLM-written part of the turn (its fixed text left as it is): quotes, apostrophes, Markdown
        from utils import text_cleanup
        rec = llm_calls.current()
        result, counts = text_cleanup.clean_line(result, text_cleanup.titles(config),
                                                 protected=set(rec.fixed) if rec is not None else ())
        for kind in counts:
            llm_calls.note_cleanup(kind, f'{role}_line')
    return result


# ---------------------------------------------------------------------------
# Constraint & reference movie helpers
# ---------------------------------------------------------------------------

def _lookup_reference_embeddings(backend, config, reference_titles: list) -> list:
    """
    Given a list of movie title strings extracted from user context (e.g. ["Death Wish", "Amélie"]),
    look each up in the local index (utils.retrieval.ref_lookup; `backend` is a LocalBackend) and return
    their embedding vectors.
    """
    from utils.retrieval import ref_lookup
    return ref_lookup.lookup_reference_embeddings(backend, config, reference_titles)


def _build_rec_constraints(cset, backend, config) -> tuple:
    """The hard filters of the active hard constraints (build_mask arguments) and the embeddings of the reference
    titles the user compared to. Returns (constraints_dict, reference_embeddings_list)."""
    constraints = cset.hard_filters(config['col_category'], config.get('hard_genre_semantics', 'union'))
    ref_embeddings = []
    if cset.reference_titles:
        ref_embeddings = _lookup_reference_embeddings(backend, config, cset.reference_titles)
    return constraints, ref_embeddings


def _search_inputs(config, client_chat, client_embeddings, backend, chat_history, cset, schema, excluded=()):
    """One round's retrieval inputs: the parser call (constraints and keywords; the development validation record §5), the relaxation
    of hard constraints that, with `excluded` (rated and rejected items), leave no item — and the notice sentence
    for it (relaxation_notice) — the query text (the user's request and answer turns, plus the parser's positive
    keywords and the soft constraints when expand_query is on), its embedding, the hard filters and the reference
    embeddings."""
    keywords = parse_search_request(config, client_chat, chat_history, cset, schema)
    steps = relax(cset, backend, config, set(excluded))
    notice = None
    if steps and config.get('relaxation_notice', True):
        n = relaxed_count(steps)
        key = 'relaxation_notice_one' if n == 1 else 'relaxation_notice_many'
        notice = (_load_prompt(config, key) or _relaxation_notice(config, n)).format(n=n)
    context = query_text(chat_history)
    extra = (keywords + cset.soft_keywords()) if config.get('expand_query') else []
    search_query = " ".join([context] + extra) if extra else context
    emb = llm_calls.embed(client_embeddings, 'query_embedding', role='query',
        model=config['embeddings_model'], input=search_query
    ).data[0].embedding
    s_constraints, s_ref_embs = _build_rec_constraints(cset, backend, config)
    min_n = soft_filter_min_candidates(config)
    if min_n and backend is not None:          # GS3 (11-11): the user's positive soft constraints filter too
        s_constraints = soft_filters(cset, backend, config, schema, set(excluded), min_n)
    return search_query, emb, s_constraints, s_ref_embs, notice


def _question_pool(config, client_embeddings, backend, chat_history, cset, excluded):
    """attribute_order discriminative (utils.question_order): the catalogue items of the candidate pool for the
    dialogue so far: the query of the user's request and answer turns, the active hard constraints, no gate and no
    parser call. Only the dialogue and the catalogue (paper Eq. 2); one query embedding."""
    from utils.retrieval.backend import lazy
    from utils.retrieval.local_search import search_items_local
    emb = llm_calls.embed(client_embeddings, 'question_pool_embedding', role='query',
                          model=config['embeddings_model'], input=query_text(chat_history)).data[0].embedding
    constraints, _ = _build_rec_constraints(cset, backend, config)
    extra = {k: constraints[k] for k in ('attribute_filters', 'numeric_ranges', 'require_genre_groups')
             if constraints.get(k)}
    trace = {}
    search_items_local(config, backend, emb, config['max_similar_items'], excluded_ids=set(excluded),
                       query_text=query_text(chat_history), year_range=constraints.get('year_range'),
                       exclude_genres=constraints.get('exclude_genres'),
                       require_any_genre=constraints.get('require_any_genre'), trace=trace, gate={'off': True},
                       **extra)
    row_of = lazy(backend, 'row_of_item_id', lambda: {s: k for k, s in enumerate(backend.item_id_str)})
    return [backend.items[row_of[str(c['item_id'])]] for c in trace.get('candidates', [])
            if str(c['item_id']) in row_of]


def _relaxation_notice(config, n):
    """The relaxation notice of the phrase templates (relaxation_notice: one / many)."""
    from utils.utils import load_phrases
    from utils.opening import activity
    groups = load_phrases(config, 'relaxation_notice') or {}
    act = activity(config)
    group = groups.get(act) or groups.get('general') or {}
    return group.get('one' if n == 1 else 'many') or "I loosened {n} of the details to find something."


def _load_prompt(config, key):
    from utils.utils import load_prompts
    value = load_prompts(config).get(key)
    return value.strip() if isinstance(value, str) else None


# ---------------------------------------------------------------------------
# Shared setup helpers
# ---------------------------------------------------------------------------

def _setup_output(config, target_item_id, user_id=None):
    """Create output folder and tmp file for a conversation."""
    run_ts = config.get('run_timestamp', '')
    strategy = config.get('generation_strategy', 'unknown')
    base = os.path.join(config['outputs_folder'], config['dataset'], config['mode_refinement'], strategy)
    chat_folder = (os.path.join(base, run_ts) if run_ts else base) + os.sep
    os.makedirs(chat_folder, exist_ok=True)
    ts = datetime.datetime.now().strftime(TS_FORMAT)
    tmp_file = os.path.join(chat_folder, tmp_dialogue_name(strategy, target_item_id, user_id, ts))
    llm_calls.attach_tmp(tmp_file)
    return chat_folder, tmp_file, ts


def _get_item_info(config, dataset, target_item_id):
    """Extract title, category, and merged attribute details for the target item."""
    item_info = dataset.df_items[dataset.df_items[dataset.itemid] == str(target_item_id)]
    if item_info.empty:
        return item_info, pd.Series(), "", "", ""
    row = item_info.iloc[0]
    title    = row[dataset.title]
    category = str(row[dataset.category]) if pd.notna(row[dataset.category]) else ""
    raw_details = str(row[dataset.details]) if pd.notna(row[dataset.details]) else ""
    raw_details = mask_exact(raw_details, row, config)      # the exact price as its label (tier 2 batch 4, #51)
    # a year or a rating only as its label (utils.ranges.user_value): these details reach the user side
    attr_parts = [
        f"{label}: {user_value(key, row, config)}"
        for key, label in config['item_attributes'].items()
        if pd.notna(row.get(key)) and str(row.get(key)).strip() and user_value(key, row, config) is not None
    ]
    details = (" | ".join(attr_parts) + (" | " + raw_details if raw_details else "")) if attr_parts else raw_details
    return item_info, row, title, category, details


def _note_target_not_found(config, user_id, target_item_id):
    """Visibility of a missing target: the target item is not in dataset.df_items, so the target title and
    details are empty and the dialogue cannot succeed. One WARNING per conversation and a run-summary count;
    the dialogue itself is unchanged (no LLM call, no random draw)."""
    llm_calls.note_target_not_found()
    logging.getLogger().warning(
        f"Target item {target_item_id} not found in the items of dataset {config.get('dataset')} "
        f"(strategy {config.get('generation_strategy', 'unknown')}, user {user_id}): the target title is empty "
        f"and the dialogue cannot succeed.")


def _get_user_embeddings(config, client_embeddings, profile):
    """The user's preference vectors (p_long, p_short) for the hybrid score: layer 3 of the profile, the mean of
    the liked items' index vectors (utils/profiles.py). No API call. p_short is None when the short-term window
    has no liked item, so beta is 0 in the retrieval."""
    return profile.get('p_long'), profile.get('p_short')


_HOLDOUT_LOCK = threading.Lock()
_HOLDOUT = {}                                     # profile_exclude_pairs path -> {user_id: {held-out item ids}}


def _held_out(config, user_id):
    from utils.profiles import load_exclusions
    path = config.get('profile_exclude_pairs')
    key = str(path)
    with _HOLDOUT_LOCK:
        if key not in _HOLDOUT:
            by_user = {}
            for u, i in load_exclusions(config):
                by_user.setdefault(u, set()).add(i)
            _HOLDOUT[key] = by_user
        return _HOLDOUT[key].get(str(user_id), set())


def _get_excluded_ids(config, dataset, user_id, target_item_id):
    """Return previously rated item IDs after removing the user's held-out pairs.

    Using the complete per-user holdout keeps exclusions independent of the target.
    If a rated target was not held out, remove it from exclusions and record
     target_rated_not_held_out so that the exceptional case remains visible."""
    if not user_id or not hasattr(dataset, 'df_interactions') or dataset.df_interactions is None:
        return set()
    rated = dataset.df_interactions[
        dataset.df_interactions[config['col_userid']].astype(str) == str(user_id)
    ][config['col_itemid']].tolist()
    excluded = {str(x) for x in rated} - _held_out(config, user_id)
    if str(target_item_id) in excluded:
        excluded.discard(str(target_item_id))
        llm_calls.note_target_rated_not_held_out()
    return excluded


def _after_rejection(chat_history):
    """True when the user's turn just before the recommender's next line is a rejection."""
    last = chat_history[-1] if chat_history else {}
    return last.get('role') == 'user' and last.get('act') == 'reject'


def _acknowledged(config, chat_history, question, client_chat=None, backend=None, profile=None):
    """static / adaptive: a question right after a rejection gets one phrase template acknowledging it
    (rejection_acknowledgements, by activity; no LLM call) before it, with probability chit_chat_ratio (stream
    'rejection_ack'), so the acknowledgement sits right after the rejection instead of before a later recommendation
    (F2). Free mode uses the same phrases as the chit-chat line of such a question turn.
    generation option 1.1 / M1 (rejection_reaction): a reaction written by the chat model instead (utils.reaction), always at the
    default rejection_reaction_ratio 1.0; the rejection_ack draw is still made (stream alignment)."""
    if config.get('rejection_reaction') and _after_rejection(chat_history) and client_chat is not None:
        llm_calls.rng(config, 'rejection_ack').random()
        if not reaction.ratio_draw(config):
            return question
        line = reaction.before_question(config, client_chat, chat_history, lambda: _ack_phrase(config, draw=True)
                                        if _ack_phrase(config) else '', backend=backend, profile=profile)
        return f"{line} {question}" if line else question
    if not _after_rejection(chat_history) or not _ack_phrase(config):
        return question
    if llm_calls.rng(config, 'rejection_ack').random() >= config.get('chit_chat_ratio', 0.75):
        return question
    return f"{_ack_phrase(config, draw=True)} {question}"


def _ack_phrase(config, draw=False):
    """One rejection_acknowledgements phrase (stream 'rejection_ack', counted), or whether there is any (draw
    False)."""
    phrases = phrase_group(config, 'rejection_acknowledgements')
    if not draw or not phrases:
        return bool(phrases)
    llm_calls.note_flow('rejection_ack')
    from utils import phrase_variants
    drawn = phrase_variants.draw(config, ['rejection_acknowledgements'], 'rejection_ack')   #
    if drawn is not None:
        return fill_phrase(config, drawn[0])
    return fill_phrase(config, _draw(config, 'rejection_acknowledgements', phrases, 'rejection_ack'))


def _rejection_template(config):
    """A rejection without an explanation (phrase templates user_rejections; by activity)."""
    return fill_phrase(config, _draw(config, 'user_rejections', user_variants.pool(   # Option 1.9 (unset: as default generation)
        config, 'user_rejections', phrase_group(config, 'user_rejections') or ["That's not what I want."]),
        'rejection_template'))


def _short_followups(config):
    """Free mode's short follow-ups: the activity's group of bot_short_followups in the phrase templates; a prompts file that still has the key (before B7) is used, with a deprecation notice."""
    from utils.utils import load_prompts
    old = load_prompts(config).get('bot_short_followups')
    if old:
        logging.getLogger(__name__).warning("bot_short_followups in the prompts file is deprecated: it moved to the phrase templates "
                       "(grouped by activity; fifth batch B7). The prompts file's list is used.")
        return list(old)
    return phrase_group(config, 'bot_short_followups')


def _draw(config, group, phrases, purpose):
    """One template of a phrase group, not repeated within the conversation until the group is used up (user
    decision 11-02, J4; llm_calls.draw_template)."""
    return llm_calls.draw_template(config, group, phrases, purpose)[1]


def _template_words(text, title=None):
    """The words of a line (lowercase) without the title and its quotes."""
    text = str(text or '').replace('{title}', ' ').replace('{id_suffix}', ' ')
    if title:
        text = text.replace(str(title), ' ')
    return re.findall(r"[a-z0-9']+", text.lower().replace('’', "'"))


def _repeats_sentence(chit, template):
    """The template's words (without the title) are one of the chit-chat's sentences, or, three words or more, are
    said in it word for word ("This one jumped out at me." / 'This one jumped out at me: "{title}".')."""
    mine = _template_words(template)
    if not mine:
        return False
    said = ' ' + ' '.join(_template_words(chit)) + ' '
    sentences = [_template_words(x) for x in re.split(r'(?<=[.!?])\s+', str(chit or ''))]
    return mine in sentences or (len(mine) >= 3 and f" {' '.join(mine)} " in said)


def _rc1_intro_not_repeated(config, chit, rec_msg, rc1_used, title, id_suffix):
    """After the third pilot (round2_pilot3, with a round-2 switch on): the template-based fallback line used after a failed
    recommendation line does not say a sentence of the chit-chat in front of it; its template is drawn again from the
    rec_single_templates that do not (same stream; counted: rc2_checks.generate_recommendation_line.fallback_redrawn)."""
    if not _repeats_sentence(chit, rc1_used['template']) or rc1_used['intro'] not in rec_msg:
        return rec_msg
    phrases = phrase_group(config, 'rec_single_templates') or ['How about "{title}"{id_suffix}?']
    allowed = [i for i, t in enumerate(phrases) if not _repeats_sentence(chit, t)]
    if not allowed:
        return rec_msg
    template = llm_calls.draw_template(config, 'rec_single_templates', phrases, 'rec_intro', allowed=allowed)[1]
    llm_calls.note_rc2('generate_recommendation_line', 'fallback_redrawn')
    intro = fill_phrase(config, template, title=title, id_suffix=id_suffix)
    return rec_msg.replace(rc1_used['intro'], intro, 1)


def _requirements_checked(config, make, item, backend, reqs):
    """generation option 1.3, template mode: an explanation that claims a requirement the item does not meet, gives it a period /
    kind / language it has not, or promises a fit, is made once more, then left out (no reason is better than a wrong
    one). Counted: rc2_checks.rec_reason_requirements."""
    import re as _re
    from utils.utils import load_prompts

    def bad(text):
        if not text:
            return None
        for p in load_prompts(config).get('rec_line_overclaim_patterns') or []:
            if _re.search(p, text, _re.I):
                return 'overclaim', p
        return rec_line.claim_problem(text, reqs[3]) or rec_line.fact_problem(config, text, item, backend, reqs[2])
    site = 'rec_reason_requirements'
    text = make()
    found = bad(text)
    if not found:
        return text
    llm_calls.note_rc2(site, 'rewritten', [found[0]])
    text = make()
    found = bad(text)
    if not found:
        llm_calls.note_rc2(site, 'kept')
        return text
    llm_calls.note_rc2(site, 'fallback_no_reason', [found[0]])
    return ''


def _history_title(config, profile, item, backend):
    """generation option 1.4: the similar liked title the reason may mention (as the template explanation: utils.profiles.
    similar_liked_item, bot_profile_access not none), or None; the use is counted as in the template explanation."""
    from utils.profiles import check_bot_profile_access, note_use, similar_liked_item
    similar = None
    if profile and check_bot_profile_access(config) != 'none':
        similar = similar_liked_item(profile, item.get(config['col_itemid']), backend, config)
    from utils.utils import history_note_allowed
    if similar and not history_note_allowed(config):     # Option 1.5
        similar = None
    note_use(profile, 'bot_rec_explanation', 'bot', ['similar_liked_title'] if similar else [])
    return similar[0] if similar else None


def rec_requirements_rerank(config):
    """rec_requirements_rerank (requirement reranking): true or
    false (default); anything else is a config error at start-up."""
    value = config.get('rec_requirements_rerank', False)
    if not isinstance(value, bool):
        raise ValueError(f'rec_requirements_rerank must be true or false, got {value!r}')
    codes = config.get('constraint_match_code_fields') or {}
    if not isinstance(codes, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in codes.items()):
        raise ValueError(f'constraint_match_code_fields must be a mapping of field names, got {codes!r}')
    return value


def requirements_order(config, backend, cset, items):
    """rec_requirements_rerank: (items, counts): the retrieved items ordered by the number of the user's stated
    requirements each does not meet (the active constraints of cset, hard and soft, against the item's catalogue row:
    utils.constraint_match.violations), then in their order (the hybrid score). Only the
    dialogue's constraints and the catalogue, never the target (paper Eq. 2). counts are in the items' given order
    (counts[0]: the first by the hybrid score; min(counts): the chosen one)."""
    from utils.constraint_match import violations
    from utils.retrieval.backend import lazy
    active = cset.active() if cset is not None else []
    row_of = lazy(backend, 'row_of_item_id', lambda: {s: k for k, s in enumerate(backend.item_id_str)})
    col = config['col_itemid']
    counts = []
    for it in items:
        k = row_of.get(str(it[col]))
        counts.append(violations(active, backend.items[k] if k is not None else it, config))
    order = sorted(range(len(items)), key=lambda i: counts[i])          # stable: the hybrid order among equals
    return [items[i] for i in order], counts


def _do_recommendation(
    config, client_chat, backend, embedding_vector,
    target_title, target_item_id, item_row, profile,
    chat_history, rejected_item_ids, previous_rejections, disliked_context,
    rec_attempts, user_long_emb, user_short_emb, excluded_ids,
    tmp_file, name_bot, name_user, used_chit_chat: set,
    query_text=None, search_constraints=None, reference_embeddings=None, relaxation_notice=None,
    negation_values=None, exact_values=(), can_ask_next=False, forced_reason=None, cset=None,
):
    """
    One recommendation round: search -> present -> user reacts.
    Mutates chat_history, rejected_item_ids, previous_rejections in place.
    Returns: (conversation_ended, succeed, updated_disliked_context, had_results, items_shown)
    items_shown=True only when actual item titles were presented to the user (gate-fired rounds = False).
    query_text: plain-text user context used for BM25 genre boost in hybrid search.
    search_constraints: build_mask arguments of the active hard constraints (_build_rec_constraints).
    can_ask_next: the recommender can ask a question now: only then does the gate hold
    the retrieval (no recommendation; the caller asks); otherwise the items are recommended even when the gate would
    have held, counted as forced with forced_reason ('max_questions' / 'no_attributes').
    reference_embeddings: list of reference movie embeddings to blend into query.
    """
    constraints = search_constraints or {}
    extra = {k: constraints[k] for k in ('attribute_filters', 'numeric_ranges', 'require_genre_groups')
             if constraints.get(k)}
    # the gate's BM25 signals use the dialogue part of the query only: the user's request and
    # answer turns, without the parser's keywords and soft constraints, without pass replies and rejections
    gate_info = {'threshold': gate_threshold(config) if gate_mode(config) == 'quantile' else None,
                 'can_hold': bool(can_ask_next), 'text': dialogue_text(chat_history)}
    # requirement reranking (rec_requirements_rerank): the whole candidate pool comes back (the same fetch_k, scores and gate),
    # in the hybrid order; the choice below takes the user's stated requirements first
    rerank = rec_requirements_rerank(config) and cset is not None
    if rerank:
        extra['return_pool'] = True
    # the items already shown and rejected are left out of the retrieval itself ( (b)): they no longer
    # take places in the candidate pool or set the gate's score; the filter below only removes duplicates
    es_results = search_items_by_embedding(
        config, backend, embedding_vector,
        top_k=config['max_similar_items'],
        user_long_embedding=user_long_emb,
        user_short_embedding=user_short_emb,
        excluded_ids=set(excluded_ids or ()) | set(rejected_item_ids),
        query_text=query_text,
        year_range=constraints.get('year_range'),
        exclude_genres=constraints.get('exclude_genres'),
        require_any_genre=constraints.get('require_any_genre'),
        reference_embeddings=reference_embeddings,
        gate=gate_info,
        **extra,
    )
    es_results = [r for r in es_results if str(r[config['col_itemid']]) not in rejected_item_ids]
    # Deduplicate by item ID within this round .
    seen_ids, deduped = set(), []
    for r in es_results:
        iid = str(r[config['col_itemid']])
        if iid not in seen_ids:
            seen_ids.add(iid)
            deduped.append(r)
    if rerank and deduped:
        hybrid_first = str(deduped[0][config['col_itemid']])
        deduped, counts = requirements_order(config, backend, cset, deduped)
        llm_calls.note_rc2('rec_requirements_rerank', 'recommendations')
        llm_calls.note_rc2('rec_requirements_rerank', 'violations_hybrid_first', n=counts[0])
        llm_calls.note_rc2('rec_requirements_rerank', 'violations_chosen', n=min(counts))
        if counts[0]:
            llm_calls.note_rc2('rec_requirements_rerank', 'unmet_hybrid_first')
        if min(counts):
            llm_calls.note_rc2('rec_requirements_rerank', 'unmet_chosen')
        if str(deduped[0][config['col_itemid']]) != hybrid_first:
            llm_calls.note_rc2('rec_requirements_rerank', 'changed')
            llm_calls.note_rc2('rec_requirements_rerank', 'changed_violations_before', n=counts[0])
            llm_calls.note_rc2('rec_requirements_rerank', 'changed_violations_after', n=min(counts))
    topN = deduped[:min(config['rec_top_n'], len(deduped))]
    llm_calls.note_retrieval('held' if gate_info.get('held') else 'shown' if topN else 'empty')
    if topN and gate_info.get('would_hold') and forced_reason:
        llm_calls.note_flow(('forced', forced_reason))

    if not topN:
        return False, 0, disliked_context, False, False

    # No further score check here: the τ gate (threshold_similarity) is applied inside the retrieval
    # (search_items_by_embedding returns [] when the best base score is below τ) and does not filter
    # individual items. An empty topN (nothing returned, or all rejected / duplicates) returned above.

    # Optional explanation: why we're recommending these items
    explanation = ""
    want_reason = llm_calls.rng(config, 'rec_explanation').random() < config.get('rec_explanation_ratio', 0.5)
    llm_line = rec_line.enabled(config)          # Option 1.4: the line and its reason in one call (below)
    react_in_line = bool(llm_line and config.get('rejection_reaction') and _after_rejection(chat_history))
    if config.get('rec_reason_after_rejection'):    # Option 1.2: after a rejection the recommendation has a reason
        llm_calls.note_rc2('rec_reason', 'recommendations')
        if not want_reason and _after_rejection(chat_history):
            want_reason = True
            llm_calls.note_rc2('rec_reason', 'forced_after_rejection')
        if want_reason:
            llm_calls.note_rc2('rec_reason', 'with_reason')

    # Option 1.3: the reason names the user's stated requirements the item meets (and may admit one it does not)
    reqs = None
    if config.get('rec_reason_requirements') and cset is not None and config['rec_top_n'] == 1 and topN:
        reqs = rec_line.requirements(config, cset, topN[0])
        llm_calls.note_rc2('rec_reason_requirements', 'items')
        llm_calls.note_rc2('rec_reason_requirements', 'met', n=len(reqs[4]['met']))
        llm_calls.note_rc2('rec_reason_requirements', 'unmet', n=len(reqs[4]['unmet']))

    def rc1_explanation():
        note = P(config, 'rec_explanation_requirements_note', met=reqs[0], unmet=reqs[1]) if reqs else None
        make = lambda: _name_checked(
            lambda: generate_recommendation_explanation(config, client_chat, topN, chat_history,
                                                        user_profile=profile, backend=backend, note=note),
            item_text(*topN) + ' | ' + catalogue_text(backend, config), lambda: '', 'rec_explanation')
        if not reqs:
            return make()
        return _requirements_checked(config, make, topN[0], backend, reqs)
    if want_reason and not llm_line:
        explanation = rc1_explanation()
        if not explanation and config.get('rec_reason_after_rejection'):
            llm_calls.note_rc2('rec_reason', 'fallback_no_reason')

    # Build recommendation message
    # When rec_top_n == 1: conversational single-item format (like ReDial)
    # When rec_top_n > 1: bulleted list format
    show_id = config.get('show_item_id', False)
    if config['rec_top_n'] == 1:
        item = topN[0]
        title = item[config['col_title']]
        item_id = item[config['col_itemid']]
        id_suffix = f" ({item_id})" if show_id else ""

        rc1_used = {}

        def rc1_line():
            template = _draw(config, 'rec_single_templates', phrase_group(config, 'rec_single_templates')
                             or ['How about "{title}"{id_suffix}?'], 'rec_intro')
            intro = fill_phrase(config, template, title=title, id_suffix=id_suffix)
            rc1_used.update(template=template, intro=intro)
            reason = explanation if not llm_line else (rc1_explanation() if want_reason else '')
            combined = f"{intro} {reason}".strip() if reason else intro
            return _truncate_msg(combined)
        if llm_line:
            rec_msg = rec_line.line(config, client_chat, item, chat_history, rc1_line, backend=backend,
                                    profile=profile, reason=want_reason, history_title=_history_title(
                                        config, profile, item, backend) if want_reason else None,
                                    reason_text=P(config, rec_line.reason_block_key(config), met=reqs[0],
                                                  unmet=reqs[1])
                                    if reqs else None, conceded=reqs[2] if reqs else (),
                                    unmet=reqs[3] if reqs else (),
                                    reaction=chat_history[-1]['content'] if react_in_line else None,
                                    **_round2_line_inputs(config, cset, item))
            if id_suffix:
                rec_msg = re.sub(re.escape(str(title)), lambda m: m.group(0) + id_suffix, rec_msg, count=1)
        else:
            rec_msg = rc1_line()
    else:
        if show_id:
            rec_items = [f"{r[config['col_title']]} ({r[config['col_itemid']]})" for r in topN]
        else:
            rec_items = [r[config['col_title']] for r in topN]
        items_block = "\n".join(f"- {item}" for item in rec_items)
        intro = fill_phrase(config, _draw(config, 'rec_list_intros', phrase_group(config, 'rec_list_intros')
                                          or ['How about these?'], 'rec_intro'))
        rec_msg = f"{intro}\n{items_block}"
        if explanation:
            combined = f"{explanation}\n{rec_msg}"
            rec_msg = _truncate_msg(combined)

    if relaxation_notice:                              # one template sentence, no extra call (design §5)
        rec_msg = f"{relaxation_notice}\n{rec_msg}"
    llm_calls.note_chit('recommendation', 'turns')
    chit_drawn = llm_calls.rng(config, 'chit_chat').random() < config.get('chit_chat_ratio', 0.75)
    if chit_drawn and react_in_line:              # Option 1.1: the line itself begins with the reaction
        llm_calls.note_rc2('rejection_reaction', 'follow_up_in_line')
        chit_drawn = False
    if chit_drawn:
        # the line about a rejection only right after one (the user's turn just before this
        # recommendation is a rejection); after an answer or a pass it is a plain pre-recommendation line
        ctx = "follow_up" if _after_rejection(chat_history) else "pre_recommendation"
        chit = _unique_chit_chat(config, client_chat, "bot", profile, ctx, {}, chat_history, used_chit_chat,
                                 backend=backend, turn_kind='recommendation')
        if chit and llm_line and config['rec_top_n'] == 1 and rc1_used and rec_line.pilot3(config) and \
                rec_line.round2_on(config):
            rec_msg = _rc1_intro_not_repeated(config, chit, rec_msg, rc1_used, title, id_suffix)
        bot_msg = f"[chit-chat] {chit}\n{rec_msg}" if chit else rec_msg
    else:
        bot_msg = rec_msg
    entry = turn("assistant", without_chit_tag(bot_msg), "recommend")
    if config.get('rejection_reaction'):          # Option 1.1: what was shown, for the reaction to its rejection
        entry['shown'] = '; '.join(item_summary(config, r) for r in topN)
    chat_history.append(entry)
    write_chat_to_file(tmp_file, name_bot, bot_msg, config, "bot")

    # success is the target's item id among the shown items, not its title: a catalogue can hold several items of
    # one title (imdb_ext: 51 of the 300 development targets share theirs with another film)
    rec_ids = [str(r[config['col_itemid']]) for r in topN]

    if str(target_item_id) in rec_ids:
        user_msg = generate_user_acceptance(config, client_chat, target_title, chat_history)
        chat_history.append(turn("user", user_msg, "accept"))
        write_chat_to_file(tmp_file, name_user, user_msg, config, "user")
        # the send-off must name the accepted item (#30) and no other title outside the user's history
        bot_closing = _name_checked(
            lambda: generate_bot_closing_success(config, client_chat, target_title, profile, chat_history),
            item_text(item_row) + ' | ' + catalogue_text(backend, config),
            lambda: closing_success_template(target_title), 'closing_success')
        if config.get('acceptance_reaction'):     # Option 1.1: plain, tied to what the user asked for (utils.reaction)
            used = rec_line.used_lines(chat_history)
            found = reaction.closing_problem(config, bot_closing, target_title, used)
            llm_calls.note_rc2('closing_success', 'checked')
            if found:
                llm_calls.note_rc2('closing_success', 'rewritten', [found[0]])
                bot_closing = _name_checked(
                    lambda: generate_bot_closing_success(config, client_chat, target_title, profile, chat_history),
                    item_text(item_row) + ' | ' + catalogue_text(backend, config),
                    lambda: closing_success_template(target_title), 'closing_success')
                found = reaction.closing_problem(config, bot_closing, target_title, used)
                llm_calls.note_rc2('closing_success', 'fallback' if found else 'kept', [found[0]] if found else ())
                if found:
                    bot_closing = closing_success_template(target_title)
        if str(target_title).lower() not in bot_closing.lower():
            llm_calls.note_title_drop('closing_without_title')
            bot_closing = closing_success_template(target_title)
        elif not titles_allowed(bot_closing, profile, backend, config, extra=(target_title,)):
            llm_calls.note_title_drop('closing')
            bot_closing = closing_success_template(target_title)
        chat_history.append(turn("assistant", bot_closing, "closing"))
        write_chat_to_file(tmp_file, name_bot, bot_closing, config, "bot")
        write_chat_to_file(
            tmp_file, "System",
            f"<END> Session ended successfully. The target item '{target_title}' ({target_item_id}) was accepted by the user."
        )
        return True, 1, disliked_context, True, True

    # Rejection
    recommended_ids = [r[config['col_itemid']] for r in topN]
    llm_calls.note_flow(('rejection', 'all'))
    if llm_calls.rng(config, 'rejection_explanation').random() < config.get('rejection_explanation_ratio', 0.7):
        llm_calls.note_flow(('rejection', 'with_reason'))

        def reason(note=None):
            return _opener_checked(config, lambda opener=None: _checked_user_line(
                lambda: generate_rejection_explanation(
                    config, client_chat, item_row, topN,
                    previous_rejections=previous_rejections, chat_history=chat_history, user_profile=profile,
                    same_title=any(str(r[config['col_title']]) == str(target_title) for r in topN),
                    note='\n'.join(n for n in (note, opener) if n) or None,
                ),
                negation_values, lambda: _rejection_template(config), 'reject', exact_values), chat_history)
        user_msg = _repeat_checked_reason(config, reason, previous_rejections, item_row)
    else:
        user_msg = _rejection_template(config)
    previous_rejections.append(user_msg)
    disliked_context += f" I do not want: {user_msg}"
    rejected_item_ids.update(str(pid) for pid in recommended_ids)
    chat_history.append(turn("user", user_msg, "reject"))
    write_chat_to_file(tmp_file, name_user, user_msg, config, "user")
    return False, 0, disliked_context, True, True



def _start_conversation(config, client_chat, tmp_file, name_bot, name_user,
                        target_item_id, target_title, item_row, cset, schema=None, backend=None):
    """Write the recommender's opening question and the user's first turn (one category and nothing else; utils/opening.py); add the opening category to cset. Returns (chat_history, opening) — opening
    is utils.opening.choose_category's dict plus 'question', 'request', 'template_used' and 'display' (what the
    user asked for, e.g. 'horror movie')."""
    chat_history = []
    bot_msg, _ = opening.opening_question(config, client_chat, backend)
    chat_history.append(turn("assistant", bot_msg, "greeting"))
    write_chat_to_file(tmp_file, name_bot, bot_msg, config, "bot")

    choice = opening.choose_category(config, client_chat, backend, item_row, target_item_id, target_title, schema)
    user_msg, template_used = opening.opening_request(config, client_chat, choice['category'], target_title, item_row)
    llm_calls.note_opening(choice['tier'])
    opening.apply_constraint(cset, choice)
    chat_history.append(turn("user", user_msg, "request"))
    write_chat_to_file(tmp_file, name_user, user_msg, config, "user")
    return chat_history, {**choice, 'question': bot_msg, 'request': user_msg, 'template_used': template_used,
                          'display': opening.display(config, choice)}


# recommender chit-chat is said in statements only (the chitchat_* prompts ask for that). A line asks when it has a
# question mark, a sentence (or a clause after a dash) that opens with a question word ("What felt off."), or a
# request for more ("give me one more detail", "tell me more"): in front of the question of a question turn it would
# be a second follow-up, in front of a recommendation a question the user cannot answer
_QUESTION_START = re.compile(r"(?:^|[.!;:—–]\s*)(?:what|which|who|whom|whose|why|how|where|when|do|does|did|is|are|"
                             r"was|were|can|could|would|will|should|shall|have|has|any|anything)\b", re.I)
_ASKS_FOR_MORE = re.compile(r"\b(?:tell|give|show) me\b|\blet me know\b|\bfill me in\b|\bwalk me through\b|"
                            r"\bclue me in\b|\b(?:more|another|any|other|extra) (?:details?|info|information|hints?|"
                            r"clues?|specifics)\b|\bwhat else\b|\bkeep going\b|\bdescribe\b|\bshare\b", re.I)


def asks(text) -> bool:
    """True when a chit-chat line asks something (see above)."""
    text = str(text or '').strip()
    return '?' in text or bool(_QUESTION_START.search(text)) or bool(_ASKS_FOR_MORE.search(text))


def _recommended_titles(chat_history):
    """The titles the recommender recommended earlier in this conversation (the quoted spans of its 'recommend'
    turns): the chit-chat may name them."""
    from utils.profiles import _QUOTED
    return {m.group(1).strip() for t in chat_history or () if t.get('role') == 'assistant' and t.get('act') == 'recommend'
            for m in _QUOTED.finditer(t.get('content') or '')}


def _round2_line_inputs(config, cset, item):
    """(B.1, B.3): the fields of the user's active constraints
    (R1, rec_line_shape_check) and the year ranges the item does not meet (R3, rec_wording_check), from the parser's
    constraints only (the recommender sees the dialogue and the catalogue). {} with both switches off."""
    if cset is None or not (config.get('rec_line_shape_check') or config.get('rec_wording_check')):
        return {}
    from utils import ranges
    from utils.constraint_match import match
    found = match(cset.active(), item, config)
    out = {}
    if config.get('rec_line_shape_check'):
        out['asked_fields'] = sorted({e['field'] for k in ('met', 'unmet', 'unchecked') for e in found[k]
                                      if e.get('field')})
    if config.get('rec_wording_check'):
        out['unmet_years'] = [tuple(e['value'])[:2] for e in found['unmet'] if e.get('field') == ranges.YEAR_FIELD
                              and isinstance(e.get('value'), (list, tuple)) and len(e['value']) >= 2]
    return out


def chit_meta_problem(config, text):
    """pilot fix F3 (chit_chat_meta_check): 'meta' when the line in front of a recommendation talks about the
    simulation (chit_chat_meta_patterns: "the prompt", "the criteria"), 'plural' when with rec_top_n 1 it refers to
    the recommendation as several (chit_chat_plural_patterns: "these align nicely"), else None. Counted:
    rc2_checks.chit_chat_meta (checked, and the reasons of the failed lines)."""
    from utils.opening import item_noun
    from utils.utils import load_prompts
    prompts = load_prompts(config)
    llm_calls.note_rc2('chit_chat_meta', 'checked')
    found = None
    if any(re.search(p, text or '', re.I) for p in prompts.get('chit_chat_meta_patterns') or []):
        found = 'meta'
    elif int(config.get('rec_top_n', 1)) == 1 and any(
            re.search(p, text or '', re.I) for p in (prompts.get('chit_chat_plural_patterns') or []) + (
                [x.replace('{item_noun}', re.escape(item_noun(config))) for x in
                 (prompts.get('chit_chat_plural_patterns_extra') or []) + (
                     (prompts.get('chit_chat_plural_patterns_v2') or []) if rec_line.pilot2(config) else [])]
                if config.get('rec_wording_check') else [])):
        found = 'plural'      # round 2, R3: the extra patterns with rec_wording_check (and "a few that", round2_pilot2)
    if found:
        llm_calls.note_rc2('chit_chat_meta', 'failed', [found])
    return found


def _unique_chit_chat(config, client_chat, speaker, user_profile, context, context_data,
                      chat_history, used_chit_chat: set, backend=None, turn_kind=None) -> str | None:
    """Generate a recommender chit-chat line, or None. A line fails when it asks something (asks; only in front of
    the recommender's question or recommendation, turn_kind), names a person the catalogue does not have
    (utils.names), names a title outside the user's history and the catalogue (title check, design §3), or
    repeats a line of this conversation. With turn_kind ('question' / 'recommendation': the line was drawn with
    chit_chat_ratio) a failing line is generated once more and dropped only when the new line fails too (b,
    D5); counted per turn kind and reason in the run summary ('chit_chat'). Without turn_kind a failing line is
    dropped at once."""
    def generate():
        return generate_chit_chat(config, client_chat, speaker, user_profile=user_profile,
                                  context=context, context_data=context_data, chat_history=chat_history)
    allowed = catalogue_text(backend, config)

    def problem(chit):
        if not chit:
            return 'empty'
        if turn_kind and asks(chit):
            return 'question'
        if speaker == "bot" and unknown_names(chit, allowed):
            return 'name'
        if speaker == "bot" and not titles_allowed(chit, user_profile, backend, config,
                                                   extra=_recommended_titles(chat_history)):
            return 'title'
        if chit in used_chit_chat:
            return 'repeat'
        if speaker == "bot" and turn_kind == 'recommendation' and config.get('chit_chat_meta_check'):
            return chit_meta_problem(config, chit)
        return None

    if turn_kind:
        llm_calls.note_chit(turn_kind, 'drawn', context)
    chit = generate()
    reason = problem(chit)
    if reason and turn_kind:
        llm_calls.note_chit(turn_kind, 'rewritten', context, reason)
        if reason == 'name':
            llm_calls.note_names('rewritten', 'chit_chat', unknown_names(chit, allowed))
        chit = generate()
        reason = problem(chit)
    if reason:
        if reason == 'title':
            llm_calls.note_title_drop(f"chit_chat:{context}")
        if reason == 'name':
            llm_calls.note_names('fallback', 'chit_chat', unknown_names(chit, allowed))
        if turn_kind:
            llm_calls.note_chit(turn_kind, 'dropped', context, reason)
        return None
    used_chit_chat.add(chit)
    if turn_kind:
        llm_calls.note_chit(turn_kind, 'kept', context)
    return chit


REPEAT_JACCARD = 0.6     # 11-02 R2: content-word Jaccard at or above which a rejection reason repeats an earlier one
_REPEAT_STOP = set('a an the i i m im just that this for with and to of in is it s my me so yeah right really '
                   'something some more not but too what i m looking'.split())


def _reason_words(text):
    return {w for w in re.findall(r"[a-z']+", str(text or '').lower().replace('’', "'")) if w not in _REPEAT_STOP}


def repeats_reason(text, earlier):
    """11-02 R2: a rejection reason repeats one of `earlier` (this conversation's rejections) when, lowercase and
    without punctuation, it is the same, or the two share at least REPEAT_JACCARD of their content words. The chit-chat
    repeat check compares the exact line only, so the Jaccard threshold is this module's constant (no config key)."""
    norm = lambda t: re.sub(r"[^a-z0-9]+", ' ', str(t or '').lower().replace('’', "'")).strip()
    words = _reason_words(text)
    for e in earlier:
        if norm(text) == norm(e):
            return True
        other = _reason_words(e)
        if words and other and len(words & other) / len(words | other) >= REPEAT_JACCARD:
            return True
    return False


def _conflict_checked_reason(config, reason, item_row, note=None):
    """(text, template_used) of a rejection with a reason that does not turn down what the user wants (11-02 R4:
    utils.negation.rejection_conflicts, the target's own genre (a) or era (b)): a reason that does is made once more
    with rejection_conflict_retry (the turned-down genres / era named); when that one does too, a user_rejections
    template. Only when the dataset has the rules (genre_variants, range_fields.release_year). Counted in the run
    summary ('rejection_target_conflict'). The user side only, with the target facts it already has (Eq. 2)."""
    from utils.negation import rejection_conflicts
    from utils.utils import P
    text = reason(note)
    if not (config.get('genre_variants') or (config.get('range_fields') or {}).get('release_year')):
        return text, False
    llm_calls.note_flow(('rejection_target_conflict', 'checked'))
    hits = rejection_conflicts(text, item_row, config)
    if not hits:
        return text, False
    for rule in sorted({r for r, _ in hits}):
        llm_calls.note_flow(('rejection_target_conflict', f'hit_{rule}'))
    llm_calls.note_flow(('rejection_target_conflict', 'rewritten'))
    features = ', '.join(sorted({w for _, w in hits}))
    logging.getLogger().info(f"rejection conflict: the reason turns down what the user wants ({hits}); generating it "
                             f"once more: {text!r}")
    text = reason(P(config, 'rejection_conflict_retry', features=features))
    if not rejection_conflicts(text, item_row, config):
        return text, False
    llm_calls.note_flow(('rejection_target_conflict', 'template_used'))
    logging.getLogger().info("rejection conflict: the new reason turns it down too; a rejection template is used")
    return _rejection_template(config), True


def _repeat_checked_reason(config, reason, previous_rejections, item_row=None):
    """A rejection with a reason (reason(note) makes it, with the negation and exact-value checks) that does not turn
    down what the user wants (_conflict_checked_reason, R4) and does not repeat an earlier rejection of this
    conversation (repeats_reason): a repeating one is made once more with rejection_repeat_retry added to the request
    (in other words, about this recommendation; the last three reasons stay in the prompt), checked by R4 again; when
    that one repeats too, a user_rejections template (J4). Counted in the run summary ('rejection_repeat': checked,
    rewritten, template_used)."""
    from utils.utils import load_prompts
    text, templated = _conflict_checked_reason(config, reason, item_row)
    if templated or not previous_rejections:
        return text
    llm_calls.note_flow(('rejection_repeat', 'checked'))
    if not repeats_reason(text, previous_rejections):
        return text
    llm_calls.note_flow(('rejection_repeat', 'rewritten'))
    logging.getLogger().info(f"rejection repeat: the reason repeats an earlier one; generating it once more: {text!r}")
    text, templated = _conflict_checked_reason(
        config, reason, item_row, note=(load_prompts(config).get('rejection_repeat_retry') or '').strip() or None)
    if templated or not repeats_reason(text, previous_rejections):
        return text
    llm_calls.note_flow(('rejection_repeat', 'template_used'))
    logging.getLogger().info("rejection repeat: the new reason repeats too; a rejection template is used")
    return _rejection_template(config)


def _checked_user_line(generate, values, fallback, act, exact=()):
    """A user answer / rejection that does not negate the target's own values (utils.negation; the root of
    ) and does not say its exact year or rating (`exact`: utils.ranges.exact_patterns).
    generate makes the line; when it fails a check it is made once more, and when that one fails too, fallback
    gives a generic line without the attribute. Counted per check (run summary 'target_negation', 'exact_values')."""
    text = generate()
    hits, exact_hit = negated(text, values), exact_hits(text, exact)
    if not hits and not exact_hit:
        return text
    if hits:
        llm_calls.note_negation('hit', act, hits)
    if exact_hit:
        llm_calls.note_exact('hit', act, exact_hit)
    text = generate()
    if text and not negated(text, values) and not exact_hits(text, exact):
        if hits:
            llm_calls.note_negation('rewritten', act)
        if exact_hit:
            llm_calls.note_exact('rewritten', act)
        return text
    if hits:
        llm_calls.note_negation('fallback', act)
    if exact_hit:
        llm_calls.note_exact('removed', act)
    return fallback()


def _question_problem(config, text):
    """Why an attribute question fails the check: 'empty', 'meta' (one of attribute_question_meta_patterns: the line
    talks about the task instead of asking the user), 'listing' (a list of values, "X or Y") or 'discovery' (asks
    whether the user already has a particular one in mind; both as the attribute question pool's checks, review 11-02 P5: utils.line_checks), or None."""
    if not text or not text.strip():
        return 'empty'
    from utils.utils import load_prompts
    patterns = load_prompts(config).get('attribute_question_meta_patterns') or []
    if any(re.search(p, text.strip(), re.I) for p in patterns):
        return 'meta'
    if LISTING.search(text):
        return 'listing'
    if KNOWN_ITEM.search(text):
        return 'discovery'
    return None


def _checked_question(config, generate, template, fallback=False):
    """A static / adaptive attribute question that passes _question_problem: a failing
    one is made once more with attribute_question_retry (generate(True)); when that one fails too, template is
    used. Counted in the run summary ('question_check'; fallback: the attribute question pool has no question for
    this attribute, counted in 'question_fallback' too, P5)."""
    text = generate(False)
    llm_calls.note_question_check('checked', fallback=fallback)
    reason = _question_problem(config, text)
    if not reason:
        return text
    llm_calls.note_question_check('rewritten', reason, fallback=fallback)
    text = generate(True)
    reason = _question_problem(config, text)
    if not reason:
        llm_calls.note_question_check('kept', fallback=fallback)
        return text
    llm_calls.note_question_check('template', reason, fallback=fallback)
    return template()


def _opener_checked(config, generate, chat_history):
    """generation option 1.9 (user_opener_check): a user line written by the chat model (an attribute answer, a rejection reason)
    whose first two words are those of an earlier user line of this conversation is made once more; the second one is
    kept either way (a template would repeat more). Counted: rc2_checks.user_opener. Off: generate, as default generation.
    generate(note=None) makes the line; the rewrite's request carries user_opener_retry_note with the repeated opening
    (pilot fix F4: the rewrite was the same request, and came back with the same opening)."""
    if not config.get('user_opener_check'):
        return generate()
    earlier = {rec_line.opening(m.get('content')) for m in chat_history or () if m.get('role') == 'user'}
    earlier.discard('')
    text = generate()
    llm_calls.note_rc2('user_opener', 'checked')
    if not text or rec_line.opening(text) not in earlier:
        return text
    llm_calls.note_rc2('user_opener', 'rewritten')
    words = re.findall(r"\S+", str(text))[:2]
    again = generate(P(config, 'user_opener_retry_note', opening=' '.join(words).strip(' ,.;:!?-—')))
    llm_calls.note_rc2('user_opener', 'kept' if again and rec_line.opening(again) not in earlier else 'still_repeated')
    return again or text


def _value_checked(config, generate, attribute, value, item_type=None):
    """optional generation (plan 1.8 #72, M5): a rephrased attribute answer that changed the value (utils.utils.value_problem: a
    rating level turned around, another period, another language) is made once more with rephrase_value_retry;
    when that one changes it too, the rephrase_attribute_fallback template says the value. generate(extra) makes
    the line (extra: the retry note or None). Without rating_answer_check / rephrase_value_check: generate(None),
    as default generation. Counted in the run summary (rc2_checks.rephrase_value)."""
    from utils.utils import value_check_kind, value_fallback, value_problem
    kind = value_check_kind(config, attribute, value)
    if kind is None:
        return generate(None)
    site = 'rephrase_value'
    text = generate(None)
    llm_calls.note_rc2(site, 'checked')
    problem = value_problem(config, attribute, value, text) if text else None
    if not problem:
        return text
    llm_calls.note_rc2(site, 'rewritten', [problem[0]])
    said = {'rating_reversed': 'it turned the level around', 'year_other': f'it named another period: {problem[1]}',
            'name_other': f'it named another one: {problem[1]}'}[problem[0]]
    shown = ((config.get('value_names') or {}).get(attribute) or {}).get(str(value), value)
    text = generate(P(config, 'rephrase_value_retry', problem=said, value=shown))
    problem = value_problem(config, attribute, value, text) if text else ('empty', '')
    if not problem:
        llm_calls.note_rc2(site, 'kept')
        return text
    llm_calls.note_rc2(site, 'fallback', [problem[0]])
    return value_fallback(config, attribute, value, item_type)


def _language_checked(config, generate, row, fallback):
    """a free-mode reply that names a language other than the item's own (utils.utils.language_problem) is
    made once more; when that one does too, fallback (a free_user_fallback_prompts line). Counted in the run
    summary (rc2_checks.free_language)."""
    from utils.utils import language_problem

    def checked():
        text = generate()
        llm_calls.note_rc2('free_language', 'checked')
        wrong = language_problem(config, row, text)
        if not wrong:
            return text
        llm_calls.note_rc2('free_language', 'rewritten', [wrong])
        text = generate()
        if not language_problem(config, row, text):
            llm_calls.note_rc2('free_language', 'kept')
            return text
        llm_calls.note_rc2('free_language', 'fallback')
        return fallback()
    return checked


def _name_checked(generate, allowed, fallback, site):
    """A recommender line (explanation, closing) that names no person outside `allowed` (utils.names): a
    line with an unknown name is made once more; when that one has one too, fallback is used. Counted in the run
    summary ('name_check')."""
    text = generate()
    if not text:
        return text
    llm_calls.note_names('checked', site)
    names = unknown_names(text, allowed)
    if not names:
        return text
    llm_calls.note_names('rewritten', site, names)
    text = generate()
    names = unknown_names(text, allowed) if text else []
    if text and not names:
        llm_calls.note_names('kept', site)
        return text
    llm_calls.note_names('fallback', site, names)
    return fallback()


def _leak_checked_answer(config, answer, facets):
    """static / adaptive: the answer for a non-column attribute (read from the item's whole text), with the plot
    checks (utils.plot.leaks: no shared n-gram with the text, no proper noun of it, no title, no year). A failing
    answer is made once more; None when that one fails too (the caller gives a no-preference reply; discovery,  never "don't remember"). Counted in the run summary ('attribute_leak')."""
    n = int(config.get('plot_check_ngram') or plot.DEFAULT_NGRAM)
    line = answer()
    if not line:
        return line
    reasons = plot.leaks(line, facets.check_text or '', facets.title, n)
    llm_calls.note_attribute_leak('checked')
    if not reasons:
        return line
    llm_calls.note_attribute_leak('rewritten', reasons)
    line = answer()
    reasons = plot.leaks(line, facets.check_text or '', facets.title, n) if line else ['empty']
    if not reasons:
        llm_calls.note_attribute_leak('kept')
        return line
    llm_calls.note_attribute_leak('forgotten', reasons)
    return None


def _plot_answer(config, client_chat, facets):
    """static / adaptive: the user's answer to a plot question, a taste at the level of the theme or premise
    (discovery; plot.premise) ('' when the lines kept giving the target away, or the target has no text)."""
    return plot.premise(config, client_chat, facets) or ''


def _note_recommendation(rounds, succeed, consecutive):
    """The flow counts of one recommendation (llm_calls.note_flow): the run of questions before it, and whether the
    first retrieval (right after the opening) recommended and hit the target."""
    llm_calls.note_flow(('run', consecutive))
    if rounds == 1:
        llm_calls.note_flow('first_recommended')
        if succeed:
            llm_calls.note_flow('first_hit')


def _note_flow_end(questions, consecutive):
    """The flow counts at the end of a conversation: its number of questions, and a last run of questions that no
    recommendation ended."""
    if consecutive:
        llm_calls.note_flow(('run', consecutive))
    llm_calls.note_flow(('questions', questions))


def attribute_display(config, attribute, item_type=None):
    """The name of an attribute in the prompts and the dialogue (11-01, rule 2): a schema
    attribute's item_attributes label; an offline attribute's display_name; otherwise the key made natural (no
    underscore, no camel case). Never the column key."""
    labels = config.get('item_attributes') or {}
    by_lower = {k.lower().replace('_', ' '): v for k, v in labels.items()}
    return (labels.get(attribute) or by_lower.get(str(attribute).lower().replace('_', ' '))
            or offline_attributes.display_name(config, attribute, item_type))   # item_type: 11-02 R5


def _offline_candidates(config, opened, chat_history, return_type=False):
    """Adaptive's offline attributes for this conversation ( batch 3; Eq. 2): those of the type the user
    named — the opening category, kept only when it is said in one of the user's turns — never the target's type.
    Without item_type_field every offline attribute applies. A category that names no type of the file (or no
    category: tier 3) gives none, counted type_unmatched. Gets the opening and the dialogue only, no target."""
    category = opened.get('category')
    said = ' '.join(t['content'].lower() for t in chat_history if t.get('role') == 'user')
    if category and str(category).lower() not in said:
        category = None
    attrs, matched = offline_attributes.for_category(config, category)
    if not matched:
        # no addition at run time: schema attributes only; the run summary lists the type
        llm_calls.note_offline('type_unmatched')
        if category:
            llm_calls.note_offline(('missing_type', str(category).lower()))
            logging.getLogger().info(f"offline attributes: the category '{category}' names no type of "
                                     f"offline_attributes_file; schema attributes only. Select a matching offline resource; see data/imdb_ext/README.md.")
    if return_type:             # 11-02 R5: the type the attributes come from (None without a type field)
        return attrs, (category if attrs and offline_attributes.type_field(config) is not None else None)
    return attrs


def _stated_attributes(cset, attributes):
    """The attributes the user has stated a preference for: a constraint of the
    parser on the attribute's field that keeps something (in / eq / range; not a not_in). Only the dialogue (the
    parser reads the user's turns): never the target. An attribute without a field (plot) is never stated."""
    fields = {c.field for c in cset.active() if c.op in ('in', 'eq', 'range')}
    return {a for a in attributes if a in fields}


def _limit_or_none(config, key, meaning):
    """A limit that is an integer of at least 1, or null (not in use); ConfigError for 0, a negative number, a
    non-integer, a string or a boolean."""
    value = config.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise llm_calls.ConfigError(f"Config error: '{key}' must be an integer of at least 1 ({meaning}) or null, got "
                                    f"{value!r}. Please reconfigure.")
    return value


def max_consecutive_offline_pass(config):
    """max_consecutive_offline_pass (second review B6; adaptive): after this many offline-attribute questions in a
    row answered with no particular requirement (a pass turn), the next question is about a schema attribute while
    one is left; null: not in use."""
    return _limit_or_none(config, 'max_consecutive_offline_pass',
                          'offline-attribute questions answered with a pass in a row before a schema attribute')


def max_rec_after_exhaustion(config):
    """max_rec_after_exhaustion (second review B7; static / adaptive): counted from the moment the askable attributes
    are used up (asked, or stated by the user), the N-th recommendation that is rejected ends the dialogue as failed
    (attributes_exhausted); max_rec_attempts still applies, whichever comes first. null: the behaviour before
    (recommend until max_rec_attempts). Free mode is not affected."""
    return _limit_or_none(config, 'max_rec_after_exhaustion',
                          'recommendations after the askable attributes are used up')


def max_questions(config):
    """max_questions: an integer of at least 1, the most consecutive questions between
    recommendations (counted again after each rejection); 0, a negative number, a non-integer or no value is a config
    error (no "unset or 0 means 99" any more; the default 3 comes from system.yaml)."""
    value = config.get('max_questions')
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise llm_calls.ConfigError(
            f"Config error: 'max_questions' must be an integer of at least 1 (the most consecutive questions between "
            f"recommendations), got {value!r}. Please reconfigure.")
    return value


def max_total_rounds(config):
    """Return the effective main-loop round limit and its source (auto or config).

    max_rec_attempts counts recommendation turns that actually display items,
    once per turn even when rec_top_n is greater than one. Questions, empty
    retrievals and model calls do not increment that counter. Its default is 6;
    use a positive YAML integer. max_recommendations is not an alias.

    max_questions validates an integer of at least one (not a boolean). A null
    max_total_rounds becomes max_rec_attempts * (max_questions + 1) + 1. An
    explicit value is converted with int() and rejected on conversion failure
    or when below that lower bound. This function does not separately validate
    the type or positivity of max_rec_attempts.

    With one recommendation and one consecutive question, the automatic bound
    is 3 and an explicit limit of 5 is valid. Leaving the recommendation default
    at 6 while setting one consecutive question gives a lower bound of 13, so 5
    is rejected before dispatch. This is a per-dialogue bound, not a task count.
    """
    rec = int(config.get('max_rec_attempts') or 0)
    auto = rec * (max_questions(config) + 1) + 1
    value = config.get('max_total_rounds')
    if value is None:
        return auto, 'auto'
    try:
        value = int(value)
    except (TypeError, ValueError):
        raise llm_calls.ConfigError(f"Config error: 'max_total_rounds' must be an integer or null, got {value!r}. "
                                    f"Please reconfigure.")
    if value < auto:
        raise llm_calls.ConfigError(
            f"Config error: 'max_total_rounds' {value} is below max_rec_attempts × (max_questions + 1) + 1 = {auto}: "
            f"it would stop dialogues that are still recommending or asking. Set it to null (automatic) or to at "
            f"least {auto}. Please reconfigure.")
    return value, 'config'


def _round_limit_reached(config, rounds, mode, user_id, target_item_id) -> bool:
    """Stop-loss: True once the main loop has run max_total_rounds rounds (max_total_rounds(config); automatic by
    default).

    A round is one main-loop iteration (one retrieval). A round that shows no item and cannot ask changes nothing,
    so a dialogue whose retrievals keep coming back empty would loop forever.
    The caller then ends it through the normal failure path (succeed=0).
    Only a counter comparison: no LLM call, no random draw.
    """
    limit, _ = max_total_rounds(config)
    if rounds <= limit:
        return False
    llm_calls.note_round_limit()
    logging.getLogger().warning(
        f"Dialogue stopped after {limit} rounds without an accepted recommendation "
        f"(max_total_rounds; mode {mode}, strategy {config.get('generation_strategy', 'unknown')}, "
        f"user {user_id}, target {target_item_id}); saved as failed (succeed=0).")
    return True


def _save_conversation(chat_folder, user_id, target_item_id, number_turns, rec_attempts, succeed, timestamp, tmp_file):
    """Rename the temporary conversation file to the final standardised filename.

    Final filename pattern::

        {user_id}-{item_id}-{num_turns}-{rec_attempts}-{succeed}-{timestamp}.txt

    ``succeed`` is 1 if the target item was accepted by the simulated user, 0 otherwise.

    If LLM calls of this conversation were replaced by fallback text, a last line
    ``System: <FALLBACK> fallbacks=N sites=... errors=...`` is appended first (utils.llm_calls.fallback_line);
    without fallbacks the file is unchanged.

    Never overwrites: conversations of the same user and item that start in the same
    second and end the same way compute the same name. If the name is taken, ``timestamp``
    (%Y%m%d%H%M%S) moves on by one second (calendar arithmetic, 59 s carries into the next minute) and the
    next name is tried, at most 1000 times. Only the timestamp field changes; the format stays the same.

    How the name is taken, atomically across threads and processes:

    * ``os.link(tmp_file, final_file)`` first: fails with FileExistsError if the name exists; otherwise the
      final file appears at once with its full content, and the tmp file is removed afterwards. If the
      process dies between the two steps, the complete final file and the tmp file are both left in the
      run folder; the tmp file ({strategy}-{item}{-user}-tmp-{ts}-{id}.txt) is a duplicate. Every tool that
      reads conversation files (metrics, judge, NLP metrics) skips tmp files with
      utils.dialogue_files.is_tmp_dialogue; a resume (utils.resume) moves it to incomplete/ with every file of a
      conversation not in the completion list. Between the link and the removal the conversation is added to
      the completion list of a resumable run (llm_calls.saved); a final file whose entry is missing (the process
      died in between) is run again by a resume.
    * Where hard links are not supported (FAT / exFAT, some network shares: any OSError other than
      FileExistsError), the name is reserved with an exclusive create (O_CREAT | O_EXCL, atomic on Linux,
      macOS and Windows), the placeholder descriptor is closed at once, and ``os.replace`` moves the tmp
      file over it (Windows cannot replace a file that is open). If the process dies between the two
      steps, an empty file with a complete name is left: the tools above would count it from its name.
      If ``os.replace`` fails, the placeholder is removed and the tmp file kept.
    """
    line = llm_calls.fallback_line()          # Only when LLM fallbacks were used
    if line:
        write_chat_to_file(tmp_file, "System", line)
    uid = str(user_id) if user_id is not None else "user"
    ts = datetime.datetime.strptime(str(timestamp), TS_FORMAT)
    for _ in range(1000):
        final_file = os.path.join(chat_folder, f"{uid}-{target_item_id}-{number_turns}-{rec_attempts}-{succeed}-"
                                               f"{ts.strftime(TS_FORMAT)}.txt")
        try:
            os.link(tmp_file, final_file)
        except FileExistsError:
            ts += datetime.timedelta(seconds=1)
            continue
        except OSError:                          # no hard links on this file system
            try:
                os.close(os.open(final_file, os.O_CREAT | os.O_EXCL | os.O_WRONLY))   # closed before replace
            except FileExistsError:
                ts += datetime.timedelta(seconds=1)
                continue
            try:
                os.replace(tmp_file, final_file)     # replaces our own empty placeholder
            except BaseException:
                os.remove(final_file)                # keep the tmp file, free the name
                raise
            llm_calls.saved(final_file, succeed)
            return final_file
        llm_calls.saved(final_file, succeed)     # the completion list first (a resumable run)
        os.remove(tmp_file)
        return final_file
    raise FileExistsError(f"no free file name for {tmp_file} after 1000 attempts")


def _end_failed(tmp_file, name_bot, name_user, target_title, target_item_id, config=None, client_chat=None, chat_history=None,
                round_limit=False, attributes_exhausted=False):
    """Write the bot's closing apology and a FAILED system tag to the conversation file.

    If *config* and *client_chat* are provided the closing message is generated
    by the LLM for naturalness; otherwise a phrase is sampled from
    the phrase template file (``bot_closing_failed``, the group of the dataset's activity; ``phrase_templates_file``;
    ).
    *round_limit*: the dialogue was stopped by ``max_total_rounds``, not by running out of
    ``max_rec_attempts``; only the reason at the end of the System line differs .
    *attributes_exhausted*: stopped by ``max_rec_after_exhaustion`` (second review B7): the askable attributes were
    used up and that many recommendations after it were rejected.
    """
    _closing_failed = phrase_group(config, 'bot_closing_failed') or ["Sorry I couldn't find a good match today."]
    from utils import phrase_variants
    drawn = phrase_variants.draw(config, ['bot_closing_failed'], 'closing_failed') if config else None
    if drawn is not None:                   # (measure 6): the variant pool, no LLM call
        closing = fill_phrase(config, drawn[0])
    elif config and client_chat:
        # no item: any person's name in it is made up
        closing = _name_checked(lambda: generate_bot_closing_failed(config, client_chat, chat_history), '',
                                lambda: fill_phrase(config, _draw(config, 'bot_closing_failed', _closing_failed,
                                                                  'closing_failed')), 'closing_failed')
    else:
        closing = fill_phrase(config, _draw(config, 'bot_closing_failed', _closing_failed, 'closing_failed'))
    write_chat_to_file(tmp_file, name_bot, closing)
    write_chat_to_file(
        tmp_file, "System",
        f"<FAILED> Session ended. The target item '{target_title}' ({target_item_id}) was not found "
        + ("before the dialogue round limit (max_total_rounds) was reached." if round_limit
           else "after the askable attributes were used up (max_rec_after_exhaustion)." if attributes_exhausted
           else "within the maximum recommendation attempts.")
    )


# ---------------------------------------------------------------------------
# simulate_free
# ---------------------------------------------------------------------------

@llm_calls.conversation
def simulate_free(config: Config, dataset: Dataset, user_id, target_item_id,
                  client_chat, client_embeddings, backend, user_profiles=None):
    """Run one **Free-mode** conversational recommendation session.

    In Free mode the bot issues open-ended follow-up prompts (e.g. "Tell me
    more about what you're looking for") and the simulated user responds with
    free-form natural-language descriptions derived from the target item's
    metadata. Retrieval embeds request/answer context plus configured constraint
    keywords; pass turns and whole rejection sentences are not query text.

    The session ends when:

    * The target item appears in a recommendation round and the user accepts it
      (``succeed=1``), **or**
    * ``max_rec_attempts`` recommendation rounds or ``max_total_rounds`` are exhausted
      (``succeed=0``). Service failures can instead abort or take a counted fallback.

    The completed conversation is saved under::

        {outputs_folder}/{dataset}/{mode_refinement}/{generation_strategy}/{timestamp}/...txt

    Args:
        config: Merged OmniSim configuration.
        dataset: Loaded CSV DataFrames (items, users, interactions).
        user_id: Simulated user ID (``None`` for anonymous guest sessions).
        target_item_id: Ground-truth item the user secretly wants.
        client_chat: Initialised LLM chat client.
        client_embeddings: Initialised embeddings client.
        backend: Local retrieval backend (``LocalBackend``).
        user_profiles: Pre-built user profile dict keyed by user_id (optional).
    """
    name_bot, name_user = config['name_bot'], config['name_user']
    profile = (user_profiles or {}).get(str(user_id), {}) if user_id is not None else {}

    item_info, item_row, target_title, target_category, _ = _get_item_info(config, dataset, target_item_id)
    if item_info.empty:
        _note_target_not_found(config, user_id, target_item_id)
    user_long_emb, user_short_emb = _get_user_embeddings(config, client_embeddings, profile)
    excluded_ids = _get_excluded_ids(config, dataset, user_id, target_item_id)
    cset, schema = ConstraintSet(), field_schema(backend, config)    # this conversation's constraints
    chat_folder, tmp_file, timestamp = _setup_output(config, target_item_id, user_id=user_id)
    strategy = config.get('generation_strategy', 'unknown')

    used_chit_chat: set = set()
    chat_history, opened = _start_conversation(config, client_chat, tmp_file, name_bot, name_user, target_item_id,
                                          target_title, item_row, cset, schema=schema, backend=backend)
    rejected_item_ids, previous_rejections = set(), []
    disliked_context = ""
    rec_attempts = 0
    shown_recs = 0   # counts only rounds where item titles were actually shown to the user
    number_turns = 1
    conversation_ended = succeed = 0

    item_row_local = item_info.iloc[0] if not item_info.empty else pd.Series({col: None for col in dataset.df_items.columns})
    negation_values = target_values(item_row_local, schema, config.get('genre_variants'))
    # the target values the user must not negate
    exact_values = exact_patterns(item_row_local, config)     # nor its exact year / rating
    # plot_mode fragment: one new facet per answer turn, the plot only as a vague fragment (utils.plot)
    facets = (plot.Facets(config, item_row_local, target_title, opened.get('category'))
              if plot.plot_mode(config) == 'fragment' else None)

    general_bot_msgs = phrase_group(config, 'free_bot_followups') or ['Could you tell me more?']   #
    # (#28): the follow-ups that presuppose an earlier recommendation, drawn only after one
    after_rec_msgs = phrase_group(config, 'free_bot_followups_after_rec')

    from utils.utils import load_prompts
    _bot_short_followups = _short_followups(config)
    _free_fallback_replies = load_prompts(config).get('free_user_fallback_prompts') or [
        "I'm not sure how to describe it exactly — something that just feels right."]

    def _pick_bot_followup():
        """Return a short follow-up question bot_short_followup_ratio% of the time. drawn from the
        variant pools without an LLM call (the after-recommendation pool only after a recommendation, #28); without
        a pool, a template rephrased by the chat model when the option is disabled."""
        from utils import phrase_variants
        short = bool(_bot_short_followups) and \
            llm_calls.rng(config, 'bot_followup').random() < config.get('bot_short_followup_ratio', 0.4)
        pools = ['bot_short_followups'] if short else ['free_bot_followups', 'free_bot_followups_after_rec']
        drawn = phrase_variants.draw(config, pools, 'bot_followup',
                                     allowed_pools=None if short or rec_attempts else ['free_bot_followups'])
        if drawn is not None:
            return fill_phrase(config, drawn[0])
        if short:
            phrase = fill_phrase(config, _draw(config, 'bot_short_followups', _bot_short_followups, 'bot_followup'))
        else:   # no pool
            phrase = fill_phrase(config, llm_calls.draw_template(
                config, 'free_bot_followups', general_bot_msgs + after_rec_msgs, 'bot_followup',
                allowed=None if rec_attempts else range(len(general_bot_msgs)))[1])
        return rephrase_phrase(config, client_chat, phrase)

    # every retrieval (the first right after the opening) decides. The gate passes ->
    # recommend; it holds -> ask (an open question); max_questions consecutive questions at most, counted again
    # after each recommendation (0.5)
    question_limit = max_questions(config)
    questions = consecutive = 0
    rounds = 0
    stopped_by_round_limit = False
    pending_notice = None

    while rec_attempts < config['max_rec_attempts'] and not conversation_ended:
        rounds += 1
        if _round_limit_reached(config, rounds, 'free', user_id, target_item_id):
            stopped_by_round_limit = True
            break
        # 11-02 R3: once the user has said there is nothing more to add (every facet said, restated once, then a
        # free_user_nothing_more answer), no more questions: every retrieval recommends (forced: free_facets_exhausted)
        said_all = facets is not None and facets.nothing_more
        can_ask = consecutive < question_limit and not said_all
        search_query, emb, s_constraints, s_ref_embs, notice = _search_inputs(
            config, client_chat, client_embeddings, backend, chat_history, cset, schema,
            excluded_ids | rejected_item_ids)
        conversation_ended, succeed, disliked_context, had_results, items_shown = _do_recommendation(
            config, client_chat, backend, emb, target_title, target_item_id, item_row,
            profile, chat_history, rejected_item_ids, previous_rejections, disliked_context,
            rec_attempts, user_long_emb, user_short_emb, excluded_ids, tmp_file, name_bot, name_user, used_chit_chat,
            query_text=search_query, search_constraints=s_constraints, reference_embeddings=s_ref_embs,
            relaxation_notice=notice or pending_notice, negation_values=negation_values, exact_values=exact_values,
            can_ask_next=can_ask, forced_reason='free_facets_exhausted' if said_all else 'max_questions', cset=cset,
        )
        if had_results:
            number_turns += 1
        # a relaxation notice is said with the next recommendation (a held retrieval shows nothing)
        pending_notice = None if items_shown else (notice or pending_notice)
        if items_shown:
            rec_attempts += 1
            shown_recs += 1
            _note_recommendation(rounds, succeed, consecutive)
            consecutive = 0
            continue                  # accepted, or rejected: retrieve again with the updated dialogue
        if not can_ask:
            continue                  # nothing to show and nothing to ask (max_total_rounds stops a dialogue that
                                      # never shows items again)

        if questions == 0 and opened.get('category'):
            # the recommender reacts to what the user said (the opening category), never to the target's own
            # categories (the recommender sees only the dialogue and the catalogue)
            base_msg = _pick_bot_followup()
            ctx, ctx_data = "category_react", {"category": opened['category']}
        else:
            base_msg = _pick_bot_followup()
            ctx, ctx_data = "transition", {}
        llm_calls.note_chit('question', 'turns')
        chit_drawn = llm_calls.rng(config, 'chit_chat').random() < config.get('chit_chat_ratio', 0.75)
        if config.get('rejection_reaction') and _after_rejection(chat_history):
            # Option 1.1 / M1: a reaction written by the chat model after every rejection (utils.reaction)
            chit = reaction.before_question(config, client_chat, chat_history,
                                            lambda: _ack_phrase(config, draw=True) if _ack_phrase(config) else '',
                                            backend=backend, profile=profile) if reaction.ratio_draw(config) else ''
            bot_msg = f"[chit-chat] {chit} {base_msg}" if chit else base_msg
        elif chit_drawn:
            if _after_rejection(chat_history) and _ack_phrase(config):
                # right after a rejection the line acknowledges it: a phrase template, no LLM call (F2)
                chit = _ack_phrase(config, draw=True)
                for event in ('drawn', 'kept', 'template'):
                    llm_calls.note_chit('question', event)
            else:
                chit = _unique_chit_chat(config, client_chat, "bot", profile, ctx, ctx_data, chat_history,
                                         used_chit_chat, backend=backend, turn_kind='question')
            bot_msg = f"[chit-chat] {chit} {base_msg}" if chit else base_msg
        else:
            bot_msg = base_msg
        chat_history.append(turn("assistant", without_chit_tag(bot_msg), "question"))
        write_chat_to_file(tmp_file, name_bot, bot_msg, config, "bot")

        # User responds with more descriptive details about the item they want
        if facets is not None:
            facets.next_turn()
            generate = lambda: generate_user_responses_free_facets(
                config, client_chat, item_row_local, facets, user_profile=profile, chat_history=chat_history)
        else:
            generate = lambda: generate_user_responses_free_mode(
                config, client_chat, item_row_local, user_profile=profile, chat_history=chat_history)
        if config.get('free_target_language_field'):     # a reply naming another language is made again
            generate = _language_checked(config, generate, item_row_local,
                                         lambda: _draw(config, 'free_user_fallback_prompts', _free_fallback_replies,
                                                       'free_fallback'))
        user_msg = _checked_user_line(generate, negation_values,
                                      lambda: _draw(config, 'free_user_fallback_prompts', _free_fallback_replies,
                                                    'free_fallback'),
                                      'answer', exact_values)
        chat_history.append(turn("user", user_msg, "answer"))
        write_chat_to_file(tmp_file, name_user, user_msg, config, "user")
        number_turns += 1
        questions += 1
        consecutive += 1

    _note_flow_end(questions, consecutive)
    if not conversation_ended:
        _end_failed(tmp_file, name_bot, name_user, target_title, target_item_id, config=config, client_chat=client_chat, chat_history=chat_history,
                    round_limit=stopped_by_round_limit)
        number_turns += 1

    _save_conversation(chat_folder, user_id, target_item_id, number_turns, shown_recs, succeed, timestamp, tmp_file)


# ---------------------------------------------------------------------------
# simulate_static / simulate_adaptive
# ---------------------------------------------------------------------------

def simulate_static(config, dataset, user_id, target_item_id,
                    client_chat, client_embeddings, backend, user_profiles=None):
    """Run one **Static-mode** conversational recommendation session.

    Static mode is schema-driven: the bot asks questions **only** about the
    predefined ``item_attributes`` specified in the dataset YAML (e.g. genre,
    release year, spoken language for movies).  User answers are rephrased into
    natural language and accumulated into a structured query for retrieval.

    This is a thin wrapper around:func:`simulate_adaptive` with
    ``attribute_by_openai=False``, which disables LLM-based attribute discovery
    and restricts the bot to the YAML-defined attribute list.

    Output format follows simulate_free. Static/Adaptive additionally honor
    max_rec_after_exhaustion when askable attributes have been exhausted.

    Args:
        config: Merged OmniSim configuration.
        dataset: Loaded CSV DataFrames.
        user_id: Simulated user ID (``None`` for guest).
        target_item_id: Ground-truth target item.
        client_chat: LLM chat client.
        client_embeddings: Embeddings client.
        backend: Local retrieval backend (``LocalBackend``).
        user_profiles: Pre-built user profiles (optional).
    """
    simulate_adaptive(config, dataset, user_id, target_item_id,
                      client_chat, client_embeddings, backend,
                      attribute_by_openai=False, user_profiles=user_profiles)


@llm_calls.conversation
def simulate_adaptive(config: Config, dataset: Dataset, user_id, target_item_id,
                      client_chat, client_embeddings, backend,
                      attribute_by_openai=True, user_profiles=None):
    """Run one **Adaptive-mode** conversational recommendation session.

    With attribute_order other than llm, Adaptive mode combines askable schema
    attributes with configured offline definitions for the category the user stated;
    planning does not call the LLM. attribute_order=llm uses model-proposed attributes
    filtered to the configured askable schema. It does not accept arbitrary new keys.
    attribute_by_openai=False selects Static mode's askable schema only.

    Each round retrieves first. The configured absolute or quantile gate recommends
    when it passes, or asks when it holds and a question is still allowed. Question
    order follows attribute_order, not necessarily random order. Exhausted attributes
    or the consecutive-question limit force recommendation when candidates exist.
    Target acceptance ends successfully; recommendation/round/exhaustion bounds can
    end without a hit. See max_total_rounds and max_rec_after_exhaustion.

    Args:
        config: Merged OmniSim configuration.
        dataset: Loaded CSV DataFrames.
        user_id: Simulated user ID (``None`` for guest).
        target_item_id: Ground-truth target item.
        client_chat: LLM chat client.
        client_embeddings: Embeddings client.
        backend: Local retrieval backend (``LocalBackend``).
        attribute_by_openai: True selects Adaptive planning (offline definitions unless
            attribute_order=llm); False selects the Static askable schema.
        user_profiles: Pre-built user profiles (optional).
    """
    from utils.utils import load_prompts
    name_bot, name_user = config['name_bot'], config['name_user']
    profile = (user_profiles or {}).get(str(user_id), {}) if user_id is not None else {}

    item_info, item_row, target_title, target_category, target_details = _get_item_info(config, dataset, target_item_id)
    if item_info.empty:
        _note_target_not_found(config, user_id, target_item_id)
    user_long_emb, user_short_emb = _get_user_embeddings(config, client_embeddings, profile)
    excluded_ids = _get_excluded_ids(config, dataset, user_id, target_item_id)
    cset, schema = ConstraintSet(), field_schema(backend, config)    # this conversation's constraints
    chat_folder, tmp_file, timestamp = _setup_output(config, target_item_id, user_id=user_id)
    strategy = config.get('generation_strategy', 'unknown')

    used_chit_chat: set = set()
    chat_history, opened = _start_conversation(config, client_chat, tmp_file, name_bot, name_user, target_item_id,
                                               target_title, item_row, cset, schema=schema, backend=backend)
    item_type = opened['display']
    negation_values = target_values(item_row, schema, config.get('genre_variants'))
    # the target values the user must not negate
    exact_values = exact_patterns(item_row if not item_info.empty else None, config)   #
    collected_attributes = {}
    rejected_item_ids, asked_attributes, previous_rejections = set(), set(), []
    value_answered = False   # the last answer was to a catalogue field (Q(a) after the sixth pilot: no take-up)
    disliked_context = ""
    rec_attempts = 0
    shown_recs = 0   # counts only rounds where item titles were actually shown to the user
    number_turns = 1
    conversation_ended = succeed = 0

    # Attribute discovery
    # the recommender plans its questions from what the user said (the opening category), not from the target's
    # own categories
    offline_attrs, offline_type = [], None
    if attribute_by_openai and question_order.attribute_order(config) != 'llm':
        #  batch 3 (adaptive's default): the askable schema attributes and the offline attributes of the
        # type the user named (never the target's; Eq. 2), drawn below with the conversation's stream; no LLM call.
        # attribute_order llm keeps the chat model's planning (extract_candidate_attributes / filter_attributes)
        offline_attrs, offline_type = _offline_candidates(config, opened, chat_history, return_type=True)
        candidate_attributes = extract_attributes_for_asking(config, client_chat, item_type, None, False)
        candidate_attributes += [a for a in offline_attrs if a not in candidate_attributes]
    else:
        candidate_attributes = extract_attributes_for_asking(
            config, client_chat, item_type, opened.get('category') or item_type, attribute_by_openai
        )
    candidate_attributes = question_order.planned(config, candidate_attributes)   # attribute_order (tier 2 C4)

    # Build reverse map: raw column key → human-readable label
    _no_pref_replies = user_variants.pool(config, 'adaptive_no_preference',            # Option 1.9 (unset: as default generation)
                                          load_prompts(config).get('adaptive_no_preference', []))
    # plot_mode fragment: a plot attribute gets one fragment of the text, never the whole text (utils.plot)
    plot_facets = (plot.Facets(config, item_row, target_title)
                   if plot.plot_mode(config) == 'fragment' and not item_info.empty else None)
    # discovery: the plot answer that cannot be said; by activity in the phrase templates
    # (plot_forgotten_replies / attribute_forgotten_replies are kept for the known-item scenario, not used here)
    _plot_no_pref_replies = user_variants.pool(config, 'plot_no_preference_replies',
                                               phrase_group(config, 'plot_no_preference_replies') or [
                                                   "No particular requirements for that."])

    # every retrieval (the first right after the opening) decides. The gate passes ->
    # recommend; it holds -> ask about the next askable attribute (not asked yet and not stated by the user);
    # max_questions consecutive questions at most, counted again after each recommendation; no askable attribute
    # left -> recommend (0.5)
    question_limit = max_questions(config)
    consecutive = 0
    exhausted_noted = False
    # second review B6: offline-attribute questions answered with a pass in a row (from the user's acts only, never
    # from the target or the values file; not reset by a recommendation); at the limit the next question is about a
    # schema attribute while one is left (adaptive with offline attributes only)
    offline_pass_limit = max_consecutive_offline_pass(config) if offline_attrs else None
    offline_pass_run, offline_limit_noted = 0, False
    # second review B7: recommendations after the askable attributes were used up; the N-th rejected one ends it
    rec_after_limit = max_rec_after_exhaustion(config)
    recs_after_exhaustion, stopped_by_exhaustion = 0, False
    rounds = 0
    stopped_by_round_limit = False
    pending_notice = None
    while rec_attempts < config['max_rec_attempts'] and not conversation_ended:
        rounds += 1
        if _round_limit_reached(config, rounds, 'static' if not attribute_by_openai else 'adaptive',
                                user_id, target_item_id):
            stopped_by_round_limit = True
            break
        search_query, emb, s_constraints, s_ref_embs, notice = _search_inputs(
            config, client_chat, client_embeddings, backend, chat_history, cset, schema,
            excluded_ids | rejected_item_ids)
        # after this round's parse: the attributes the user has stated count as asked
        stated = _stated_attributes(cset, candidate_attributes)
        remaining = [a for a in candidate_attributes if a not in asked_attributes and a not in stated]
        if not remaining and not exhausted_noted:
            llm_calls.note_flow('attributes_exhausted')
            exhausted_noted = True
        can_ask = bool(remaining) and consecutive < question_limit
        conversation_ended, succeed, disliked_context, had_results, items_shown = _do_recommendation(
            config, client_chat, backend, emb, target_title, target_item_id, item_row,
            profile, chat_history, rejected_item_ids, previous_rejections, disliked_context,
            rec_attempts, user_long_emb, user_short_emb, excluded_ids, tmp_file, name_bot, name_user, used_chit_chat,
            query_text=search_query, search_constraints=s_constraints, reference_embeddings=s_ref_embs,
            relaxation_notice=notice or pending_notice, negation_values=negation_values, exact_values=exact_values,
            can_ask_next=can_ask, forced_reason='max_questions' if remaining else 'no_attributes', cset=cset,
        )
        if had_results:
            number_turns += 1
        # a relaxation notice is said with the next recommendation (a held retrieval shows nothing)
        pending_notice = None if items_shown else (notice or pending_notice)
        if items_shown:
            rec_attempts += 1
            shown_recs += 1
            _note_recommendation(rounds, succeed, consecutive)
            consecutive = 0
            if exhausted_noted:       # a recommendation after the askable attributes were used up (B7)
                recs_after_exhaustion += 1
                if succeed:
                    llm_calls.note_flow('success_after_exhaustion')
                elif (rec_after_limit is not None and recs_after_exhaustion >= rec_after_limit
                      and rec_attempts < config['max_rec_attempts']):
                    stopped_by_exhaustion = True
                    break
            continue                  # accepted, or rejected: retrieve again with the updated dialogue
        if not can_ask:
            continue                  # nothing to show and nothing to ask (max_total_rounds stops it)

        # Select by planned order or by the current candidate pool.
        pool = (_question_pool(config, client_embeddings, backend, chat_history, cset,
                               excluded_ids | rejected_item_ids) if question_order.is_dynamic(config) else None)
        ask_from = remaining
        if offline_pass_limit is not None and offline_pass_run >= offline_pass_limit:
            if not offline_limit_noted:
                llm_calls.note_offline('threshold_conversations')
                offline_limit_noted = True
            schema_left = [a for a in remaining if a not in offline_attrs]
            if schema_left:
                ask_from = schema_left              # attribute_order's draw, among the schema attributes only
                llm_calls.note_offline('forced_schema')
            else:
                llm_calls.note_offline('schema_unavailable')
        attribute = question_order.next_attribute(config, ask_from, pool)
        asked_attributes.add(attribute)
        attr_display = attribute_display(config, attribute, offline_type if attribute in offline_attrs else None)
        if plot.is_plot_attribute(config, attribute):
            # discovery: the recommender asks what kind of story the user would like;
            # set here, in the prompt, not in item_attributes (its label is part of the dataset config)
            attr_display = fill_phrase(config, plot.premise_terms(config).get('question') or attr_display)
        # Generate contextually aware question using LLM + conversation history
        def _ask(retry, attr_display=attr_display):
            content = P(config, 'attribute_question_prompt', item_type=item_type, attribute=attr_display)
            if retry:       # a different request: the recording and the cache tell the two apart
                content += '\n' + (_load_prompt(config, 'attribute_question_retry') or '')
            from utils.text_cleanup import unwrap_quotes
            return unwrap_quotes(llm_calls.chat(client_chat, 'attribute_question',     # 11-03 D4: only a pair
                model=config['chat_model'],                                            # around the whole line
                messages=to_messages(chat_history) + [{"role": "user", "content": content}],
                temperature=0.7,
                max_tokens=50,
            ).choices[0].message.content or '')

        def _template(attr_display=attr_display):
            _pref_questions = load_prompts(config).get('adaptive_pref_questions', [])
            _tmpl = (_draw(config, 'adaptive_pref_questions', _pref_questions, 'pref_question') if _pref_questions
                     else "What is your preference for {attribute}?")
            return _tmpl.format(attribute=attr_display)
        pooled = phrase_variants.attribute_question(config, attr_display)   # no LLM call
        pooled = fill_phrase(config, pooled) if pooled is not None else None   # 11-02 R1: every pooled line is filled

        def _pool_question(pooled=pooled, _ask=_ask, _template=_template):
            if pooled is not None:
                return pooled
            try:
                return _checked_question(config, _ask, _template,
                                         fallback=phrase_variants.question_pool(config) is not None)
            except Exception as e:
                return llm_calls.fallback('attribute_question', e, _template(), config)
        if attribute_by_openai and ack_question.enabled(config):
            # Q(a) (question_mode llm_ack): written from the dialogue; the line above (drawn first, so
            # the streams stay aligned) is the fallback
            bot_msg = ack_question.question(config, client_chat, chat_history, attr_display, item_type,
                                            _pool_question, backend, after_rejection=_after_rejection(chat_history),
                                            value_answer=value_answered)
        else:
            bot_msg = _pool_question()
        bot_msg = _acknowledged(config, chat_history, bot_msg, client_chat, backend, profile)   # F2; generation option 1.1
        chat_history.append(turn("assistant", bot_msg, "question"))
        write_chat_to_file(tmp_file, name_bot, bot_msg, config, "bot")

        if plot_facets is not None and plot.is_plot_attribute(config, attribute):
            # the plot (discovery): a taste at the level of the theme or premise (utils.plot.premise); when
            # none can be said without giving the target away, "no particular requirement for the story"
            user_msg = _checked_user_line(lambda: _plot_answer(config, client_chat, plot_facets),
                                          negation_values, lambda: '', 'answer', exact_values)
            attr_value = 'plot premise' if user_msg else None
            if user_msg:
                plot_facets.reveal(plot.text_facet_name(config), None)
            else:
                user_msg = _draw(config, 'plot_no_preference_replies', _plot_no_pref_replies, 'plot_no_preference')
        else:
            if attribute in offline_attrs:      # user side: from the target's details (tier 2 batch 3, 2f)
                attr_value = offline_attributes.answer_value(config, client_chat, attribute, item_info,
                                                             target_details, item_type=offline_type)
            else:
                attr_value = extract_attribute_value(config, client_chat, attribute, item_info, target_details)
            # a line that keeps negating a target value becomes '' and so a no-preference reply below. An offline
            # attribute's answer holds no Arabic number (a decade excepted; tier 2 batch 4, E4, the strict rule of
            # the second review C3): checked like an exact value (counted as offline:<attribute>), rewritten once,
            # then no particular requirement
            checks = (list(exact_values) + [(f'offline:{attribute}', DIGITS)] if attribute in offline_attrs
                      else exact_values)
            tries = {'n': 0}

            def _say(attribute=attribute, attr_value=attr_value, tries=tries):
                tries['n'] += 1               # the rewrite of an offline answer asks for no numbers (a new request)
                note = 'Say it without any numbers.' if tries['n'] > 1 and attribute in offline_attrs else None
                item_type = offline_type if attribute in offline_attrs else None
                return _opener_checked(config, lambda opener=None: _value_checked(
                    config, lambda extra: rephrase_attribute_to_natural_language(
                        config, client_chat, attribute, attr_value,
                        note='\n'.join(n for n in (note, extra, opener) if n) or None, item_type=item_type),
                    attribute, attr_value, item_type), chat_history)
            answer = lambda: _checked_user_line(_say, negation_values, lambda: '', 'answer', checks)
            if plot_facets is not None and attr_value and attribute not in item_info.columns:
                # a non-column attribute (tone, setting,...) is read from the whole text: its answer gets
                # the plot checks; one that keeps giving the target away becomes a no-preference reply
                # (discovery: never a "don't remember" reply)
                user_msg = _leak_checked_answer(config, answer, plot_facets)
                if user_msg is None:
                    user_msg, attr_value = '', None
            else:
                user_msg = answer()
        act = "answer"
        if attr_value == 'plot premise':
            pass
        elif user_msg in _plot_no_pref_replies:
            act = "pass"
        elif not user_msg or not attr_value or not target_details:
            user_msg = (_draw(config, 'adaptive_no_preference', _no_pref_replies, 'no_preference')
                        if _no_pref_replies else "I have no preference.")
            act = "pass"
        if attribute in offline_attrs:          # asked, and answered with a value or no particular requirement
            label = attribute if offline_type is None else f"{offline_type}:{attribute}"   # 11-02 R5: by type
            llm_calls.note_offline(('asked', label))
            llm_calls.note_offline(('pass' if act == 'pass' else 'value', label))
            offline_pass_run = offline_pass_run + 1 if act == 'pass' else 0
        else:
            offline_pass_run = 0                # any schema attribute asked (drawn or forced): counted again
        # a pass reply (no preference / does not remember) is kept out of the query, the gate text and the
        # parser (utils.dialogue)
        chat_history.append(turn("user", user_msg, act))
        value_answered = attribute in getattr(item_info, 'columns', ()) and not plot.is_plot_attribute(config, attribute)
        write_chat_to_file(tmp_file, name_user, user_msg, config, "user")
        number_turns += 1
        if user_msg not in (_no_pref_replies or []) and attr_value:
            collected_attributes[attribute] = attr_value
        consecutive += 1

    _note_flow_end(len(asked_attributes), consecutive)
    if exhausted_noted:
        llm_calls.note_flow(('after_exhaustion', recs_after_exhaustion))
    if stopped_by_exhaustion:
        llm_calls.note_stopped_by_exhaustion()

    if not conversation_ended:
        _end_failed(tmp_file, name_bot, name_user, target_title, target_item_id, config=config, client_chat=client_chat, chat_history=chat_history,
                    round_limit=stopped_by_round_limit, attributes_exhausted=stopped_by_exhaustion)
        number_turns += 1

    _save_conversation(chat_folder, user_id, target_item_id, number_turns, shown_recs, succeed, timestamp, tmp_file)
