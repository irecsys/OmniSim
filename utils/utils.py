# @Time  : January, 2023
# @Author: Dr. Yong Zheng
# @Email : yzheng66@illinoistech.edu

"""
utils.utils
################################################
"""

import datetime
import logging
import os
import json
import ast
import re
import random
import threading
import numpy as np
import pandas as pd
import requests as _requests
import yaml
from openai import AzureOpenAI, OpenAI
from utils import llm_calls
from utils.text_cleanup import unwrap_quotes
from utils.llm_calls import ConfigError
from utils.configurator import Config
from dotenv import load_dotenv
from utils.dialogue import to_messages

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Prompt template loader
# ---------------------------------------------------------------------------
_PROMPT_CACHE: dict = {}
_YAML_LOCK = threading.Lock()          # the prompt and phrase caches are filled once, by one thread

def load_prompts(config: Config) -> dict:
    """Load prompt templates from YAML. Cached per file path."""
    prompt_file = config.get('prompts_file', 'configs/prompts/default.yaml')
    if prompt_file not in _PROMPT_CACHE:
        with _YAML_LOCK:
            if prompt_file not in _PROMPT_CACHE:
                with open(prompt_file, encoding='utf-8') as f:
                    _PROMPT_CACHE[prompt_file] = yaml.safe_load(f)
    return _PROMPT_CACHE[prompt_file]


DEFAULT_PHRASE_TEMPLATES = 'configs/prompts/phrase_templates.yaml'
_PHRASE_CACHE: dict = {}


def load_phrases(config, key):
    """One group of the phrase template file (phrase_templates_file, default configs/prompts/phrase_templates.yaml;
    selected by configuration), or None. Cached per file path. config may be None (the default file)."""
    path = (config.get('phrase_templates_file') if config is not None else None) or DEFAULT_PHRASE_TEMPLATES
    if path not in _PHRASE_CACHE:
        with _YAML_LOCK:
            if path not in _PHRASE_CACHE:
                with open(path, encoding='utf-8') as f:
                    _PHRASE_CACHE[path] = yaml.safe_load(f) or {}
    return _PHRASE_CACHE[path].get(key)


def phrase_group(config, key) -> list:
    """The phrases of `key` for the dataset's activity: the group named by `activity` (watch / buy /
    listen / general; general when activity is unset or there is no config). An unknown activity is a
    configuration error (utils.opening.activity). A valid activity without its own group (listen) uses
    the general group; a plain list is used for every activity. [] when the key is missing."""
    from utils.opening import activity
    value = load_phrases(config, key)
    if isinstance(value, dict):
        act = activity(config) if config is not None else 'general'
        value = value.get(act) or value.get('general')
    return list(value) if value else []


def fill_phrase(config, phrase, **values) -> str:
    """A phrase template filled in: {item_noun} (the dataset's item_noun) and the given values ({title},...)."""
    from utils.opening import item_noun
    text = str(phrase).format(item_noun=item_noun(config or {}), **values)
    llm_calls.note_fixed_text(text)       # fixed text: left as it is by the dialogue-line cleanup (11-03 D4)
    return text

def P(config: Config, key: str, **kwargs) -> str:
    """Get a prompt template by key and format with kwargs."""
    tmpl = load_prompts(config).get(key, '')
    if not tmpl:
        raise KeyError(f"Prompt key '{key}' not found in prompts file.")
    if kwargs:
        return tmpl.format(**kwargs)
    return tmpl


# ---------------------------------------------------------------------------
# ThetaEdgeCloud wrapper — mimics the OpenAI client interface
# ---------------------------------------------------------------------------
class _ThetaChoice:
    def __init__(self, content):
        self.message = type("msg", (), {"content": content})()

class _ThetaCompletion:
    def __init__(self, content):
        self.choices = [_ThetaChoice(content)]

class _ThetaCompletions:
    def __init__(self, api_key, model_slug):
        self._key = api_key
        self._slug = model_slug

    def create(self, model, messages, temperature=0.7, max_tokens=500, **kwargs):
        import time as _time
        url = f"https://ondemand.thetaedgecloud.com/infer_request/{self._slug}/completions"
        payload = {"input": {"messages": messages, "max_tokens": max_tokens,
                              "temperature": temperature, "stream": False}}
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self._key}"}
        for attempt in range(6):
            resp = _requests.post(url, headers=headers, json=payload, timeout=120)
            if resp.status_code not in (409, 429, 503):
                break
            llm_calls.note_retry(resp.status_code)   # retries inside one logical call (counted apart)
            wait = 2 ** attempt  # 1, 2, 4, 8, 16, 32 seconds
            _time.sleep(wait)
        resp.raise_for_status()
        data = resp.json()
        # ThetaEdgeCloud returns {"body": {"infer_requests": [{"output": {"message": "..."}}]}}
        content = (data.get("body", {})
                       .get("infer_requests", [{}])[0]
                       .get("output", {})
                       .get("message", ""))
        return _ThetaCompletion(content)

class _ThetaChat:
    def __init__(self, api_key, model_slug):
        self.completions = _ThetaCompletions(api_key, model_slug)

class ThetaEdgeCloudClient:
    """Wrapper that exposes the same interface as the OpenAI client for chat."""
    def __init__(self, api_key, model_slug):
        self.chat = _ThetaChat(api_key, model_slug)

    # Embeddings not supported — return None so callers degrade gracefully
    class _NoEmbeddings:
        class _Inner:
            def create(self, **kwargs):
                return type("r", (), {"data": [type("d", (), {"embedding": None})()]})()
        def __init__(self):
            self.embeddings = self._Inner()
    embeddings = _NoEmbeddings().embeddings


class SentenceTransformerEmbeddingsClient:
    """Local embeddings (embeddings_provider sentence-transformers): utils.local_embeddings.LocalEmbeddingsClient
    (revision, dtype, local files only, weights sha256; the client set HF_HUB_OFFLINE after the
    import, which had no effect). Kept under this name for existing callers."""
    def __new__(cls, config):
        from utils.local_embeddings import LocalEmbeddingsClient
        return LocalEmbeddingsClient(config)


def _truncate_msg(text: str, max_chars: int = 250) -> str:
    """Truncate a message to max_chars, cutting at the last sentence boundary if possible."""
    if not text or len(text) <= max_chars:
        return text
    # Try to cut at last sentence-ending punctuation within limit
    cut = text[:max_chars]
    for punct in reversed(range(len(cut))):
        if cut[punct] in '.!?':
            return cut[:punct + 1]
    # No sentence boundary — hard truncate at last word boundary
    last_space = cut.rfind(' ')
    return (cut[:last_space] + '…') if last_space > 0 else cut


_CLOSERS = '"\'\u201d\u2019)]'                  # closing quotes and brackets kept after a sentence end


def _ensure_complete(text: str) -> str:
    """Return text only if it ends with sentence-final punctuation.
    Otherwise, cut at the last sentence boundary found.
    If no sentence boundary exists, return empty string (caller should discard)."""
    if not text:
        return ""
    # Strip trailing ellipsis (... or unicode …) — they indicate incomplete thoughts
    text = text.rstrip()
    while text.endswith('...'):
        text = text[:-3].rstrip()
    while text.endswith('…'):
        text = text[:-1].rstrip()
    if not text:
        return ""
    # A sentence end keeps the closing quotes or brackets after it (11-03 Cohere confirmation run: the closing quote
    # of a title at the end, similar to "Aliens.", was cut off, and the dialogue-line cleanup then removed the
    # unbalanced opening one)
    if text.rstrip(_CLOSERS)[-1:] in ('.', '!', '?'):
        return text
    # Find last sentence boundary
    for i in reversed(range(len(text))):
        if text[i] in '.!?':
            j = i + 1
            while j < len(text) and text[j] in _CLOSERS:
                j += 1
            return text[:j]
    return ""  # No complete sentence found — discard


def cosine_sim(a, b) -> float:
    """Return raw cosine similarity in [-1, 1].

    S_cos(x, y) = cos(e_x, e_y)
    Use ``normalize_cosine`` to map the result to [0, 1] before combining
    with other scores.
    """
    a, b = np.array(a, dtype=float), np.array(b, dtype=float)
    norm_a, norm_b = np.linalg.norm(a), np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def normalize_cosine(s: float) -> float:
    """Map a raw cosine similarity in [-1, 1] to [0, 1].

    S̃ = (s + 1) / 2
    The retrieval backend's kNN scores are already in this range, so this function
    is only needed when calling ``cosine_sim`` directly (e.g. for user-profile
    comparisons in the hybrid score).
    """
    return (s + 1.0) / 2.0


def normalize_bm25(scores: dict) -> dict:
    """Min-max normalise a dict of BM25 scores to [0, 1].

    S̃_BM25 = (s − s_min) / (s_max − s_min)
    If all scores are equal the function returns 0 for every item.
    """
    if not scores:
        return {}
    lo, hi = min(scores.values()), max(scores.values())
    if hi == lo:
        return {k: 0.0 for k in scores}
    return {k: (v - lo) / (hi - lo) for k, v in scores.items()}


def init_seed(seed):
    """ init random seed for random functions in numpy, etc
        Args:
            seed (int): random seed
    """
    random.seed(seed)
    np.random.seed(seed)


def get_local_time():
    """ Get current time
        Returns:
            str: current time
    """
    cur = datetime.datetime.now()
    cur = cur.strftime('%b-%d-%Y_%H-%M-%S')
    return cur


def ensure_dir(dir_path):
    """ Make sure the directory exists, if it does not exist, create it
        Args:
            dir_path (str): directory path
    """
    if not os.path.exists(dir_path):
        os.makedirs(dir_path)

OPENAI_COMPATIBLE_NO_KEY = "EMPTY"   # openai_compatible without chat_api_key_env: the SDK refuses an empty key
REASONING_FIELDS = ("reasoning_content", "reasoning")
_THINK_BLOCK = re.compile(r"\s*<think>.*?</think>\s*", re.DOTALL)
TURN_THINKING_OFF = ("turn it off with chat_extra_body, e.g. for Qwen: "
                     "chat_extra_body: {chat_template_kwargs: {enable_thinking: false}}")


class ThinkingTruncated(Exception):
    """openai_compatible: the reply opens a <think> block that is never closed (cut off by max_tokens). Raised from
    the client call, so it takes the path of any failed LLM call (fallback content, or the conversation stops)."""


class NoReplyAfterThinking(Exception):
    """openai_compatible: the reply has a closing </think> but no text after it. Handled like ThinkingTruncated."""


class ThinkingNotOff(ValueError):
    """openai_compatible: the startup check found signs of thinking. A configuration error: the run stops."""


def _reasoning_tokens(resp) -> int:
    details = getattr(getattr(resp, "usage", None), "completion_tokens_details", None)
    return getattr(details, "reasoning_tokens", None) or 0


def _thinking_signs(resp) -> list:
    """What in a raw response (before _strip_thinking) shows that the model is thinking."""
    signs = []
    for ch in getattr(resp, "choices", []) or []:
        msg = getattr(ch, "message", None)
        content = getattr(msg, "content", None) or ""
        signs += [f"{tag} in the reply" for tag in ("<think>", "</think>") if tag in content]
        signs += [f"'{f}' field" for f in REASONING_FIELDS if getattr(msg, f, None)]
    if _reasoning_tokens(resp) > 0:
        signs.append(f"usage reasoning_tokens={_reasoning_tokens(resp)}")
    return signs


def _strip_thinking(content: str) -> str:
    """openai_compatible replies: removes a leading, closed <think>…</think> block (also an empty one). A leading
    <think> without </think> raises ThinkingTruncated: the remainder is never returned as the reply. A reply with
    </think> but no <think> (the template opened the block in the prompt) keeps only the text after the last
    </think>, with a WARNING; NoReplyAfterThinking when there is none."""
    m = _THINK_BLOCK.match(content)
    if m:
        return content[m.end():]
    if content.lstrip().startswith("<think>"):
        raise ThinkingTruncated("the reply starts a <think> block that is not closed (thinking cut off by "
                                "max_tokens); " + TURN_THINKING_OFF)
    if "</think>" in content and "<think>" not in content:
        after = content.rsplit("</think>", 1)[1].strip()
        if not after:
            raise NoReplyAfterThinking("the reply has a closing </think> and no text after it; " + TURN_THINKING_OFF)
        logger.warning("openai_compatible: the reply has a closing </think> without <think>; only the text after the "
                       "last </think> is kept; " + TURN_THINKING_OFF)
        return after
    return content


def _wrap_chat_client(client, default_timeout: float = 60.0, extra_body=None, strip_thinking: bool = False,
                      send_seed: bool = True):
    """Inject default request timeout and replace None content with empty string.

    The wrapper supplies a 60-second request timeout when callers omit one and
    normalizes content=None before downstream string processing. SDK defaults
    and caller-supplied timeout values are separate from this wrapper default.

    extra_body (chat_extra_body): merged into every request; a call site's own extra_body keys win.
    strip_thinking (openai_compatible): at the startup check, any sign of thinking (_thinking_signs) raises
    ThinkingNotOff and the run stops. Otherwise <think> blocks are removed (_strip_thinking), and a reasoning field
    or reasoning_tokens > 0 is logged once per client as a WARNING.
    send_seed (chat_send_seed): every request carries a seed — a call site's own on its first request,
    otherwise a new number from the conversation's stream (llm_calls.request_seed), so retries and rewrites are not
    the same request again. False: no request carries one (an endpoint that rejects the parameter).
    """
    original_create = client.chat.completions.create
    warned = set()

    def warn_once(key, text):
        if key not in warned:
            warned.add(key)
            logger.warning(f"openai_compatible: {text}, so the model is thinking; thinking uses up max_tokens. "
                           f"{TURN_THINKING_OFF[0].upper()}{TURN_THINKING_OFF[1:]}. Logged once per client.")

    def safe_create(*args, **kwargs):
        kwargs.setdefault("timeout", default_timeout)
        if send_seed:
            kwargs["seed"] = llm_calls.request_seed(kwargs.get("seed"))
        else:
            kwargs.pop("seed", None)
        if extra_body:
            kwargs["extra_body"] = {**extra_body, **(kwargs.get("extra_body") or {})}
        resp = original_create(*args, **kwargs)
        if strip_thinking:
            signs = _thinking_signs(resp)
            if signs and llm_calls.current_site() == "startup_check":
                raise ThinkingNotOff(f"Config error: thinking is not turned off on the openai_compatible endpoint "
                                     f"(startup check found: {', '.join(signs)}); " + TURN_THINKING_OFF + ".")
            if _reasoning_tokens(resp) > 0:
                warn_once("reasoning_tokens", f"usage reports reasoning_tokens={_reasoning_tokens(resp)}")
        for ch in getattr(resp, "choices", []) or []:
            msg = getattr(ch, "message", None)
            if msg is not None and getattr(msg, "content", None) is None:
                msg.content = ""
            if msg is not None and strip_thinking:
                field = next((f for f in REASONING_FIELDS if getattr(msg, f, None)), None)
                if field:
                    warn_once(field, f"the reply carries a '{field}' field")
                msg.content = _strip_thinking(msg.content)
        return resp

    def create_with_thinking_retry(*args, **kwargs):
        """An unclosed <think> block (or nothing after </think>) is a failed generation: asked once more with the
        same request; a second failure raises, so the call takes its site's error path. Counted per site
        (llm_calls.note_thinking -> run summary 'thinking_retry')."""
        try:
            return safe_create(*args, **kwargs)
        except (ThinkingTruncated, NoReplyAfterThinking) as e:
            if llm_calls.current_site() == "startup_check":
                raise
            logger.warning(f"openai_compatible: {e}; asking once more")
            llm_calls.note_thinking("retried")
        try:
            resp = safe_create(*args, **kwargs)
        except (ThinkingTruncated, NoReplyAfterThinking) as e:
            llm_calls.note_thinking("failed")
            logger.error(f"openai_compatible: {e} (again after one retry)")
            raise
        llm_calls.note_thinking("recovered")
        return resp

    client.chat.completions.create = create_with_thinking_retry if strip_thinking else safe_create
    return client


def _build_chat_client(provider: str, config, api_key: str):
    extra_body = config.get("chat_extra_body")
    send_seed = bool(config.get("chat_send_seed", True))     # not with thetaedgecloud (its own client)
    if provider == "azure":
        return _wrap_chat_client(AzureOpenAI(
            api_version=config["chat_api_version"],
            azure_endpoint=config["chat_endpoint"],
            api_key=api_key,
        ), extra_body=extra_body, send_seed=send_seed)
    elif provider == "azure_foundry":
        azure_key = os.getenv("AZURE_KEY")
        return _wrap_chat_client(OpenAI(
            base_url=config["chat_endpoint"],
            api_key=azure_key,
        ), extra_body=extra_body, send_seed=send_seed)
    elif provider == "openai":
        return _wrap_chat_client(OpenAI(api_key=api_key), extra_body=extra_body, send_seed=send_seed)
    elif provider == "openai_compatible":
        return _wrap_chat_client(OpenAI(
            base_url=config["chat_endpoint"],
            api_key=api_key or OPENAI_COMPATIBLE_NO_KEY,
        ), extra_body=extra_body, send_seed=send_seed, strip_thinking=True)
    elif provider == "thetaedgecloud":
        theta_key = os.getenv("THETA_KEY")
        model_slug_map = {
            "llama3.1-70b": "llama_3_1_70b",
            "llama3.1-8b":  "llama_3_1_8b",
            "meta-llama/meta-llama-3.1-70b-instruct": "llama_3_1_70b",
            "meta-llama/meta-llama-3.1-8b-instruct":  "llama_3_1_8b",
        }
        raw_model = str(config.get("chat_model", "gpt-4o-mini")).lower()
        model_slug = model_slug_map.get(raw_model, raw_model.replace("/", "_").replace("-", "_").replace(".", "_"))
        return ThetaEdgeCloudClient(theta_key, model_slug)
    else:
        raise ValueError(f"Unknown chat provider: {provider}")


def _build_embeddings_client(provider: str, config, api_key: str):
    if provider == "azure":
        return AzureOpenAI(
            api_version=config["embeddings_api_version"],
            azure_endpoint=config["embeddings_endpoint"],
            api_key=api_key,
        )
    elif provider == "openai":
        return OpenAI(api_key=api_key)
    elif provider == "thetaedgecloud":
        theta_key = os.getenv("THETA_KEY")
        return ThetaEdgeCloudClient(theta_key, "")  # returns None gracefully
    elif provider == "sentence-transformers":
        return SentenceTransformerEmbeddingsClient(config)
    else:
        raise ValueError(f"Unknown embeddings provider: {provider}")


def resolve_embeddings_provider(config) -> str:
    """embeddings_provider, defaulting to the chat provider (openai_provider, default "azure", as in system.yaml).
    Shared by the query client below and the local index builder (utils/retrieval/local_index.py)."""
    chat_provider = str(config.get("openai_provider", "azure")).lower()
    return str(config.get("embeddings_provider") or chat_provider).lower()


def check_chat_config(config):
    """Config errors of the chat provider settings, raised before any client is built."""
    provider = str(config.get("openai_provider", "azure")).lower()
    extra_body = config.get("chat_extra_body")
    if extra_body is not None and not isinstance(extra_body, dict):
        raise ConfigError(f"Config error: 'chat_extra_body' must be a mapping of request fields, got {extra_body!r}.")
    if extra_body and provider == "thetaedgecloud":
        raise ConfigError("Config error: 'chat_extra_body' is not supported with openai_provider thetaedgecloud.")
    if provider == "openai_compatible":
        if not config.get("chat_endpoint"):
            raise ConfigError("Config error: openai_provider openai_compatible needs 'chat_endpoint', the base URL of "
                              "the endpoint (ending in /v1/).")
        if not config.get("embeddings_provider"):
            raise ConfigError("Config error: openai_provider openai_compatible has no embeddings client; set "
                              "'embeddings_provider' explicitly (e.g. azure).")


def _openai_compatible_key(config):
    """The key of openai_compatible: the value of the environment variable named by chat_api_key_env (masked in
    logs), or OPENAI_COMPATIBLE_NO_KEY when chat_api_key_env is not set."""
    name = config.get("chat_api_key_env")
    if not name:
        return OPENAI_COMPATIBLE_NO_KEY
    value = os.getenv(str(name))
    if not value:
        raise ConfigError(f"Config error: 'chat_api_key_env' is {name!r}, but the environment variable {name} is not "
                          f"set or is empty (set it in the environment or in .env).")
    llm_calls.register_secret_env(str(name))
    return value


def get_openai_clients(config: Config):
    """
    Build the chat client and the embeddings client from config; returns (client_chat, client_embeddings).
    Chat (openai_provider): openai (OPENAI_KEY), azure (AZURE_KEY; chat_endpoint, chat_api_version),
    azure_foundry (AZURE_KEY; chat_endpoint is the base URL), openai_compatible (chat_endpoint is the base URL;
    key from the environment variable named by chat_api_key_env, none when it is not set) or thetaedgecloud
    (THETA_KEY; chat_model is turned into the Theta model slug). chat_extra_body is merged into every chat
    request (not with thetaedgecloud). Embeddings (embeddings_provider, defaults to openai_provider):
    openai (OPENAI_KEY), azure (AZURE_KEY; embeddings_endpoint, embeddings_api_version),
    sentence-transformers (local model embeddings_model, no key) or thetaedgecloud (returns no vectors).
    Keys are read from the environment or.env. An unknown provider raises ValueError.
    """
    load_dotenv()
    check_chat_config(config)
    api_key = os.getenv("OPENAI_KEY")
    azure_key = os.getenv("AZURE_KEY")

    chat_provider = str(config.get("openai_provider", "azure")).lower()
    # embeddings_provider defaults to chat provider if not set
    embeddings_provider = resolve_embeddings_provider(config)

    if chat_provider == "openai_compatible":
        chat_key = _openai_compatible_key(config)
    else:
        chat_key = azure_key if chat_provider == "azure" else api_key
    emb_key = azure_key if embeddings_provider == "azure" else api_key

    client_chat = _build_chat_client(chat_provider, config, chat_key)
    client_embeddings = _build_embeddings_client(embeddings_provider, config, emb_key)

    return client_chat, client_embeddings

_REPHRASE_FALLBACK = "For the {attribute}, I'd like {value}."   # = phrase_templates.yaml rephrase_attribute_fallback


# rephrase item attributes into natural language
def rephrase_attribute_to_natural_language(config: Config, client_chat, attribute, value, note=None, item_type=None):
    """
    Rephrase the attribute value into human-like natural language.
    Uses the attribute's semantic meaning from item_attributes config to guide generation.
    """
    if not value or str(value).lower() == "nan":
        return "I have no preference."

    # the attribute's name in natural language: its label, or an offline attribute's display name (
    # review 11-01, rule 2: never a column key such as release_year)
    from utils.simulator import attribute_display
    attribute_meaning = attribute_display(config, attribute, item_type)   # 11-02 R5: the type's display name

    if attribute in ("features", "details", "overview"):
        prompt = P(config, 'rephrase_features_prompt', role_user=config['role_user'], value=value)
    else:
        prompt = P(config, 'rephrase_attribute_prompt',
                   role_user=config['role_user'],
                   attribute=attribute_meaning,
                   attribute_meaning=attribute_meaning,
                   value=value)

    phrase = range_user_phrase(config, attribute, value)
    if phrase:                        # (rating_answer_check): the level as the user means it
        prompt = f"{prompt}\n{P(config, 'rephrase_attribute_range_note', value=value, user_phrase=phrase)}"
    if note:                          # e.g. the rewrite of an offline answer: "Say it without any numbers." (E4)
        prompt = f"{prompt}\n{note}"
    try:
        completion = llm_calls.chat(client_chat, 'rephrase_attribute',
            model=config['chat_model'],
            messages=[
                {"role": "system", "content": P(config, 'rephrase_features_system')},
                {"role": "user", "content": prompt}
            ],
            temperature=config.get('temp_rephrase', 0.8),
            max_tokens=60,                    # one sentence (smoke: at most ~18 tokens)
        )
    except Exception as e:
        # 11-04 G1: an HTTP 422 still failing after its retry (D3) -> the value said by a template sentence, so the
        # conversation goes on; any other error when the option is disabled
        if not llm_calls._is_422(getattr(e, 'original', None) or e):
            raise
        llm_calls.note_cleanup('rephrase_attribute_template_fallback', 'rephrase_attribute')
        template = (phrase_group(config, 'rephrase_attribute_fallback') or [_REPHRASE_FALLBACK])[0]
        return llm_calls.fallback('rephrase_attribute', e,
                                  fill_phrase(config, template, attribute=attribute_meaning, value=value), config)

    return unwrap_quotes(completion.choices[0].message.content)   # 11-03 D4: only a pair around the whole line



def target_language_name(config, row):
    """(free_target_language_field, dataset config): the display name (value_names) of the item's value of
    that field — '' when the item has none, None when the key is unset (default generation: the language loop of the free mode, which
    gives spoken_languages, the languages heard in the film, as if it were the film's language)."""
    field = config.get('free_target_language_field')
    if not field:
        return None
    value = row.get(field) if row is not None and hasattr(row, 'get') else None
    if value is None or str(value).strip() in ('', 'nan', 'NaN', 'None'):
        return ''
    return str(((config.get('value_names') or {}).get(field) or {}).get(str(value).strip(), str(value).strip()))


def language_problem(config, row, text):
    """a free-mode reply that names a language (a value_names name of free_target_language_field) other
    than the item's own: that name, else None."""
    named = target_language_name(config, row)
    if not named:
        return None
    names = (config.get('value_names') or {}).get(config['free_target_language_field']) or {}
    said = {str(n).lower() for n in set(names.values())
            if re.search(r'\b' + re.escape(str(n)) + r'\b', text or '', re.I)}
    wrong = sorted(said - {named.lower()})
    return wrong[0] if wrong else None


def history_note_allowed(config):
    """generation option 1.5: whether a found similar liked title may be mentioned now — rec_history_note_ratio (default 1.0: always,
    no draw; below 1 the stream history_note decides) and rec_history_note_max_per_conversation (default ~: no limit).
    A True is counted as one note of this conversation. With the defaults always True (default generation)."""
    ratio = float(config.get('rec_history_note_ratio', 1.0))
    limit = config.get('rec_history_note_max_per_conversation')
    if ratio >= 1.0 and limit is None:
        return True
    state = llm_calls.conversation_state()
    if limit is not None and state.get('history_notes', 0) >= int(limit):
        llm_calls.note_rc2('history_note', 'over_limit')
        return False
    if ratio < 1.0 and llm_calls.rng(config, 'history_note').random() >= ratio:
        llm_calls.note_rc2('history_note', 'not_drawn')
        return False
    state['history_notes'] = state.get('history_notes', 0) + 1
    llm_calls.note_rc2('history_note', 'allowed')
    return True


def history_note_key(config):
    """generation option 1.5: the prompt key of the history note (rec_history_note_varied: the varied wording)."""
    return 'rec_explanation_history_note_v2' if config.get('rec_history_note_varied') else 'rec_explanation_history_note'


def range_user_phrase(config, attribute, value):
    """(rating_answer_check): what a range field's level means for the user (range_user_phrases of the
    dataset config), or None (switch off, no phrase for the field or the level)."""
    if not config.get('rating_answer_check') or value is None:
        return None
    phrases = (config.get('range_user_phrases') or {}).get(attribute) or {}
    return phrases.get(str(value).strip().lower())


def value_check_kind(config, attribute, value):
    """The optional generation check of a rephrased attribute answer (plan 1.8 #72, M5): 'rating' (rating_answer_check; a level with
    a range_direction rule), 'year' (rephrase_value_check; a year field), 'name' (rephrase_value_check; a field of
    value_names, e.g. the original language), else None."""
    if value is None or str(value).strip() == '':
        return None
    rules = (config.get('range_direction') or {}).get(attribute) or {}
    if config.get('rating_answer_check') and str(value).strip().lower() in (rules.get('reversed') or {}):
        return 'rating'
    if config.get('rephrase_value_check'):
        from utils import ranges
        if ranges.is_year(attribute) and attribute in ranges.range_fields(config):
            return 'year'
        if str(value) in ((config.get('value_names') or {}).get(attribute) or {}):
            return 'name'
    return None


def value_problem(config, attribute, value, text):
    """(reason, detail) when a rephrased answer changed the value, else None (plan 1.8 #72, M5):
    rating — the sentence's direction (utils.ranges.rating_direction) is one that turns the level around;
    year — a period it names (utils.ranges.mentioned_years) does not meet the label's range;
    name — it names another value of the field (value_names: "German" for the original language "en")."""
    from utils import ranges
    kind = value_check_kind(config, attribute, value)
    if kind == 'rating':
        rules = config['range_direction'][attribute]
        d = ranges.rating_direction(text, rules)
        if d in (rules['reversed'].get(str(value).strip().lower()) or ()):
            return 'rating_reversed', d
    elif kind == 'year':
        r = ranges.to_range(attribute, value, None, ranges.field_spec(config, attribute))
        if r is None:
            return None
        lo, hi = r[0], r[1]
        for a, b in ranges.mentioned_years(text):
            if (hi is not None and a > hi) or (lo is not None and b < lo):
                return 'year_other', f'{a}-{b}'
    elif kind == 'name':
        names = config['value_names'][attribute]
        right = str(names[str(value)]).lower()
        said = {str(n).lower() for n in set(names.values())
                if re.search(r'\b' + re.escape(str(n)) + r'\b', text or '', re.I)}
        wrong = sorted(said - {right})
        if wrong:
            return 'name_other', wrong[0]
    return None


def value_fallback(config, attribute, value, item_type=None):
    """The rephrase_attribute_fallback template with the value as the user may say it (a code's display name)."""
    from utils.simulator import attribute_display
    shown = ((config.get('value_names') or {}).get(attribute) or {}).get(str(value), value)
    template = (phrase_group(config, 'rephrase_attribute_fallback') or [_REPHRASE_FALLBACK])[0]
    return fill_phrase(config, template, attribute=attribute_display(config, attribute, item_type), value=shown)


# extract attribute value from knowledge base
def extract_attribute_value(config: Config, client_chat, attribute, item_info, details, model=None, item_type=None):
    """
    Try to get attribute value from structured fields,
    otherwise extract from details using GPT.
    model: the extracting model (default chat_model; adaptive's offline attributes use profile_model,
    batch 3, utils.offline_attributes.answer_value).
    """
    # 1. Structured lookup. A range field (a year, a rating) gives the user its label only
    from utils.ranges import range_fields, user_value
    if attribute in range_fields(config):
        row = item_info.iloc[0] if hasattr(item_info, 'iloc') and not item_info.empty else item_info
        label = user_value(attribute, row, config) if row is not None and hasattr(row, 'get') else None
        return str(label) if label else None
    value = None
    if item_info is not None and hasattr(item_info, "empty") and not item_info.empty and attribute in item_info.columns:
        value = item_info.iloc[0].get(attribute)
    elif hasattr(item_info, "get"):
        value = item_info.get(attribute)
    if value is not None and str(value).strip() not in ["", "nan", "NaN", "None"]:
        return str(value).strip()

    # 2. Try to extract from details (if present)
    if details is not None:
        from utils.simulator import attribute_display      # the label, not the column key (11-01, rule 2)
        prompt = P(config, 'extract_attribute_prompt', attribute=attribute_display(config, attribute, item_type),
                   details=details)

        response = llm_calls.chat(client_chat, 'extract_attribute_value',
            model=model or config['chat_model'],
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            timeout=60,
            max_tokens=200,                   # a JSON value, up to a sentence of the item text
        )
        raw = (response.choices[0].message.content or "").strip()
        if not raw:
            return None

        # Step 1: Ensure it's JSON-shaped, fallback otherwise
        if "{" not in raw:
            return None                   # clearly a chatty answer, discard
        from utils.json_reply import first_json
        try:
            parsed, trailing = first_json(raw, '{')    # 11-03 D1: the first JSON object; text after it is ignored
            if trailing:
                llm_calls.note_cleanup('parse_trailing_text', 'extract_attribute_value')
            val = parsed.get("value")
            if val and str(val).strip().lower() not in ["none", "null", "not mentioned", ""]:
                return str(val).strip()
        except Exception:
            # If JSON parsing fails → fallback only if looks like a plain value
            cleaned = raw.split("\n")[0].strip()
            if (
                cleaned.lower() not in ["none", "null", "not mentioned", ""]
                and not cleaned.lower().startswith("sure")
                and not cleaned.lower().startswith("please provide")
            ):
                return cleaned

    return None


# extract appropriate attributes for asking
def extract_attributes_for_asking(config: Config, client_chat, item_type: str, target_category: str, attribute_by_openai=True):
    """
    Attributes the bot may ask about, as a list of attribute keys ("details" is never included).
    Only the askable attributes (askable_attributes, unset: the item_attributes keys)
    are offered and kept; item_attributes still decides the index columns and the parser's fields.
    Static mode (attribute_by_openai=False): the askable keys, in their configured order; no LLM call.
    Adaptive mode: the LLM chooses from the item_attributes listed in its prompt (key: label); its
    proposals that are item_attributes (matched by key or label, ignoring case and '_' / ' ', or through the
    dataset's attribute_synonyms, e.g. "synopsis" -> plot; others, such as a director the
    catalogue does not have, are left out) are kept in the proposed order without duplicates; default_attributes
    (those of them that are askable; all askable attributes when none is) when none is left. A second LLM call
    keeps those that make sense for target_category (if it keeps none, the list is returned unfiltered).
    Attributes are returned as their column keys, so their values can be looked up in the item record.
    Counted in the run summary ('adaptive_attributes').
    """
    def _is_details_attr(key_or_label: str) -> bool:
        return str(key_or_label).strip().lower().replace("_", " ") in {"detail", "details"}

    def _norm_attr(attr: str) -> str:
        return str(attr).strip().lower().replace("_", " ")

    predefined_attrs = config.get('item_attributes', {}) or {}
    predefined_entries = [
        {"key": key, "display": predefined_attrs[key], "source": "yaml"}
        for key in askable_attributes(config)
        if not _is_details_attr(key) and not _is_details_attr(predefined_attrs[key])
    ]

    # Static mode: ask only about configured YAML item_attributes, using column keys.
    if not attribute_by_openai:
        return [entry["key"] for entry in predefined_entries]

    candidate_attributes = []
    if attribute_by_openai:
        # Step 1: get candidate attributes from OpenAI
        # the labels only (11-01, rule 2); a proposal is mapped back by its label or synonym
        attribute_list = "\n".join(f"- {e['display']}" for e in predefined_entries)
        attr_prompt = P(config, 'extract_candidate_attrs_prompt',
                        role_bot=config['role_bot'], item_type=item_type, target_category=target_category,
                        attribute_list=attribute_list)

        response = llm_calls.chat(client_chat, 'extract_candidate_attributes',
            model=config['chat_model'],
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": attr_prompt}
            ],
            temperature=0.5,
            max_tokens=150,                   # a JSON list of 5-10 names (smoke: at most ~73 tokens)
        )

        raw_output = response.choices[0].message.content
        candidate_attributes = parse_attribute_list_from_json(raw_output)   # none: default_attributes below

    # Adaptive mode: keep only the proposed attributes that are YAML item_attributes, as their
    # keys so downstream structured lookup works; default_attributes when none is left.
    yaml_by_norm = {}
    for entry in predefined_entries:
        yaml_by_norm.setdefault(_norm_attr(entry["key"]), entry)
        yaml_by_norm.setdefault(_norm_attr(entry["display"]), entry)
    entry_by_key = {entry["key"]: entry for entry in predefined_entries}
    for phrase, key in attribute_synonyms(config).items():      # after keys and labels: they win on a clash
        if key in entry_by_key:
            yaml_by_norm.setdefault(_norm_attr(phrase), entry_by_key[key])

    def _yaml_entries(attrs):
        out, keys, dropped = [], set(), []
        for attr in attrs:
            if not isinstance(attr, str) or _is_details_attr(attr):
                continue
            entry = yaml_by_norm.get(_norm_attr(attr))
            if entry is None:
                dropped.append(attr.strip())
            elif entry["key"] not in keys:
                keys.add(entry["key"])
                out.append(entry)
        return out, dropped

    entries, dropped = _yaml_entries(candidate_attributes)
    llm_calls.note_adaptive_attributes(len(candidate_attributes), len(entries), dropped, not entries)
    if not entries:         # default_attributes, only those that are askable; all askable ones when none is
        entries, _ = _yaml_entries([a for a in config.get('default_attributes') or [] if a in entry_by_key])
        if not entries:
            entries = list(predefined_entries)

    final_attributes = [entry["key"] for entry in entries]
    if entries:
        display_to_key = {_norm_attr(entry["display"]): entry["key"] for entry in entries}
        key_norms = {_norm_attr(entry["key"]): entry["key"] for entry in entries}
        displays = [entry["display"] for entry in entries]

        # Step 3: filter out attributes that don't make sense for this category
        filter_prompt = P(config, 'filter_attrs_prompt',
                          role_bot=config['role_bot'], item_type=item_type,
                          target_category=target_category, final_attributes=displays)
        response = llm_calls.chat(client_chat, 'filter_attributes',
            model=config['chat_model'],
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": filter_prompt}
            ],
            temperature=0,
            max_tokens=250,                   # a JSON list (smoke: at most ~139 tokens)
        )
        raw_filtered = response.choices[0].message.content
        filtered_attributes = parse_attribute_list_from_json(raw_filtered)

        mapped = []
        mapped_seen = set()
        for attr in filtered_attributes:
            norm_attr = _norm_attr(attr)
            key = display_to_key.get(norm_attr) or key_norms.get(norm_attr)
            if key and not _is_details_attr(key) and _norm_attr(key) not in mapped_seen:
                mapped.append(key)
                mapped_seen.add(_norm_attr(key))
        if mapped:
            final_attributes = mapped

    return final_attributes

def askable_attributes(config) -> list:
    """The attributes the recommender may ask about (static and adaptive): askable_attributes, or the keys of
    item_attributes when it is unset. Only asking: item_attributes still decides the
    stored index columns and the fields the parser may constrain."""
    keys = list(config.get('item_attributes') or {})
    value = config.get('askable_attributes')
    return keys if value is None else [k for k in value]


def check_askable_attributes(config):
    """At the start of a run: askable_attributes must be a list of item_attributes keys."""
    value = config.get('askable_attributes')
    if value is None:
        return
    keys = set(config.get('item_attributes') or {})
    if not isinstance(value, (list, tuple)) or not value or not all(isinstance(k, str) for k in value):
        raise ConfigError(f"Config error: 'askable_attributes' must be a non-empty list of item_attributes keys, got "
                          f"{value!r}. Please reconfigure.")
    unknown = sorted({k for k in value if k not in keys})
    if unknown or len(set(value)) != len(value):
        raise ConfigError(f"Config error: 'askable_attributes' has {unknown or 'repeated keys'}; it must list "
                          f"item_attributes keys, each once. Please reconfigure.")


def attribute_synonyms(config) -> dict:
    """The dataset's attribute_synonyms ({phrase: item_attributes key}), {} when unset."""
    return dict(config.get('attribute_synonyms') or {})


def check_attribute_synonyms(config):
    """At the start of a run: attribute_synonyms must map phrases to keys of item_attributes."""
    value = config.get('attribute_synonyms')
    if value is None:
        return
    if not isinstance(value, dict):
        raise ConfigError(f"Config error: 'attribute_synonyms' must be a mapping (phrase: item_attributes key), "
                          f"got {value!r}. Please reconfigure.")
    keys = set(config.get('item_attributes') or {})
    unknown = sorted({str(k) for k in value.values() if k not in keys})
    if unknown:
        raise ConfigError(f"Config error: 'attribute_synonyms' maps to {unknown}, which are not item_attributes keys. "
                          f"Please reconfigure.")


def parse_attribute_list_from_json(raw_content):
    """
    Try to parse GPT output into a Python list of strings.
    Handles JSON, Python literal lists, and fenced code blocks.
    """
    if not raw_content:
        return []

    text = raw_content.strip()

    # 1. Remove markdown fences if present
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\n?", "", text)  # remove leading ```json or ```python
        text = re.sub(r"\n?```$", "", text)           # remove trailing ```
        text = text.strip()

    # 2. Try JSON parsing (11-03 D1: else the first JSON list of the reply, text after it ignored)
    try:
        return json.loads(text)
    except Exception:
        pass
    from utils.json_reply import first_json
    try:
        value, trailing = first_json(text, '[')
        if trailing:
            llm_calls.note_cleanup('parse_trailing_text', llm_calls.current_site() or 'attribute_list')
        return value
    except Exception:
        pass

    # 3. Try Python literal parsing
    try:
        return ast.literal_eval(text)
    except Exception:
        pass

    # 4. Fallback: split by commas or newlines
    return [x.strip("-• \n") for x in re.split(r"[,;\n]", text) if x.strip()]


def search_items_by_embedding(config, backend, embedding_vector, top_k,
                              user_long_embedding=None, user_short_embedding=None,
                              excluded_ids=None, query_text=None,
                              year_range=None, exclude_genres=None,
                              require_any_genre=None, reference_embeddings=None, attribute_filters=None,
                              numeric_ranges=None, gate=None, require_genre_groups=None, return_pool=False):
    """Retrieve and rank candidate items with the local index: hybrid BM25 + cosine base score,
    optionally blended with the user's short/long-term preference vectors
    (utils.retrieval.local_search.search_items_local; `backend` is a LocalBackend).
    attribute_filters: hard constraints on fields other than release_year and the category field; passed
    only when there are some, so the call is unchanged for the verification replays. numeric_ranges:
    hard ranges on other numeric fields (a filter only; the score is unchanged), passed the same way.
    require_genre_groups : one group of genres per hard genre constraint, each group met; passed the
    same way. return_pool (optional generation rec_requirements_rerank): the whole candidate pool instead of the first top_k; passed
    the same way."""
    kwargs = dict(user_long_embedding=user_long_embedding, user_short_embedding=user_short_embedding,
                  excluded_ids=excluded_ids, query_text=query_text,
                  year_range=year_range, exclude_genres=exclude_genres,
                  require_any_genre=require_any_genre, reference_embeddings=reference_embeddings)
    if attribute_filters:
        kwargs['attribute_filters'] = attribute_filters
    if numeric_ranges:
        kwargs['numeric_ranges'] = numeric_ranges
    if require_genre_groups:                   # (hard_genre_semantics each), passed the same way
        kwargs['require_genre_groups'] = require_genre_groups
    if return_pool:                            # requirement reranking (11-13), passed only when set
        kwargs['return_pool'] = True
    if gate is not None:                       # the gate's threshold in, its signal and outcome out
        kwargs['gate'] = gate
    from utils.retrieval import local_search   # lazy: local_search imports this module
    return local_search.search_items_local(config, backend, embedding_vector, top_k, **kwargs)

# Fallback text where an LLM-generated line is a whole bot turn: domain-neutral and
# not misleading (the phrase pools are grouped by activity since ).
NEUTRAL_GREETING = "Hi! What are you looking for today?"
NEUTRAL_CLOSING = "Great, glad we found a good one for you."


CHIT_CHAT_CONTEXTS = ('category_react', 'pre_recommendation', 'follow_up', 'transition')


def generate_chit_chat(config: Config, client_chat, speaker: str, user_profile: dict = None, context: str = "pre_recommendation", context_data: dict = None, chat_history: list = None) -> str:
    """
    Generate a context-aware chit-chat phrase for the bot.
    context options (the greeting and closing contexts are gone — the opening is utils.opening, the closings
    generate_bot_closing_success / _failed):
      - "category_react": natural reaction to the category the user named
      - "pre_recommendation": light transition before showing recommendations (first attempt)
      - "follow_up": after user rejected previous recommendations, encourage and keep going
      - "transition": between conversation rounds
    context_data: optional dict with extra info (e.g. {"category": "Animation"})
    If user_profile is provided, the bot personalizes based on user demographic/preferences.
    """
    user_context = ""
    if speaker == "bot":
        from utils.profiles import profile_view
        user_context, _ = profile_view(user_profile, 'bot_chitchat', 'bot', config)

    context_data = context_data or {}
    role = config['role_bot']

    if speaker == "bot":
        if context not in CHIT_CHAT_CONTEXTS:
            raise ValueError(f"unknown chit-chat context {context!r} (one of {', '.join(CHIT_CHAT_CONTEXTS)})")
        if context == "category_react":
            category = context_data.get("category", "")
            prompt = P(config, 'chitchat_category_react', role=role, user_context=user_context, category=category)
        elif context == "pre_recommendation":
            from utils.rec_line import pilot2
            # after the second pilot: with R3 and one recommendation, examples that speak of one item
            single = config.get('rec_wording_check') and int(config.get('rec_top_n', 1)) == 1 and pilot2(config)
            prompt = P(config, 'chitchat_pre_recommendation_single' if single else 'chitchat_pre_recommendation',
                       role=role, user_context=user_context)
        elif context == "follow_up":
            prompt = P(config, 'chitchat_follow_up', role=role, user_context=user_context)
        else:  # transition
            prompt = P(config, 'chitchat_transition', role=role, user_context=user_context)
    else:
        prompt = P(config, 'chitchat_user', role_user=config['role_user'])

    system_msg = {
        "role": "system",
        "content": P(config, 'chitchat_system', role_bot=config['role_bot']),
    }
    instruction_msg = {"role": "user", "content": prompt}
    if chat_history:
        messages = [system_msg] + to_messages(chat_history[-6:]) + [instruction_msg]
    else:
        messages = [system_msg, instruction_msg]

    try:
        response = llm_calls.chat(client_chat, 'generate_chit_chat',
            model=config['chat_model'],
            messages=messages,
            temperature=config.get('temp_chitchat', 1.2),
            max_tokens=60
        )
        return _ensure_complete(response.choices[0].message.content.strip())
    except Exception as e:
        # chit-chat is a prefix: no text (the caller writes its own turn)
        return llm_calls.fallback('generate_chit_chat', e, "", config)


def generate_rejection_explanation(config: Config, client_chat, target_item_row, recommended_items: list, previous_rejections: list = None, chat_history: list = None, user_profile: dict = None, same_title: bool = False,
                                   note: str = None) -> str:
    """
    Generate a natural rejection explanation when the user rejects recommendations.
    Compares target item attributes with recommended items to explain the mismatch.
    previous_rejections: list of prior rejection strings to avoid contradictions.
    Called with probability rejection_explanation_ratio.
    the target's description (col_details) is no longer given — only attribute-level facts — so the user
    cannot reveal unique details of the target; the user's profile is given as a labelled background paragraph
    (utils.profiles.profile_view, stage user_rejection) so the reason sounds like this user: since 11-03 R6 only the
    parts that overlap with the target (and the liked titles), no preference summary.
    same_title: a shown item has the target's title but is another item (success is by item id): the prompt says so
    (rejection_same_title_note), so the user says it does not suit them instead of taking or describing it.
    note: a line added to the request (11-02 R2: rejection_repeat_retry, when the reason repeated an earlier one).
    """
    # Build target item attribute summary — include core fields + item_attributes
    # NOTE: title is intentionally excluded so the user never mentions the item name
    target_props = {}
    from utils.ranges import mask_exact
    for col_key, label in [(config['col_category'], 'category')]:
        val = mask_exact(target_item_row.get(col_key), target_item_row, config)   # tier 2 batch 4 (#51)
        if val is not None and str(val).strip() not in ['', 'nan', 'NaN', 'None']:
            target_props[label] = str(val)[:100]
    from utils.ranges import user_value
    for attr_key, attr_label in config['item_attributes'].items():
        val = user_value(attr_key, target_item_row, config)    # a year or rating only as its label
        if val is not None and str(val).strip() not in ['', 'nan', 'NaN', 'None']:
            target_props[attr_label] = str(val)[:60]

    # Build recommended items summary with key attributes (not just titles)
    attr_labels = config.get('item_attributes', {})  # key -> label
    rec_summaries = []
    for r in recommended_items:
        parts = [r.get(config['col_title'], str(r.get(config['col_itemid'], '')))]
        cat = r.get(config['col_category'])
        if cat:
            parts.append(f"category: {cat}")
        for attr_key, attr_label in attr_labels.items():
            val = r.get(attr_key)
            if val and str(val).strip() not in ['', 'nan', 'NaN', 'None']:
                parts.append(f"{attr_label}: {val}")
                break  # include only the first available attribute to keep prompt short
        rec_summaries.append(" | ".join(parts))

    # Include prior rejections to prevent contradictions
    prior_context = ""
    if previous_rejections:
        prior_lines = "\n".join(f"- {r}" for r in previous_rejections[-3:])
        prior_context = f"\nYou have already said the following — do NOT contradict these:\n{prior_lines}\n"

    prompt = P(config, 'rejection_prompt',
               role_user=config['role_user'], target_props=target_props,
               rec_summaries=rec_summaries, prior_context=prior_context)
    if same_title:
        prompt = f"{prompt}\n{P(config, 'rejection_same_title_note')}"
    if note:            # 11-02 R2: the rewrite of a reason that repeated an earlier one (rejection_repeat_retry)
        prompt = f"{prompt}\n{note}"
    from utils.profiles import profile_view
    background, _ = profile_view(user_profile, 'user_rejection', 'user', config, target=target_item_row)
    if background:
        prompt = f"{prompt}\n\n{background}"

    system_msg = {"role": "system", "content": P(config, 'rejection_system', role_user=config['role_user'])}
    instruction_msg = {"role": "user", "content": prompt}
    if chat_history:
        messages = [system_msg] + to_messages(chat_history[-6:]) + [instruction_msg]
    else:
        messages = [system_msg, instruction_msg]

    try:
        response = llm_calls.chat(client_chat, 'generate_rejection_explanation',
            model=config['chat_model'],
            messages=messages,
            temperature=config.get('temp_rejection', 0.7),
            max_tokens=80
        )
        return _ensure_complete(response.choices[0].message.content.strip())
    except Exception as e:
        return llm_calls.fallback('generate_rejection_explanation', e, "None of these match what I'm looking for.", config)


def item_facts(config, r):
    """The "label: value" parts of item_summary after the title (after the second pilot: the list of facts
    of rec_line_prompt_r1)."""
    parts = []
    cat = r.get(config['col_category'])
    if cat:
        parts.append(f"category: {cat}")
    # (11-02): every item attribute that has a value (the recommender may say
    # the exact year), each cut by _truncate_msg; the category column is given once (it was given twice when the
    # first attribute was empty, and only the first attribute with a value was given)
    for attr_key, attr_label in config.get('item_attributes', {}).items():
        if attr_key == config['col_category']:
            continue
        val = r.get(attr_key)
        if val is not None and str(val).strip() not in ['', 'nan', 'NaN', 'None']:
            parts.append(f"{attr_label}: {_truncate_msg(str(val).strip())}")
    return parts


def item_summary(config, r):
    """One recommended item as the recommender's prompts give it: "title | category:... | label: value |..."."""
    return " | ".join([r.get(config['col_title'], str(r.get(config['col_itemid'], '')))] + item_facts(config, r))


def generate_recommendation_explanation(config: Config, client_chat, recommended_items: list, chat_history: list = None, user_profile: dict = None, backend=None, note=None) -> str:
    """
    Generate a brief explanation of WHY the bot is recommending these items,
    connecting them to the user's stated preferences from the conversation.
    Called with probability rec_explanation_ratio.
    only when the (first) item is verified to be similar to one the user liked (utils.profiles.
    similar_liked_item: a shared category and cosine >= history_similarity_threshold) and bot_profile_access is not
    none, the prompt allows a few words "similar to <that title>, from the user's viewing history".
    """
    rec_summaries = [item_summary(config, r) for r in recommended_items]

    items_str = "; ".join(rec_summaries)
    role_bot = config.get('role_bot', 'recommender')

    prompt = P(config, 'rec_explanation_prompt', role_bot=role_bot, items_str=items_str)
    from utils.profiles import check_bot_profile_access, note_use, similar_liked_item
    similar = None
    if user_profile and recommended_items and check_bot_profile_access(config) != 'none':
        similar = similar_liked_item(user_profile, recommended_items[0].get(config['col_itemid']), backend, config)
    if similar and not history_note_allowed(config):     # Option 1.5 (defaults: always, as default generation)
        similar = None
    if similar:
        prompt = f"{prompt}\n{P(config, history_note_key(config), title=similar[0])}"
    if note:                          # Option 1.3 (rec_reason_requirements): the user's requirements, met or not
        prompt = f"{prompt}\n{note}"
    note_use(user_profile, 'bot_rec_explanation', 'bot', ['similar_liked_title'] if similar else [])

    system_msg = {"role": "system", "content": P(config, 'rec_explanation_system', role_bot=role_bot)}
    instruction_msg = {"role": "user", "content": prompt}
    if chat_history:
        messages = [system_msg] + to_messages(chat_history[-6:]) + [instruction_msg]
    else:
        messages = [system_msg, instruction_msg]

    try:
        response = llm_calls.chat(client_chat, 'generate_recommendation_explanation',
            model=config['chat_model'],
            messages=messages,
            temperature=config.get('temp_rec_explain', 0.7),
            max_tokens=60
        )
        return _ensure_complete(response.choices[0].message.content.strip())
    except Exception as e:
        return llm_calls.fallback('generate_recommendation_explanation', e, "", config)


def generate_user_acceptance(config: Config, client_chat, target_title: str, chat_history: list = None) -> str:
    """Return a short, natural user acceptance phrase (phrase templates user_acceptance_single when one item is
    shown, some naming the title; user_acceptance_multi, naming it, when several are; by activity)."""
    rec_top_n = int(config.get('rec_top_n', 1))
    key = 'user_acceptance_single' if rec_top_n == 1 else 'user_acceptance_multi'
    from utils import user_variants
    pool = user_variants.pool(config, key, phrase_group(config, key) or ['Yes, "{title}" sounds good.'])   # Option 1.9
    return fill_phrase(config, llm_calls.draw_template(config, key, pool, 'acceptance')[1], title=target_title)


def generate_bot_closing_failed(config: Config, client_chat, chat_history: list = None) -> str:
    """Generate a natural bot closing message when max attempts are exhausted."""
    role_bot = config.get('role_bot', 'recommender')
    prompt = P(config, 'bot_closing_failed_prompt', role_bot=role_bot)
    messages = [{"role": "user", "content": prompt}]
    if chat_history:
        messages = to_messages(chat_history[-4:]) + messages
    try:
        response = llm_calls.chat(client_chat, 'generate_bot_closing_failed',
            model=config['chat_model'],
            messages=messages,
            temperature=config.get('temp_chitchat', 1.2),
            max_tokens=60,
        )
        return _ensure_complete(unwrap_quotes(response.choices[0].message.content))
    except Exception as e:
        return llm_calls.fallback('generate_bot_closing_failed', e, "Didn't get there today — come back and we'll try again.", config)


def closing_success_template(title: str) -> str:
    """The success closing when the generated one is unusable (failed call, no title, another title): names the
    accepted item, no film words."""
    return f'Great, glad we found "{title}".'


def generate_bot_closing_success(config: Config, client_chat, title: str, user_profile: dict = None,
                                 chat_history: list = None) -> str:
    """The bot's send-off after the user accepted `title`: it must name the accepted item. The
    profile background follows bot_profile_access (utils.profiles.profile_view, stage bot_closing_success). Returns
    the generated sentence, or closing_success_template(title) when the call fails; the caller checks that the
    sentence names the item and no other title."""
    from utils.profiles import profile_view
    background, _ = profile_view(user_profile, 'bot_closing_success', 'bot', config)
    if config.get('acceptance_reaction'):     # Option 1.1: plain, tied to what the user asked for
        from utils.rec_line import used_lines
        prompt = P(config, 'chitchat_closing_item_v2', role=config['role_bot'], title=title, user_context=background,
                   used_lines='; '.join(used_lines(chat_history)) or '-')
    else:
        prompt = P(config, 'chitchat_closing_item', role=config['role_bot'], title=title, user_context=background)
    messages = [{"role": "system", "content": P(config, 'chitchat_system', role_bot=config['role_bot'])}]
    messages += (to_messages(chat_history[-6:]) if chat_history else []) + [{"role": "user", "content": prompt}]
    try:
        response = llm_calls.chat(client_chat, 'generate_bot_closing_success',
            model=config['chat_model'],
            messages=messages,
            temperature=config.get('temp_chitchat', 1.2),
            max_tokens=60,
        )
        return _ensure_complete(unwrap_quotes(response.choices[0].message.content))
    except Exception as e:
        return llm_calls.fallback('generate_bot_closing_success', e, closing_success_template(title), config)


def rephrase_phrase(config: Config, client_chat, phrase: str, fallback_text: str = None, seed: int = None,
                    site: str = 'rephrase_phrase') -> str:
    """Use LLM to rephrase a template phrase so it sounds unique every time.

    If the call fails, `fallback_text` is used when given (greetings: the templates use film words),
    otherwise the template phrase itself. `seed` (the opening question, utils.opening) is passed to the API.
    `site`: the call site counted (default rephrase_phrase)."""
    extra = {'seed': seed} if seed is not None else {}
    prompt = (
        f"Rephrase the following sentence in a natural, conversational way. "
        f"Rules: exactly 1 short sentence, max 12 words, same meaning, different wording. "
        f"Do NOT add examples, titles, names, extra questions, or new content. "
        f"Return only the rephrased sentence, nothing else.\n\nOriginal: {phrase}"
    )
    try:
        response = llm_calls.chat(client_chat, site,
            model=config['chat_model'],
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7,
            max_tokens=30,
            **extra,
        )
        result = unwrap_quotes(response.choices[0].message.content)
        return result if result else phrase
    except Exception as e:
        return llm_calls.fallback(site, e, phrase if fallback_text is None else fallback_text, config)


def generate_user_responses_free_mode(config: Config, client_chat, item_row, user_profile: dict = None, chat_history: list = None):
    """
    Generate a realistic user response for free-mode simulation.
    The user always provides more descriptive details about the item they want —
    never answers questions about specific attributes.

    Returns:
        user_msg: str, simulated user message.
    """
    user_msg = ""

    # User profile background (utils.profiles.profile_view): tone, and only the liking that overlaps the target
    from utils.profiles import profile_view
    profile_context, _ = profile_view(user_profile, 'user_answer', 'user', config, target=item_row)

    # Build target item context so LLM stays consistent with what the user is looking for
    col_category = config.get('col_category', 'category')
    target_category = str(item_row.get(col_category, '')) if col_category and col_category in item_row.index else ''
    target_context = ""
    if target_category:
        target_context += f"The user is specifically looking for: {target_category}. "
    named = target_language_name(config, item_row)   # the item's own language (free_target_language_field)
    keys = ['release_year', 'spoken_languages', 'original_language'] if named is None else ['release_year']
    for key in keys:
        if key in item_row.index:
            val = item_row.get(key)
            if val and str(val).strip() not in ['', 'nan', 'NaN', 'None']:
                if key == 'release_year':
                    from utils.ranges import user_value
                    label = user_value('release_year', item_row, config)   # not the exact year
                    if label:
                        target_context += f"The item is from the {label}. "
                elif key in ('spoken_languages', 'original_language'):
                    target_context += f"Language: {val}. "
                    break

    if named:
        target_context += f"Original language of the item: {named}. "
    system_content = P(config, 'free_user_system',
                       role_user=config['role_user'], role_bot=config['role_bot'],
                       profile_context=profile_context, target_context=target_context)

    def _build_messages(prompt):
        system_msg = {"role": "system", "content": system_content}
        instruction_msg = {"role": "user", "content": prompt}
        if chat_history:
            return [system_msg] + to_messages(chat_history[-6:]) + [instruction_msg]
        return [system_msg, instruction_msg]

    # Short but still informative free-mode reply.
    if llm_calls.rng(config, 'short_reply').random() < config.get('short_reply_ratio', 0.2):
        short_prompts = load_prompts(config).get('free_user_short_prompts', [])
        try:
            response = llm_calls.chat(client_chat, 'free_user_short_reply',
                model=config['chat_model'],
                messages=_build_messages(llm_calls.draw_template(config, 'free_user_short_prompts', short_prompts,
                                                                    'short_prompt')[1]),
                temperature=config.get('temp_free_user', 0.7),
                max_tokens=15,
            )
            short_reply = unwrap_quotes(response.choices[0].message.content)
            if short_reply and len(short_reply.split()) <= 8:
                return short_reply
        except Exception as e:
            llm_calls.fallback('free_user_short_reply', e, None, config)   # go on with the detailed reply

    # Primary: use item details field to generate a descriptive user response
    details_col = config.get('col_details', 'details')
    if details_col in item_row.index and pd.notna(item_row[details_col]) and str(item_row[details_col]).strip() != "":
        target_details = str(item_row[details_col])
        prompt = P(config, 'free_user_details_prompt', target_details=target_details[:300])
        try:
            response = llm_calls.chat(client_chat, 'free_user_details_reply',
                model=config['chat_model'],
                messages=_build_messages(prompt),
                temperature=config.get('temp_free_user', 0.7),
                max_tokens=int(config.get('max_tokens_free_user_details') or 80),
            )
            user_msg = _truncate_msg(response.choices[0].message.content.strip())
        except Exception as e:
            # Reveal a controlled facet instead of exposing the full target description.
            # Empty → the neutral free_user_fallback_prompts below.
            user_msg = llm_calls.fallback('free_user_details_reply', e, "", config)

    # Fallback: generic open-ended description request
    if not user_msg:
        fallback_prompts = load_prompts(config).get('free_user_fallback_prompts', [
            "I'm not sure how to describe it exactly — something that just feels right.",
        ])
        user_msg = llm_calls.draw_template(config, 'free_user_fallback_prompts', fallback_prompts, 'free_fallback')[1]

    user_msg = user_msg.replace('"', '')
    return user_msg


def generate_user_responses_free_facets(config: Config, client_chat, item_row, facets, user_profile: dict = None,
                                        chat_history: list = None):
    """Free mode with plot_mode: fragment (utils.plot): the user's answer reveals at most one new facet, the one
    facets.current drawn for this turn. plot: the user's taste at the level of the theme or premise (plot.premise;
    discovery; fragment paraphrasing is reserved for the known-item scenario); when it gives the target away
    twice the next unused facet replaces it. category / era / language: the system prompt
    holds what the user already said and this one new thing. No facet left: the user restates what was said, once
    per conversation; afterwards a line of the pool free_user_nothing_more (11-02 P3)."""
    from utils import plot
    from utils.profiles import profile_view
    profile_context, _ = profile_view(user_profile, 'user_answer', 'user', config, target=item_row)
    facet = facets.current
    if plot.is_text_facet(facet):                    # plot / description
        line = plot.premise(config, client_chat, facets)
        if line:
            facets.reveal(facet, None)
            return line.replace('"', '')
        facet = facets.switch()
    new_text = facets.facet_text(facet) if facet else None
    system_content = P(config, 'free_user_system',
                       role_user=config['role_user'], role_bot=config['role_bot'],
                       profile_context=profile_context, target_context=facets.context(new_text))

    def _build_messages(prompt):
        msgs = [{"role": "system", "content": system_content}]
        return msgs + (to_messages(chat_history[-6:]) if chat_history else []) + [{"role": "user", "content": prompt}]

    noun = facets.noun
    user_msg = ""
    if facet and llm_calls.rng(config, 'short_reply').random() < config.get('short_reply_ratio', 0.2):
        short_prompts = load_prompts(config).get('free_user_short_prompts', [])
        try:
            response = llm_calls.chat(client_chat, 'free_user_short_reply',
                model=config['chat_model'],
                messages=_build_messages(llm_calls.draw_template(config, 'free_user_short_prompts', short_prompts,
                                                                    'short_prompt')[1]),
                temperature=config.get('temp_free_user', 0.7),
                max_tokens=15,
            )
            short_reply = unwrap_quotes(response.choices[0].message.content)
            if short_reply and len(short_reply.split()) <= 8:
                facets.reveal(facet, new_text)
                return short_reply
        except Exception as e:
            llm_calls.fallback('free_user_short_reply', e, None, config)   # go on with the detailed reply
    if not facet:
        # every facet has been said. The first time in a conversation the user
        # restates what they asked for (free_user_restate_prompt, the chat model); afterwards a line of the variant
        # pool free_user_nothing_more ("That's pretty much everything."; no call, not repeated within the
        # conversation). Without the pool the user restates every time, when the option is disabled (counted as missing).
        from utils import phrase_variants
        if facets.restated:
            drawn = phrase_variants.draw(config, ['free_user_nothing_more'], 'nothing_more')
            if drawn is not None:
                llm_calls.note_facet('nothing_more_drawn')
                facets.nothing_more = True     # 11-02 R3: the recommender asks no more in this conversation
                return fill_phrase(config, drawn[0]).replace('"', '')
        facets.restated = True
        llm_calls.note_facet('restate_llm')
    prompt = (P(config, 'free_user_facet_prompt', item_noun=noun, facet_text=new_text) if facet
              else P(config, 'free_user_restate_prompt', item_noun=noun))
    try:
        response = llm_calls.chat(client_chat, 'free_user_details_reply',
            model=config['chat_model'],
            messages=_build_messages(prompt),
            temperature=config.get('temp_free_user', 0.7),
            max_tokens=int(config.get('max_tokens_free_user_details') or 80),
        )
        user_msg = _truncate_msg(response.choices[0].message.content.strip())
    except Exception as e:
        user_msg = llm_calls.fallback('free_user_details_reply', e, "", config)
    if user_msg and facet:
        facets.reveal(facet, new_text)
    if not user_msg:
        user_msg = llm_calls.draw_template(config, 'free_user_fallback_prompts', load_prompts(config).get(
            'free_user_fallback_prompts') or ["I'm not sure how to describe it exactly — something that just feels "
                                               "right."], 'free_fallback')[1]
    return user_msg.replace('"', '')


def build_embedding_texts(df, embedding_fields: list) -> list:
    """Concatenate embedding_fields into one string per row, skipping missing columns."""
    available = [f for f in embedding_fields if f in df.columns]
    return df[available].fillna("").astype(str).agg(" ".join, axis=1).tolist()


