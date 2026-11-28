"""
Recording and replay of LLM / embedding calls. Every chat and embedding call goes through
llm_calls._invoke; with llm_record_file set its request and response are written to a JSONL file, with
llm_replay_file set the response is read from one instead of calling the provider (no client is built).

Key of a call: (scope, sha256 of the request, n)
  scope    the conversation's identity key (llm_calls.identity_key: user, item, mode, repeat), or 'run' for the
           calls outside a conversation (startup check, profile descriptions) and for the calls of a cache shared
           by the run's conversations (RUN_SCOPE_SITES: the tier-2 opening category, asked once per item by
           whichever conversation needs it first; its request holds only the item text)
  request  the call's keyword arguments as sent to the client wrapper (model, messages / input, temperature,
           max_tokens, a call site's own seed, role,...; not the timeout), as canonical JSON. The seed the
           wrapper adds (chat_send_seed) is not part of it: it comes from the conversation's stream anyway
  n        the n-th call with this scope and request (a rewrite after a failed check repeats a request)
What is recorded is what the client returned to llm_calls: for openai_compatible the reply after the wrapper's
<think> handling (a retry inside the wrapper is not replayed as a call of its own, so the run summary's
thinking_retry counts only appear in the recording run). An exception is recorded by its type name and message
and replayed as ReplayedError (still an LLM error for the conversation's error path).

Replay is strict: a call whose key is not in the file raises MissingRecording, never calls a provider.
The file holds prompts and replies (catalogue text); it is an output of a run, not part of the repository.
"""
import hashlib
import json
import os
import threading
import types

_lock = threading.Lock()
_state = {'mode': None, 'path': None, 'records': None, 'out': None, 'counts': {}}


class MissingRecording(RuntimeError):
    """Replay: no recorded response for this call (the request differs from the recording run)."""


class ReplayedError(RuntimeError):
    """Replay of a call that raised in the recording run."""

    def __init__(self, error_type, message):
        super().__init__(f'{error_type}: {message}')
        self.recorded_type = error_type


def jsonable(obj):
    """A client response (openai pydantic objects, SimpleNamespace, the local client's objects, numpy values) as
    plain JSON values."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if hasattr(obj, 'tolist'):                                   # numpy arrays and scalars
        return obj.tolist()
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if hasattr(obj, 'model_dump'):
        return jsonable(obj.model_dump())
    names = [k for k in dir(obj) if not k.startswith('_')]
    return {k: jsonable(getattr(obj, k)) for k in names if not callable(getattr(obj, k))}


def _namespace(value):
    if isinstance(value, dict):
        return types.SimpleNamespace(**{k: _namespace(v) for k, v in value.items()})
    if isinstance(value, list):
        return [_namespace(v) for v in value]
    return value


def request_hash(kwargs):
    """Hash canonical request arguments, excluding timeout because it does not affect response content."""
    req = {k: v for k, v in kwargs.items() if k != 'timeout'}
    return hashlib.sha256(json.dumps(jsonable(req), sort_keys=True, ensure_ascii=False).encode('utf-8')).hexdigest()


def key_text(scope, digest, n):
    """Join conversation scope, request digest and occurrence index into a recording lookup key."""
    return f'{scope}|{digest}|{n}'


def start(config):
    """Called by run_simulation: record (llm_record_file), replay (llm_replay_file) or neither."""
    record, replay = config.get('llm_record_file'), config.get('llm_replay_file')
    if record and replay:
        from utils.llm_calls import ConfigError
        raise ConfigError("Config error: set llm_record_file or llm_replay_file, not both. Please reconfigure.")
    with _lock:
        _state.update(mode=None, path=None, records=None, out=None, counts={})
        if replay:
            records = {}
            with open(replay, encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        r = json.loads(line)
                        records.setdefault(key_text(r['scope'], r['request_sha256'], r['n']), r)
            _state.update(mode='replay', path=replay, records=records)
        elif record:
            os.makedirs(os.path.dirname(os.path.abspath(record)), exist_ok=True)
            _state.update(mode='record', path=record, out=open(record, 'a', encoding='utf-8'))


def active():
    """Return the current recording or replay mode from the process-wide recording state."""
    return _state['mode']


RUN_SCOPE_SITES = {'opening_category'}


def _scope(site=None):
    from utils import llm_calls
    ctx = getattr(llm_calls._local, 'ctx', None)
    return ctx['identity'] if ctx and site not in RUN_SCOPE_SITES else 'run'


def _next_n(scope, digest):
    """The occurrence number of this request in its scope: per conversation (thread-local) or per run."""
    from utils import llm_calls
    ctx = getattr(llm_calls._local, 'ctx', None)
    with _lock:
        counts = ctx.setdefault('replay_counts', {}) if ctx is not None and scope != 'run' else _state['counts']
        n = counts.get((scope, digest), 0)
        counts[(scope, digest)] = n + 1
    return n


def invoke(site, fn, kwargs):
    """llm_calls._invoke with recording or replay."""
    scope, digest = _scope(site), request_hash(kwargs)
    n = _next_n(scope, digest)
    if _state['mode'] == 'replay':
        r = _state['records'].get(key_text(scope, digest, n))
        if r is None:
            raise MissingRecording(f'no recorded response for {site} in {scope} (request {digest[:12]}, n={n}); '
                                   f'the request differs from the recording run')
        if r.get('error'):
            raise ReplayedError(r['error']['type'], r['error']['message'])
        return _namespace(r['response'])
    entry = {'scope': scope, 'site': site, 'request_sha256': digest, 'n': n,
             'request': jsonable({k: v for k, v in kwargs.items() if k != 'timeout'})}
    try:
        resp = fn(**kwargs)
    except Exception as e:
        from utils.llm_calls import sanitize
        entry['error'] = {'type': type(e).__name__, 'message': sanitize(e)}
        _write(entry)
        raise
    entry['response'] = jsonable(resp)
    _write(entry)
    return resp


def note_template(group, index):
    """J4: when recording, a line saying which template a conversation drew (site 'template', no request or
    response; its key never matches a call, so a replay ignores it)."""
    if _state['mode'] != 'record':
        return
    scope = _scope()
    ident = f'{group}#{index}'
    digest = hashlib.sha256(f'template|{ident}'.encode('utf-8')).hexdigest()
    _write({'scope': scope, 'site': 'template', 'template': ident, 'request_sha256': digest,
            'n': _next_n(scope, digest)})


def _write(entry):
    with _lock:
        out = _state['out']
        if out is not None:
            out.write(json.dumps(entry, ensure_ascii=False, sort_keys=True) + '\n')
            out.flush()


def finish():
    """End of a run: the recording is rewritten in key order (one line per key, the first one kept), so it does
    not depend on the order in which threads finished."""
    with _lock:
        mode, path, out = _state['mode'], _state['path'], _state['out']
        _state.update(mode=None, out=None, records=None)
        if out is not None:
            out.close()
    if mode == 'record' and path and os.path.exists(path):
        sort_file(path)


def _order(r):
    return (r['scope'], r['request_sha256'], int(r['n']))


def sort_file(path, drop_scopes=()):
    """Rewrite a recording in key order, without duplicate keys and without the scopes in drop_scopes; returns
    the dropped lines (a resume moves those of the conversations it reruns, utils.resume)."""
    kept, dropped, seen = [], [], set()
    with open(path, encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            k = key_text(r['scope'], r['request_sha256'], r['n'])
            if r['scope'] in drop_scopes:
                dropped.append(line if line.endswith('\n') else line + '\n')
            elif k not in seen:
                seen.add(k)
                kept.append(r)
    tmp = f'{path}.tmp-{os.getpid()}'
    with open(tmp, 'w', encoding='utf-8') as f:
        for r in sorted(kept, key=_order):
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + '\n')
    os.replace(tmp, path)
    return dropped


def drop_scopes(scopes):
    """A resume while recording: the lines of the conversations that are run again are taken out of the recording
    (returned, for incomplete/), so each key is answered once. [] when not recording."""
    scopes = set(scopes)
    with _lock:
        if _state['mode'] != 'record' or not _state['path'] or not scopes:
            return []
        _state['out'].close()
        dropped = sort_file(_state['path'], drop_scopes=scopes) if os.path.exists(_state['path']) else []
        _state['out'] = open(_state['path'], 'a', encoding='utf-8')
    return dropped


class _NoClient:
    """Replay: stands for the chat / embeddings client; the calls never reach it (llm_calls._invoke answers)."""

    def __init__(self, accepts_role=False):
        self.chat = types.SimpleNamespace(completions=self)
        self.embeddings = self
        self.accepts_role = accepts_role

    def create(self, **kwargs):
        raise MissingRecording('replay: a call reached the client')


def replay_clients(config):
    """(chat, embeddings) stand-ins for a replay run: no provider client, no local model. The embeddings stand-in
    takes a role exactly when the configured client would (a local model), so the requests hash the same."""
    from utils.local_embeddings import is_local
    return _NoClient(), _NoClient(accepts_role=is_local(config))
