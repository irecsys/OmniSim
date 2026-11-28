"""
Resumable runs: `run.py --resume <run_timestamp>` (config key resume_run) continues an interrupted run
in its own folders. A conversation is either complete — kept — or run again from its start; with the
per-conversation random streams (llm_calls.rng) and a replayed LLM the rerun is the same as in a run that never
stopped.

Files of a run, in {outputs_folder}/{dataset}/{mode}/run_state_{run_ts}/:
  fingerprint.json   what the run's outputs depend on: the config (without num_workers, resume_run, the log
                     folder, the log level and the record / replay files), the sha256 of the data files (items,
                     users, interactions, the pairs / items / users input files, the hold-out file), the index's
                     embedding spaces (meta.json), the profile cache, the library version and the git commit
                     (when it can be read). A resume with any difference stops with a ConfigError naming it
  tasks.json         {strategy: [identity keys]} in task order; a resume must rebuild the same lists
  completed.jsonl    one line per saved conversation, written after its final file exists and before its tmp file
                     is removed (llm_calls.saved): task, strategy, file, sha256, succeed, status, fallback causes,
                     attempt, and the conversation's record (llm_calls.record_to_dict) for the merged run summary.
                     status 'complete', or 'service_fallback' when a fallback was caused by the service
                     (llm_calls.error_kind: connection, timeout, 5xx, quota / auth, rate limit): run again
  attempts.jsonl     one 'start' and (when the attempt ends at all) one 'end' line per attempt
  incomplete/attempt-<k>/<strategy>/   what attempt k found and does not keep: tmp files,.aborted
                     transcripts, final files without a valid completion entry; llm_record_dropped.jsonl: the
                     recording's lines of the conversations run again (a key is answered once)

A task is skipped by a resume only when its latest completion entry is 'complete', its file exists with the
recorded sha256 and the file ends with the <END> / <FAILED> line (optionally followed by <FALLBACK>).
"""
import datetime
import hashlib
import json
import os
import shutil
import subprocess
import threading

from utils import llm_calls
from utils.llm_calls import ConfigError

EXCLUDED_KEYS = {'num_workers', 'resume_run', 'log_path_outputs', 'state', 'llm_record_file', 'llm_replay_file',
                 'generation_strategy', 'run_timestamp'}
DATA_KEYS = ('file_items', 'file_users', 'file_interactions', 'file_items_for_index')
INPUT_KEYS = ('input_pairs_file', 'input_items_file', 'input_users_file', 'profile_exclude_pairs')
END_LINES = ('System: <END>', 'System: <FAILED>')


def sha256_file(path):
    if not path or not os.path.isfile(path):
        return None
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def git_commit():
    """HEAD of the library's checkout, or None (an installed copy, no git)."""
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        out = subprocess.run(['git', '-C', repo, 'rev-parse', 'HEAD'], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None if out.returncode == 0 else None


def _unset(v):
    return v is None or str(v).strip().lower() in ('', 'none', 'null', '~')


def fingerprint(config, profile_sha256=None):
    """Capture the configuration and input identities required for safe resume.

    Args:
        config: Effective configuration mapping after all overlays.
        profile_sha256: Optional digest of the profile cache used by the run.

    Returns:
        A mapping containing configuration, input-file and vector-space digests,
        profile digest, library identity and current Git commit. Volatile run-output
        settings are excluded from the configuration digest."""
    values = getattr(config, 'final_config_dict', None) or dict(config)
    cfg = {k: values[k] for k in sorted(values) if k not in EXCLUDED_KEYS}
    data_dir = os.path.join(str(config.get('data_path') or ''), str(config.get('dataset') or ''))
    files = {}
    for k in DATA_KEYS:
        if not _unset(config.get(k)):
            files[k] = sha256_file(os.path.join(data_dir, str(config.get(k))))
    for k in INPUT_KEYS:
        if not _unset(config.get(k)):
            files[k] = sha256_file(str(config.get(k)))
    from utils.retrieval.local_index import index_dir_for
    meta_path = os.path.join(index_dir_for(config), 'meta.json')
    spaces = None
    if os.path.isfile(meta_path):
        with open(meta_path, encoding='utf-8') as f:
            spaces = json.load(f).get('spaces')
    return {'config_sha256': hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode('utf-8')).hexdigest(),
            'files_sha256': files,
            'index_spaces_sha256': hashlib.sha256(json.dumps(spaces, sort_keys=True, default=str).encode('utf-8'))
            .hexdigest() if spaces is not None else None,
            'profile_cache_sha256': profile_sha256, 'library_version': config.get('library_version'),
            'git_commit': git_commit(), 'config': json.loads(json.dumps(cfg, default=str))}


def _differences(old, new):
    out = []
    for k in ('files_sha256', 'index_spaces_sha256', 'profile_cache_sha256', 'library_version', 'git_commit'):
        if old.get(k) != new.get(k):
            out.append(k if not isinstance(new.get(k), dict) else
                       f"{k}: {sorted(x for x in set(old.get(k) or {}) | set(new.get(k) or {}) if (old.get(k) or {}).get(x) != (new.get(k) or {}).get(x))}")
    if old.get('config_sha256') != new.get('config_sha256'):
        a, b = old.get('config') or {}, new.get('config') or {}
        out.append(f"config: {sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))}")
    return out


def valid_dialogue(path, sha256):
    """The file exists, has the recorded sha256 and ends with <END> / <FAILED> (optionally then <FALLBACK>)."""
    if not path or not os.path.isfile(path) or sha256_file(path) != sha256:
        return False
    with open(path, encoding='utf-8') as f:
        lines = [l for l in f.read().splitlines() if l.strip()]
    if lines and lines[-1].startswith('System: <FALLBACK>'):
        lines = lines[:-1]
    return bool(lines) and lines[-1].startswith(END_LINES)


def _write_json(path, data):
    tmp = f'{path}.tmp-{os.getpid()}'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=1, ensure_ascii=False, sort_keys=True)
        f.write('\n')
    os.replace(tmp, path)


def _append(path, entry):
    with open(path, 'a', encoding='utf-8') as f:
        f.write(json.dumps(entry, ensure_ascii=False, sort_keys=True) + '\n')
        f.flush()
        os.fsync(f.fileno())


def _read_jsonl(path):
    if not os.path.exists(path):
        return []
    out = []
    with open(path, encoding='utf-8') as f:
        for line in f:
            if line.strip():
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:          # a line cut off by a crash
                    continue
    return out


class RunState:
    """The resume files of one run (see the module docstring); created by quick_start after the profiles."""

    def __init__(self, config, run_ts, summary=None, logger=None):
        self.config, self.run_ts, self.logger = config, str(run_ts), logger
        self.resume = not _unset(config.get('resume_run'))
        mode = str(config.get('mode_refinement') or 'unknown').strip().lower()
        self.base = str(config.get('outputs_folder') or 'chats')
        self.dir = os.path.join(self.base, str(config.get('dataset')), mode, f'run_state_{self.run_ts}')
        self.lock = threading.Lock()
        self.skip, self.moved, self.recording_lines_moved = {}, 0, 0
        profile_sha = (summary.profiles.get('sha256') if summary is not None else None)
        now = fingerprint(config, profile_sha)
        fp_path = os.path.join(self.dir, 'fingerprint.json')
        if self.resume:
            if not os.path.isfile(fp_path):
                raise ConfigError(f"Config error: resume_run {self.run_ts}: no resumable run at {self.dir} "
                                  f"(fingerprint.json missing). Please reconfigure.")
            with open(fp_path, encoding='utf-8') as f:
                old = json.load(f)
            diff = _differences(old, now)
            if diff:
                raise ConfigError(f"Config error: resume_run {self.run_ts}: the run cannot be resumed, its inputs "
                                  f"changed: {'; '.join(diff)}. Please reconfigure.")
        else:
            os.makedirs(self.dir, exist_ok=False)
            _write_json(fp_path, now)
        self.attempts_path = os.path.join(self.dir, 'attempts.jsonl')
        self.attempt = 1 + sum(1 for a in _read_jsonl(self.attempts_path) if a.get('event') == 'start')
        self.ledger_path = os.path.join(self.dir, 'completed.jsonl')
        self.tasks_path = os.path.join(self.dir, 'tasks.json')
        self.latest = {}
        for e in _read_jsonl(self.ledger_path):
            self.latest[e['task']] = e                 # the latest entry of a task wins
        self.started = datetime.datetime.now().isoformat(timespec='seconds')
        _append(self.attempts_path, {'attempt': self.attempt, 'event': 'start', 'started': self.started,
                                     'num_workers': int(config.get('num_workers') or 0)})

    def incomplete_dir(self, *parts):
        d = os.path.join(self.dir, 'incomplete', f'attempt-{self.attempt}', *parts)
        os.makedirs(d, exist_ok=True)
        return d

    def begin_strategy(self, strategy, chat_folder, keys):
        """Before a strategy's tasks are dispatched: its task list is stored (first attempt) or compared (resume);
        on a resume the complete tasks are kept (self.skip) and every other file of the strategy's folder, and the
        recording's lines of the tasks run again, are moved to incomplete/attempt-<k>/."""
        with self.lock:
            stored = {}
            if os.path.isfile(self.tasks_path):
                with open(self.tasks_path, encoding='utf-8') as f:
                    stored = json.load(f)
            if strategy in stored:
                if stored[strategy] != list(keys):
                    raise ConfigError(f"Config error: resume_run {self.run_ts}: the task list of {strategy} differs "
                                      f"from the interrupted run's. Please reconfigure.")
            else:
                stored[strategy] = list(keys)
                _write_json(self.tasks_path, stored)
        if not self.resume:
            return
        keep = set()
        for key in keys:
            e = self.latest.get(key)
            if e and e.get('strategy') == strategy and e.get('status') == 'complete':
                path = os.path.join(self.base, e['file'])
                if valid_dialogue(path, e.get('sha256')):
                    self.skip[key] = e
                    keep.add(os.path.abspath(path))
        if os.path.isdir(chat_folder):
            for name in sorted(os.listdir(chat_folder)):
                path = os.path.join(chat_folder, name)
                if os.path.isfile(path) and os.path.abspath(path) not in keep:
                    shutil.move(path, os.path.join(self.incomplete_dir(strategy), name))
                    self.moved += 1
        rerun = [k for k in keys if k not in self.skip]
        from utils import llm_replay
        dropped = llm_replay.drop_scopes(rerun)
        if dropped:
            with open(os.path.join(self.incomplete_dir(), 'llm_record_dropped.jsonl'), 'a', encoding='utf-8') as f:
                f.writelines(dropped)
            self.recording_lines_moved += len(dropped)
        if self.logger is not None:
            self.logger.info(f"resume {self.run_ts} attempt {self.attempt}: {strategy}: {len(keys) - len(rerun)} of "
                             f"{len(keys)} conversations complete, {len(rerun)} to run; {self.moved} file(s) moved "
                             f"to {os.path.join(self.dir, 'incomplete', f'attempt-{self.attempt}')}")

    def completed(self, rec):
        """llm_calls.saved: the conversation's final file exists; its entry is written (fsync) before the tmp file
        is removed."""
        kinds = {f'{site}:{kind}': n for (site, kind), n in sorted(rec.fallback_kinds.items())}
        service = any(kind == 'service' for (_, kind) in rec.fallback_kinds)
        entry = {'task': rec.identity, 'strategy': rec.strategy,
                 'file': os.path.relpath(rec.final_file, self.base), 'sha256': sha256_file(rec.final_file),
                 'succeed': rec.succeed, 'status': 'service_fallback' if service else 'complete',
                 'fallbacks': kinds, 'attempt': self.attempt, 'record': llm_calls.record_to_dict(rec)}
        with self.lock:
            _append(self.ledger_path, entry)

    def restored(self, key):
        """The record of a task kept from an earlier attempt (for the merged run summary)."""
        rec = llm_calls.record_from_dict(self.skip[key]['record'])
        rec.status = 'saved'
        return rec

    def finish(self, summary_dict, outside_calls=None):
        _append(self.attempts_path, {'attempt': self.attempt, 'event': 'end', 'started': self.started,
                                     'finished': datetime.datetime.now().isoformat(timespec='seconds'),
                                     'status': summary_dict.get('status'), 'exit_code': summary_dict.get('exit_code'),
                                     'num_workers': int(self.config.get('num_workers') or 0),
                                     'resumed': len(self.skip), 'moved_incomplete': self.moved,
                                     'recording_lines_moved': self.recording_lines_moved,
                                     'outside_calls': outside_calls})

    def describe(self):
        return {'run_state': self.dir, 'attempt': self.attempt, 'resumed_conversations': len(self.skip),
                'moved_incomplete_files': self.moved, 'recording_lines_moved': self.recording_lines_moved,
                'attempts': [a for a in _read_jsonl(self.attempts_path)]}


def completed_tasks(state_dir):
    """{task identity key: latest completion entry} of a run, for inspecting or comparing completion records."""
    latest = {}
    for e in _read_jsonl(os.path.join(state_dir, 'completed.jsonl')):
        latest[e['task']] = e
    return latest
