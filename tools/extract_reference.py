#!/usr/bin/env python3
"""Select original reference records using the published IDs and source hashes."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def extract(sample_dir, source_root, output):
    if output.exists():
        raise ValueError('Output already exists; choose a new output file.')
    info = json.loads((sample_dir / 'source_files.json').read_text())
    with (sample_dir / 'sample_ids.csv').open(newline='') as stream:
        selections = list(csv.DictReader(stream))
    if len({r['dialogue_id'] for r in selections}) != len(selections):
        raise ValueError('Duplicate evaluation IDs in selection.')
    grouped = defaultdict(list)
    for row in selections:
        grouped[row['source_file']].append(row)
    found = {}
    for filename, wanted in grouped.items():
        path = (source_root / filename).resolve()
        if not path.is_relative_to(source_root.resolve()):
            raise ValueError('Source path escapes source root.')
        if digest(path) != info['sha256'][filename]:
            raise ValueError(f'Source SHA-256 mismatch: {filename}')
        if wanted[0]['line_1based']:
            by_line = {int(r['line_1based']): r['dialogue_id'] for r in wanted}
            if len(by_line) != len(wanted) or min(by_line) < 1:
                raise ValueError('Invalid or duplicate source line numbers.')
            with path.open(encoding='utf-8') as stream:
                for line_number, line in enumerate(stream, 1):
                    if line_number in by_line:
                        found[by_line[line_number]] = json.loads(line)
        else:
            field = wanted[0]['id_field']
            by_id = {r['source_id']: r['dialogue_id'] for r in wanted}
            if len(by_id) != len(wanted):
                raise ValueError('Duplicate native IDs within a source file.')
            with path.open(encoding='utf-8', newline='') as stream:
                if path.suffix == '.tsv':
                    records = csv.DictReader(stream, delimiter='\t')
                elif path.suffix == '.json':
                    records = json.load(stream)
                    if not isinstance(records, list):
                        raise ValueError('Expected a JSON array of source records.')
                else:
                    records = (json.loads(line) for line in stream if line.strip())
                for raw in records:
                    key = str(raw[field])
                    if key not in by_id:
                        continue
                    did = by_id[key]
                    if path.suffix == '.tsv':
                        found.setdefault(did, []).append(raw)
                    else:
                        if did in found:
                            raise ValueError(f'Ambiguous native ID in {filename}')
                        found[did] = raw
    missing = [r['dialogue_id'] for r in selections if r['dialogue_id'] not in found]
    if missing:
        raise ValueError(f'{len(missing)} selected IDs were not found.')
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as stream:
        for row in selections:
            stream.write(json.dumps({'dialogue_id': row['dialogue_id'],
                                     'raw_record': found[row['dialogue_id']]}, ensure_ascii=False) + '\n')
    return len(selections)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sample-dir', type=Path, required=True)
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    try:
        count = extract(args.sample_dir, args.source_root, args.output)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f'Extraction failed: {exc}\n')
    print(f'Wrote {count} selected raw dialogues to {args.output}')


if __name__ == '__main__':
    main()
