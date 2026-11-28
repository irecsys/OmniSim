"""Parse the first complete JSON value from a model response.

Some models add text after the JSON (Cohere Command A: a code block, then "**Explanation:**..."), so json.loads of
the whole reply fails although the JSON itself is complete. first_json strips a leading code fence, reads the first
JSON value that starts at the first `opener` ('{' or '[') with json.JSONDecoder.raw_decode, and ignores what
follows (a closing fence and any text). A JSON value that is itself incomplete still fails (json.JSONDecodeError,
as json.loads raised). The caller counts trailing text (llm_calls.note_cleanup('parse_trailing_text', site)).
"""
import json
import re

_FENCE_OPEN = re.compile(r'^```[A-Za-z]*\s*')
_FENCE_CLOSE = re.compile(r'^\s*```')


def first_json(raw, opener='{'):
    """(value, trailing): the first JSON value starting at the first `opener` of the reply, and whether any text other
    than a closing code fence follows it. json.JSONDecodeError when there is no `opener` or the value is incomplete."""
    text = _FENCE_OPEN.sub('', str(raw or '').strip())
    start = text.find(opener)
    if start < 0:
        raise json.JSONDecodeError(f'no JSON value starting with {opener!r}', text, 0)
    value, end = json.JSONDecoder().raw_decode(text, start)
    rest = _FENCE_CLOSE.sub('', text[end:]).strip()
    return value, bool(rest)
