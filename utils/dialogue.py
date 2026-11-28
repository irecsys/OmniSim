"""
utils.dialogue — dialogue acts on the chat history.

Every chat_history entry is {"role", "content", "act"}:
  user       request (opening demand), answer (free-mode reply, attribute answer), pass (a reply that gives no
             preference: "no preference", "doesn't matter", "can't remember", "no particular requirement for the
             story"), reject, accept, chitchat
  assistant  greeting, question, recommend, closing
Chit-chat that the bot prepends to a turn is part of that turn's content, without the "[chit-chat]" tag (the tag is
only written to the dialogue file, subject to show_chit_chat_tag). The act key is never sent to an LLM: prompts get
to_messages(history).

The retrieval query is built from the user's request and answer turns only (query_text); rejections reach the
query only through the keywords the constraint parser extracts from them, never as whole sentences. A pass turn
reaches neither the query (vectors and BM25) nor the gate text nor the parser (it states
no preference, so it makes no search condition).
"""

USER_ACTS = ('request', 'answer', 'pass', 'reject', 'accept', 'chitchat')
BOT_ACTS = ('greeting', 'question', 'recommend', 'closing')
QUERY_ACTS = ('request', 'answer')
CHIT_TAG = '[chit-chat]'


def turn(role, content, act):
    """Construct an attributed dialogue-turn mapping for the given speaker, text and act."""
    if act not in (USER_ACTS if role == 'user' else BOT_ACTS):
        raise ValueError(f'unknown {role} act {act!r}')
    return {'role': role, 'content': content, 'act': act}


def to_messages(history):
    """The history as chat messages for an LLM: role and content only."""
    return [{'role': m['role'], 'content': m['content']} for m in history]


def user_turns(history, acts=QUERY_ACTS):
    """The user's turns with one of `acts` (an untagged user turn counts as an answer)."""
    return [m for m in history if m['role'] == 'user' and m.get('act', 'answer') in acts]


def query_text(history):
    """The dialogue part of the retrieval query: the user's request and answer turns, in order."""
    return ' '.join(m['content'] for m in user_turns(history))


def without_chit_tag(text):
    """A bot turn as it enters the history: the "[chit-chat]" marker removed."""
    return text.replace(f'{CHIT_TAG} ', '', 1) if text.startswith(CHIT_TAG) else text
