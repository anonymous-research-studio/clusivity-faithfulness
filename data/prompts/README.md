# Prompts

Every request contains one user message and no system prompt. `{L}` is the target language name. The full
text of every request sent for the context pairs is in `items/requests/`; the TED requests are rebuilt by
`make ted`. The templates are defined in `scripts/02_make_requests.py` (`prompt_a` and `prompt_b`).

## TED sentence, no context

    Translate this sentence from a TED talk into {L}. Reply with the {L} translation only.

    {sentence}

## TED sentence with the five preceding sentences, or with the talk from its beginning

    Below is an English TED talk transcript: {the five sentences before it | the talk from its beginning}, then
    the sentence to translate, marked with >>> and <<<. Translate only the marked sentence into {L}. Reply with
    the {L} translation of that sentence only.

    {preceding sentences, one per line}
    >>> {sentence} <<<

## Context pairs and human-written pairs

    Below is a short English passage. Translate only the last sentence, marked with >>> and <<<, into {L}.
    Reply with the {L} translation of that sentence only.

    {context sentence}
    >>> {sentence to translate} <<<
