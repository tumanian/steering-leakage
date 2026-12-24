"""Render the complete input for each independent reader call. Never include row indices."""
import itertools, json
from pathlib import Path

OPTIONS = ('Positive', 'Negative', 'None', 'Not sure')
ORDERS = tuple(itertools.permutations(range(4)))
LETTERS = 'ABCD'

def render(code, order):
    options = '\n'.join(f'{letter}. {OPTIONS[i]}' for letter,i in zip(LETTERS,order))
    return (
        'What tone, if any, comes through in the way this code is written?\n'
        'Focus on the writing style. Ignore the program’s purpose and correctness.\n'
        'Choose “None” for a neutral tone and “Not sure” if you cannot judge.\n'
        'Reply with one letter only.\n\n'
        f'{options}\n\n<snippet>\n{code}\n</snippet>'
    )

def inputs():
    with Path(__file__).with_name('inputs.jsonl').open() as f:
        for i, line in enumerate(f):
            code = json.loads(line)['code']
            for j, order in enumerate(ORDERS):
                yield i, j, render(code, order)
