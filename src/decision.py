import json
import math


def load_rule(file):
    with open(file, encoding='utf-8') as f:
        return json.load(f)


def decide(logit, rule):
    """Turn a logit into 'ai', 'real' or 'not_sure' and the chance of AI."""
    chance = 1 / (1 + math.exp(-float(logit) / rule['temperature']))
    if chance >= rule['high']:
        return 'ai', chance
    if chance <= rule['low']:
        return 'real', chance
    return 'not_sure', chance
