"""Choose the "not sure" limits for the web page, using only the validation videos."""
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from common import APP, TABLES

TARGET = 0.98       # share of answers that must be right
SMALLEST_GROUP = 10


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def fit_temperature(logits, labels):
    """Temperature scaling: the value with the lowest log loss."""
    def loss(log_t):
        p = np.clip(sigmoid(logits / np.exp(log_t)), 1e-7, 1 - 1e-7)
        return -np.mean(labels * np.log(p) + (1 - labels) * np.log(1 - p))
    return float(np.exp(minimize_scalar(loss, bounds=(-3, 3), method='bounded').x))


def find_limit(chances, correct):
    """Go from uncertain to certain videos and stop when enough of the rest is right."""
    for limit in np.sort(chances[chances >= 0.5]):
        group = correct[chances >= limit]
        if len(group) >= SMALLEST_GROUP and group.mean() >= TARGET:
            return float(limit)
    raise ValueError('No limit reaches the target')


if __name__ == '__main__':
    val = pd.read_csv(TABLES / 'val_answers_cnn.csv')
    logits, labels = val.logit.values, val.label.values
    temperature = fit_temperature(logits, labels)
    chance_ai = sigmoid(logits / temperature)
    rule = {'model': 'cnn',
            'temperature': temperature,
            'low': 1 - find_limit(1 - chance_ai, 1 - labels),
            'high': find_limit(chance_ai, labels),
            'target': TARGET}
    (APP / 'decision_rule.json').write_text(json.dumps(rule, indent=2))
    print(rule)
