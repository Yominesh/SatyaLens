"""Calculate the main numbers of the report from the saved answers.
Needs no GPU, no videos and no trained models."""
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import f1_score, roc_auc_score

from common import APP, MODEL_NAMES, RESULTS, TABLES
from decision import decide, load_rule

answers = {name: pd.read_csv(RESULTS / f'{name}.csv') for name in MODEL_NAMES}
movement = pd.read_csv(TABLES / 'still_videos.csv')
speed = pd.read_csv(TABLES / 'speed.csv', index_col='model')


def get_test(name, test):
    table = answers[name]
    return table[table.test == test]


def f1(table):
    return f1_score(table.label, table.logit > 0)


def show(title, table):
    print(f'\n{title}\n{table.to_string()}')


# F1 score and AUC
tests = ['known', 'new', 'all', 'crf23', 'crf32', 'crf40']
scores = pd.DataFrame({n: {t: f1(get_test(n, t)) for t in tests} for n in MODEL_NAMES})
show('F1 score', scores.round(3))
auc = pd.DataFrame({n: {t: roc_auc_score(get_test(n, t).label, get_test(n, t).logit)
                        for t in ['known', 'new']} for n in MODEL_NAMES})
show('ROC-AUC', auc.round(3))

# correct answers for each video source
sources = {}
for name in MODEL_NAMES:
    table = get_test(name, 'all')
    correct = (table.logit > 0) == table.label
    sources[name] = 100 * correct.groupby(table.tool).mean()
show('Correct answers by source (%)', pd.DataFrame(sources).round(1))

# without the test videos that have a still step
still = movement.video_id[movement.frozen_steps > 0]
without = {}
for name in MODEL_NAMES:
    table = get_test(name, 'all')
    without[name] = f1(table[~table.video_id.isin(still)])
show('F1 score without still videos', pd.Series(without).round(3))

# McNemar test on the unseen tools: do two models really differ?
for a, b in [('cnn3d', 'cnn'), ('cnn3d', 'motion')]:
    right_a, right_b = [((get_test(n, 'new').logit > 0) == get_test(n, 'new').label).values
                        for n in (a, b)]
    only_a, only_b = sum(right_a & ~right_b), sum(right_b & ~right_a)
    p = binomtest(int(only_a), int(only_a + only_b)).pvalue
    print(f'\nMcNemar {a} and {b}: only one is right {only_a} / {only_b}, p = {p:.2f}')

# a rule without any network: little movement means AI-generated
train = movement[movement.split == 'train']
limits = np.sort(train.movement)
limit = max(limits, key=lambda x: ((train.movement <= x) == train.label).mean())
for split in ['test_known', 'test_new']:
    test = movement[movement.split == split]
    print(f'Movement rule, {split}: F1 {f1_score(test.label, test.movement <= limit):.2f}')

# our rule: the fastest model within 0.02 of the best average
average = scores.loc[['new', 'crf23', 'crf32', 'crf40']].mean()
close = average.index[average >= average.max() - 0.02]
show('Average of the hard tests', average.round(3))
print('Chosen model:', speed.loc[close, 'gpu_ms'].idxmin())

# the CNN with the "not sure" answer
rule = load_rule(APP / 'decision_rule.json')
rows = {}
for test in ['known', 'new', 'crf40']:
    table = get_test('cnn', test)
    label = table.label.values
    answer = np.array([decide(x, rule)[0] for x in table.logit])
    answered = answer != 'not_sure'
    correct = (answer == 'ai') == label
    rows[test] = {'answered': answered.mean(),
                  'correct when answered': correct[answered].mean(),
                  'real called AI, before': (table.logit > 0).values[label == 0].mean(),
                  'real called AI, after': (answer[label == 0] == 'ai').mean()}
show('"Not sure" rule (%)', (100 * pd.DataFrame(rows)).round(1))
