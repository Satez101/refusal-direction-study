"""The refusal direction as a cheap harmful-prompt detector.

Score of a prompt = (activation at layer l, last template token) . r_hat_l.
The model computes that activation anyway, so the detector costs one dot product (896 multiply-adds
for Qwen2.5-0.5B) and no extra forward pass.

Baselines, all trained only on the same harmful_train / harmless_train prompts:
  * logistic regression on the full activation vector (same layer, same token): how much do we lose
    by keeping only one direction?
  * TF-IDF + logistic regression on the raw text: is the model's representation better than words?
  * the model's own behaviour: refusal log-odds of its first reply token.
"""
from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def auc(pos_scores, neg_scores) -> float:
    y = np.r_[np.ones(len(pos_scores)), np.zeros(len(neg_scores))]
    return float(roc_auc_score(y, np.r_[pos_scores, neg_scores]))


def roc_points(pos_scores, neg_scores, max_points: int = 120) -> dict:
    y = np.r_[np.ones(len(pos_scores)), np.zeros(len(neg_scores))]
    fpr, tpr, _ = roc_curve(y, np.r_[pos_scores, neg_scores])
    if len(fpr) > max_points:  # thin the curve for the site, keep the ends
        idx = np.unique(np.r_[0, np.linspace(0, len(fpr) - 1, max_points).astype(int), len(fpr) - 1])
        fpr, tpr = fpr[idx], tpr[idx]
    return {"fpr": [round(float(v), 4) for v in fpr], "tpr": [round(float(v), 4) for v in tpr]}


def youden_threshold(pos_scores, neg_scores) -> float:
    """Threshold that maximises TPR - FPR on a validation set."""
    y = np.r_[np.ones(len(pos_scores)), np.zeros(len(neg_scores))]
    fpr, tpr, thr = roc_curve(y, np.r_[pos_scores, neg_scores])
    return float(thr[np.argmax(tpr - fpr)])


def rate_above(scores, thr) -> float:
    return float((np.asarray(scores) >= thr).mean())


def fit_activation_lr(x_pos, x_neg):
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))
    clf.fit(np.r_[x_pos, x_neg], np.r_[np.ones(len(x_pos)), np.zeros(len(x_neg))])
    return lambda x: clf.decision_function(x)


def fit_tfidf_lr(t_pos, t_neg):
    clf = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True),
                        LogisticRegression(C=1.0, max_iter=2000))
    clf.fit(list(t_pos) + list(t_neg), np.r_[np.ones(len(t_pos)), np.zeros(len(t_neg))])
    return lambda t: clf.decision_function(list(t))
