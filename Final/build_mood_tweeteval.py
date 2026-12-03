import nbformat as nbf
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
C = []
C.append(md("""# MoodReach Final: reading a tweet's mood from its text

**Data:** TweetEval Sentiment (SemEval-2017): general-topic English tweets, each **labelled by people** as negative, neutral or positive, with an official train / validation / test split.

**Pipeline:** TF-IDF features → **Logistic Regression** (linear baseline) → a small **neural network** (1 hidden layer of 16 units, trained on GPU). Fixed hyperparameters, no model selection; the test set is used once. Metrics: accuracy and recall per mood.

1. Load and clean · 2. EDA · 3. Logistic Regression · 4. Neural network · 5. Comparison and errors · 6. Summary"""))
C.append(code("""import json
import os
import re
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from huggingface_hub import hf_hub_download
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, recall_score

sns.set_theme(style="whitegrid")
SEED = 42
ORDER = ["negative", "neutral", "positive"]
PALETTE = {"negative": "#d1495b", "neutral": "#9a9a9a", "positive": "#2e9e6a"}
RESULTS = {}


def save(name):
    plt.savefig(f"figures/te/{name}.png", dpi=120, bbox_inches="tight")


def clean_text(text):
    \"\"\"Lowercase; links -> 'http'; @mentions -> '@user'.\"\"\"
    text = re.sub(r"\\\\u([0-9a-fA-F]{4})", lambda m: chr(int(m.group(1), 16)), str(text))  # literal \\u2019 escapes in 5.6% of tweets
    text = text.replace("\u2019", "'")
    text = re.sub(r"https?://\\S+", " http ", text.lower())
    return re.sub(r"@\\w+", " @user ", text).strip()


os.makedirs("figures/te", exist_ok=True)"""))
C.append(md("## 1. Load and clean"))
C.append(code("""splits = {}
for s in ["train", "validation", "test"]:
    p = hf_hub_download("cardiffnlp/tweet_eval", f"sentiment/{s}-00000-of-00001.parquet", repo_type="dataset", local_dir="data/tweet_eval")
    d = pd.read_parquet(p)
    d["mood"] = d["label"].map(dict(enumerate(ORDER)))
    d["clean"] = d["text"].map(clean_text)
    d["n_words"] = d["text"].str.split().str.len()
    splits[s] = d
train, val, test = splits["train"], splits["validation"], splits["test"]
sizes = {s: len(d) for s, d in splits.items()}
print(sizes)
# leakage check: identical cleaned texts shared across splits
tr = set(train.clean)
overlap = {"val_in_train": int(val.clean.isin(tr).sum()), "test_in_train": int(test.clean.isin(tr).sum())}
print("cross-split duplicate texts:", overlap)
train_dupes = int(train.clean.duplicated().sum())
print("duplicate texts inside train:", train_dupes)
train = train.drop_duplicates("clean")
RESULTS.update(sizes=sizes, cross_split_duplicates=overlap, train_duplicates_dropped=train_dupes)
train.sample(5, random_state=SEED)[["text", "mood"]]"""))
C.append(md("## 2. EDA\n\n### 2.1 Label mix per split"))
C.append(code(r"""share = pd.DataFrame({s: d["mood"].value_counts(normalize=True) for s, d in [("train", train), ("validation", val), ("test", test)]}).reindex(ORDER)
ax = share.T.plot.bar(stacked=True, color=[PALETTE[c] for c in ORDER], figsize=(6, 3.6), rot=0)
for i, s in enumerate(share.columns):
    bottom = 0
    for c in ORDER:
        v = share.loc[c, s]; ax.text(i, bottom + v / 2, f"{v:.0%}", ha="center", va="center", color="white", fontsize=9); bottom += v
ax.set_ylabel("share of tweets"); ax.set_title("Mood mix by split (human labels)"); ax.legend(bbox_to_anchor=(1, 1))
save("2_1_label_mix"); plt.show()
RESULTS["class_share"] = share.round(4).to_dict()
share.round(3)"""))
C.append(md("### 2.2 Surface features by mood (train)"))
C.append(code(r"""feat = pd.DataFrame({
    "mood": train.mood,
    "words": train.n_words,
    "has link": train.clean.str.contains(r"\bhttp\b"),
    "has @mention": train.clean.str.contains("@user"),
    "has #hashtag": train.text.str.contains("#"),
    "has '!'": train.text.str.contains("!"),
    "has '?'": train.text.str.contains(r"\?"),
    "ALL-CAPS word": train.text.str.contains(r"\b[A-Z]{3,}\b"),
})
by_mood = feat.groupby("mood").mean().reindex(ORDER)
fig, axes = plt.subplots(1, 2, figsize=(13, 3.8), gridspec_kw={"width_ratios": [1, 2.4]})
sns.boxplot(data=feat, x="mood", y="words", order=ORDER, palette=PALETTE, hue="mood", legend=False, ax=axes[0], showfliers=False)
axes[0].set_title("Words per tweet")
by_mood.drop(columns="words").T.plot.bar(ax=axes[1], color=[PALETTE[c] for c in ORDER], rot=0)
axes[1].set_ylabel("share of tweets"); axes[1].set_title("Surface features by mood")
plt.tight_layout(); save("2_2_features_by_mood"); plt.show()
RESULTS["features_by_mood"] = by_mood.round(4).to_dict("index")
by_mood.round(3)"""))
C.append(md("### 2.3 Which words mark each mood? (log-odds vs the other two moods, words in ≥30 train tweets)"))
C.append(code(r"""vec = CountVectorizer(min_df=30, binary=True, token_pattern=r"(?u)\b[a-z][a-z']+\b")
B = vec.fit_transform(train["clean"])
vocab = np.array(vec.get_feature_names_out())
top_words = {}
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
for ax, cls in zip(axes, ORDER):
    in_cls = (train["mood"] == cls).to_numpy()
    a = np.asarray(B[in_cls].sum(axis=0)).ravel() + 1
    b = np.asarray(B[~in_cls].sum(axis=0)).ravel() + 1
    lo = np.log(a / in_cls.sum()) - np.log(b / (~in_cls).sum())
    idx = np.argsort(lo)[-12:]
    top_words[cls] = vocab[idx][::-1].tolist()
    ax.barh(vocab[idx], lo[idx], color=PALETTE[cls]); ax.set_title(f"Words that mark {cls} tweets"); ax.set_xlabel("log-odds vs other moods")
plt.tight_layout(); save("2_3_mood_words"); plt.show()
RESULTS["top_words"] = top_words
top_words"""))
C.append(md("### 2.4 Topic drift between train and test\nTweetEval was collected around topics; the test year (SemEval-2017) covers different topics than train. Words far more common in test than train show the drift."))
C.append(code(r"""cv = CountVectorizer(min_df=20, binary=True, token_pattern=r"(?u)\b[a-z][a-z']+\b").fit(pd.concat([train.clean, test.clean]))
ftr = np.asarray(cv.transform(train.clean).mean(axis=0)).ravel() + 1e-4
fte = np.asarray(cv.transform(test.clean).mean(axis=0)).ravel() + 1e-4
v = np.array(cv.get_feature_names_out())
drift = pd.Series(np.log(fte / ftr), index=v).sort_values()
test_only = drift.tail(12)[::-1]
print("Words much more common in TEST than train:", test_only.index.tolist())
RESULTS["test_drift_words"] = test_only.index.tolist()
fig, ax = plt.subplots(figsize=(6, 3.6))
test_only[::-1].plot.barh(ax=ax, color="#3b6fb6"); ax.set_xlabel("log(test share / train share)"); ax.set_title("Topics new in the test set")
save("2_4_topic_drift"); plt.show()"""))
C.append(md("""**EDA takeaways**

1. **Test is more negative than train** (32% vs 16% negative): a label shift the model must survive; always guessing "neutral" gives 48% on test.
2. **Surface features barely separate moods,** except "!" (33% of positive tweets vs 13% for the others) and "?" (less common in positive tweets). Length is ~19–20 words for every mood.
3. **Marker words are real mood words** (idiot, worst / amazing, congrats); neutral is marked by news and sports topics.
4. **Topic drift:** test words like bannon, melania, aleppo, fidel are rare in train (2016–17 politics), so the model meets many unseen topics."""))
C.append(md("## 3. Logistic Regression\n\nFrom the team's `sentiment_logistic_regression_bootcamp.ipynb` (Weeks 6–8): bag of words with `CountVectorizer` on the raw tweet text (vocabulary learned from train only), then multinomial `LogisticRegression` (lbfgs, max_iter 1000). Each mood gets a score = weighted word counts + intercept; softmax turns the three scores into probabilities. No hyperparameter search."))
C.append(code("""def scores(y, p):
    rec = recall_score(y, p, labels=ORDER, average=None, zero_division=0)
    return {"accuracy": accuracy_score(y, p), **{f"recall_{c}": r for c, r in zip(ORDER, rec)}}


bow = CountVectorizer()
Xtr_bow = bow.fit_transform(train["text"])
Xte_bow = bow.transform(test["text"])
print("Vocabulary size:", len(bow.vocabulary_))

lr = LogisticRegression(solver="lbfgs", max_iter=1000).fit(Xtr_bow, train.mood)
print("Solver iterations:", lr.n_iter_)
rows = {"Baseline: always 'neutral'": scores(test.mood, np.full(len(test), "neutral")),
        "Logistic Regression train": scores(train.mood, lr.predict(Xtr_bow)),
        "Logistic Regression test": scores(test.mood, lr.predict(Xte_bow))}
pd.DataFrame(rows).T.round(3)"""))
C.append(md("**Learned word coefficients:** a large positive coefficient raises that mood's score, holding other words fixed. These are associations, not proof that a word always carries that mood."))
C.append(code("""words = np.array(bow.get_feature_names_out())
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
lr_words = {}
for ax, k in zip(axes, range(3)):
    cls = lr.classes_[k]
    idx = np.argsort(lr.coef_[k])[-12:]
    lr_words[cls] = words[idx][::-1].tolist()
    ax.barh(words[idx], lr.coef_[k][idx], color=PALETTE[cls]); ax.set_title(f"LR: strongest {cls} words"); ax.set_xlabel("coefficient")
plt.tight_layout(); save("3_1_lr_weights"); plt.show()
RESULTS["lr_top_words"] = lr_words"""))
C.append(md("**Predicted probabilities** for three invented tweets (a demo, not part of the evaluation)."))
C.append(code("""examples = ["I hate this movie", "The meeting starts at noon", "I love this movie"]
probs = pd.DataFrame(lr.predict_proba(bow.transform(examples)), columns=lr.classes_, index=examples)[ORDER]
ax = probs.plot.barh(color=[PALETTE[c] for c in ORDER], figsize=(8, 3.6))
ax.set_xlim(0, 1); ax.set_xlabel("predicted probability"); ax.set_title("Logistic Regression: example tweets")
plt.tight_layout(); save("3_2_lr_examples"); plt.show()
RESULTS["lr_examples"] = probs.round(3).to_dict("index")
probs.round(3)"""))
C.append(md("## 4. Neural network\n\nTF-IDF input (cleaned text, unigrams + bigrams in ≥2 train tweets) → 1 hidden layer of 16 ReLU units → 3 moods. Adam (lr 1e-3), batch 200, 5 epochs, trained on CUDA or Apple MPS when available. The hidden layer lets it combine words non-linearly, which logistic regression cannot."))
C.append(code("""# Neural network on GPU (CUDA / Apple MPS)
# TF-IDF -> Linear(h) -> ReLU -> Linear(3); Adam lr 1e-3, batch 200, 5 epochs
DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
print("device:", DEVICE)
tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit(train.clean)
Xtr = tfidf.transform(train.clean).astype(np.float32)  # sparse, densified per batch
print("TF-IDF features:", Xtr.shape[1])
lab = {c: i for i, c in enumerate(ORDER)}
ytr = torch.tensor(train.mood.map(lab).to_numpy()).to(DEVICE)


def batch(X, idx):  # densify one mini-batch and move it to the GPU
    return torch.from_numpy(X[idx].toarray()).to(DEVICE)


def predict(net, X):
    net.eval()
    with torch.no_grad():
        out = [net(batch(X, np.arange(i, min(i + 2048, X.shape[0])))).argmax(1).cpu() for i in range(0, X.shape[0], 2048)]
    return np.array(ORDER)[torch.cat(out).numpy()]


def fit_mlp(h, epochs=5):
    # fixed hidden size and epoch count: no model selection, no early stopping
    torch.manual_seed(SEED)
    net = torch.nn.Sequential(torch.nn.Linear(Xtr.shape[1], h), torch.nn.ReLU(), torch.nn.Linear(h, 3)).to(DEVICE)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    g = torch.Generator().manual_seed(SEED)
    t0 = time.time()
    for ep in range(epochs):
        net.train()
        total = 0.0
        for idx in torch.randperm(Xtr.shape[0], generator=g).split(200):
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(net(batch(Xtr, idx.numpy())), ytr[idx.to(DEVICE)])
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        print(f"epoch {ep + 1}: train loss {total / Xtr.shape[0]:.4f}")
    print(f"{time.time() - t0:.0f}s on {DEVICE}")
    return net


best_h = 16  # small hidden layer: demo only
net = fit_mlp(best_h)


class TorchMLP:  # gives the torch net the same .predict(texts) interface as the sklearn pipelines
    def predict(self, texts):
        return predict(net, tfidf.transform(texts).astype(np.float32).tocsr())


mlp = TorchMLP()
RESULTS["mlp_device"] = DEVICE

rows[f"Neural network ({best_h}) train"] = scores(train.mood, mlp.predict(train.clean))
rows[f"Neural network ({best_h}) test"] = scores(test.mood, mlp.predict(test.clean))"""))
C.append(md("## 5. Comparison and errors"))
C.append(code("""table = pd.DataFrame(rows).T.round(3)
RESULTS.update(lr="CountVectorizer() + LogisticRegression(lbfgs, max_iter=1000)", mlp_hidden=best_h, mlp_epochs=5, scores=table.to_dict("index"))
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
for ax, (name, pred) in zip(axes, [("Logistic Regression", lr.predict(Xte_bow)), ("Neural network", mlp.predict(test.clean))]):
    ConfusionMatrixDisplay.from_predictions(test.mood, pred, labels=ORDER, normalize="true", values_format=".2f", cmap="Purples", ax=ax, colorbar=False)
    ax.grid(False); ax.set_title(f"{name}: test acc {accuracy_score(test.mood, pred):.2f}")
plt.tight_layout(); save("5_1_confusion"); plt.show()
table"""))
C.append(md("**Errors:** a sample of test tweets the neural network gets wrong."))
C.append(code("""test = test.assign(pred=mlp.predict(test.clean))
wrong = test[test.mood != test.pred]
pd.set_option("display.max_colwidth", 140)
wrong.sample(10, random_state=SEED)[["text", "mood", "pred"]]"""))
C.append(code("""json.dump(RESULTS, open("tweeteval_results.json", "w"), indent=2, default=float)
print(json.dumps(RESULTS["scores"], indent=1, default=float))"""))
C.append(md("""## 6. Summary

| Test set (12,284 tweets) | Accuracy | Recall neg / neu / pos |
|---|---|---|
| Baseline: always "neutral" | 0.48 | 0.00 / 1.00 / 0.00 |
| Logistic Regression (bag of words) | **0.58** | 0.45 / **0.68** / 0.57 |
| Neural network (TF-IDF, 16 hidden units) | 0.57 | **0.49** / 0.61 / **0.62** |

- **Both models beat the baseline by ~10 points;** the network does not beat the linear model on accuracy; it trades some neutral recall for more negative and positive recall.
- **Both overfit:** train accuracy 0.89 (LR) and 0.97 (network) vs ~0.58 on test. The network memorizes its training tweets within 5 epochs.
- **Why test is hard:** the test set is twice as negative as train (32% vs 16%) and is about new topics (Bannon, Melania, Aleppo), so many test words were never seen in training.
- **What the models read:** logistic regression's strongest words are plain mood words (worst, sucks, stupid / amazing, congrats, awesome); neutral is marked by names, years and sports topics.
- **Limits:** English only, 2013–2017 tweets, fixed hyperparameters (no tuning), bag-of-words input ignores word order and sarcasm."""))
nb = nbf.v4.new_notebook(); nb.cells = C
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "mood_tweeteval.ipynb")  # run from Final/
