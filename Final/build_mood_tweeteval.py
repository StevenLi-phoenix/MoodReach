import nbformat as nbf
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
C = []
C.append(md("""# MoodReach Final (v2): tweet mood on human-labelled data (TweetEval)

**Why a new dataset.** The engagement dataset used so far is AWS-related tech Twitter from 2016 (keyword-sampled, including unrelated Spanish "aws" tweets), and its mood label is a **lexicon score**, not a human judgement. A model trained on it learns the lexicon, not mood. We switch the mood task to **TweetEval Sentiment** (SemEval-2017, human-annotated, general-topic tweets, official train / validation / test split) and keep the same pipeline: TF-IDF + MLP.

The AWS dataset is kept only as an **out-of-domain check** (section 5): agreement there is measured against lexicon labels, so it is not a true accuracy.

1. Load and clean · 2. EDA · 3. Models · 4. Errors · 5. Out-of-domain check (AWS) · 6. Summary"""))
C.append(code("""import json
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from huggingface_hub import hf_hub_download
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, recall_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline

sns.set_theme(style="whitegrid")
SEED = 42
ORDER = ["negative", "neutral", "positive"]
PALETTE = {"negative": "#d1495b", "neutral": "#9a9a9a", "positive": "#2e9e6a"}
RESULTS = {}


def save(name):
    plt.savefig(f"figures/te/{name}.png", dpi=120, bbox_inches="tight")


def clean_text(text):
    \"\"\"Lowercase; links -> 'http'; @mentions -> '@user' (same cleaning as v1).\"\"\"
    text = re.sub(r"https?://\\S+", " http ", str(text).lower())
    return re.sub(r"@\\w+", " @user ", text).strip()


import os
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
C.append(md(r"""## 2. EDA

### 2.1 Old vs new data: why we switched
Same lens on both datasets: who is talking (share of tweets mentioning AWS) and how the label was made."""))
C.append(code(r"""p_old = hf_hub_download("haoxianc/paakhim10_tweets-and-engagement-metrics", "tweets-engagement-metrics.csv", repo_type="dataset", local_dir="data")
old = pd.read_csv(p_old, low_memory=False).drop_duplicates("TweetID")
old["clean"] = old["text"].astype(str).map(clean_text)
old = old.drop_duplicates("clean")
old["mood"] = pd.cut(old["Sentiment"], [-np.inf, -1e-9, 1e-9, np.inf], labels=ORDER).astype(str)
allte = pd.concat([train, val, test])
cmp = pd.DataFrame({
    "v1 AWS engagement (lexicon labels)": [old.clean.str.contains(r"\baws\b").mean(), *old.mood.value_counts(normalize=True).reindex(ORDER)],
    "v2 TweetEval (human labels)": [allte.clean.str.contains(r"\baws\b").mean(), *allte.mood.value_counts(normalize=True).reindex(ORDER)],
}, index=["mentions 'aws'", *ORDER]).T
fig, axes = plt.subplots(1, 2, figsize=(12, 3.4))
cmp["mentions 'aws'"].plot.barh(ax=axes[0], color=["#bbbbbb", "#3b6fb6"])
axes[0].set_xlim(0, 1); axes[0].set_title("Share of tweets containing 'aws'")
for i, v in enumerate(cmp["mentions 'aws'"]):
    axes[0].text(v + 0.01, i, f"{v:.1%}", va="center")
cmp[ORDER].plot.barh(stacked=True, ax=axes[1], color=[PALETTE[c] for c in ORDER], legend=False)
axes[1].set_title("Mood mix"); axes[1].set_yticklabels([])
axes[1].legend(ORDER, bbox_to_anchor=(1, 1))
plt.tight_layout(); save("2_1_old_vs_new"); plt.show()
RESULTS["old_vs_new"] = cmp.round(4).to_dict("index")
print(f"v1: {len(old):,} unique texts | v2: {len(allte):,} tweets")
cmp.round(3)"""))
C.append(md("### 2.2 Label mix per split"))
C.append(code(r"""share = pd.DataFrame({s: d["mood"].value_counts(normalize=True) for s, d in [("train", train), ("validation", val), ("test", test)]}).reindex(ORDER)
ax = share.T.plot.bar(stacked=True, color=[PALETTE[c] for c in ORDER], figsize=(6, 3.6), rot=0)
for i, s in enumerate(share.columns):
    bottom = 0
    for c in ORDER:
        v = share.loc[c, s]; ax.text(i, bottom + v / 2, f"{v:.0%}", ha="center", va="center", color="white", fontsize=9); bottom += v
ax.set_ylabel("share of tweets"); ax.set_title("Mood mix by split (human labels)"); ax.legend(bbox_to_anchor=(1, 1))
save("2_2_label_mix"); plt.show()
RESULTS["class_share"] = share.round(4).to_dict()
share.round(3)"""))
C.append(md("### 2.3 Surface features by mood (train)"))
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
plt.tight_layout(); save("2_3_features_by_mood"); plt.show()
RESULTS["features_by_mood"] = by_mood.round(4).to_dict("index")
by_mood.round(3)"""))
C.append(md("### 2.4 Which words mark each mood? (log-odds vs the other two moods, words in ≥30 train tweets)"))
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
plt.tight_layout(); save("2_4_mood_words"); plt.show()
RESULTS["top_words"] = top_words
top_words"""))
C.append(md("### 2.5 Topic drift between train and test\nTweetEval was collected around topics; the test year (SemEval-2017) covers different topics than train. Words far more common in test than train show the drift."))
C.append(code(r"""cv = CountVectorizer(min_df=20, binary=True, token_pattern=r"(?u)\b[a-z][a-z']+\b").fit(pd.concat([train.clean, test.clean]))
ftr = np.asarray(cv.transform(train.clean).mean(axis=0)).ravel() + 1e-4
fte = np.asarray(cv.transform(test.clean).mean(axis=0)).ravel() + 1e-4
v = np.array(cv.get_feature_names_out())
drift = pd.Series(np.log(fte / ftr), index=v).sort_values()
test_only = drift.tail(12)[::-1]
print("Words much more common in TEST than train:", test_only.index.tolist())
oov = 1 - cv.transform(test.clean).sum() / CountVectorizer(token_pattern=r"(?u)\b[a-z][a-z']+\b").fit(test.clean).transform(test.clean).sum()
RESULTS["test_drift_words"] = test_only.index.tolist()
fig, ax = plt.subplots(figsize=(6, 3.6))
test_only[::-1].plot.barh(ax=ax, color="#3b6fb6"); ax.set_xlabel("log(test share / train share)"); ax.set_title("Topics new in the test set")
save("2_5_topic_drift"); plt.show()"""))
C.append(md("""**EDA takeaways**

1. **Old data was one community:** 87.5% of v1 texts contain "aws"; TweetEval has none. v1 labels were 65% neutral by lexicon, TweetEval 46% neutral by human annotators.
2. **Test is more negative than train** (32% vs 16% negative): a label shift the model must survive; always guessing "neutral" gives 48% on test.
3. **Surface features barely separate moods,** except "!" (33% of positive tweets vs 13% for the others) and "?" (less common in positive tweets). Length is ~19–20 words for every mood.
4. **Marker words are real mood words** (idiot, worst / amazing, congrats); neutral is marked by news and sports topics.
5. **Topic drift:** test words like bannon, melania, aleppo, fidel are rare in train (2016–17 politics), so the model meets many unseen topics."""))
C.append(md("## 3. Models\n\nFixed hyperparameters, no model selection (MLP 1×16 hidden units, 5 epochs); the validation split is unused and the test set is used once. Metrics: **accuracy** and **recall per mood** (share of each true mood the model catches)."))
C.append(code("""def scores(y, p):
    rec = recall_score(y, p, labels=ORDER, average=None, zero_division=0)
    return {"accuracy": accuracy_score(y, p), **{f"recall_{c}": r for c, r in zip(ORDER, rec)}}

# MLP on GPU (CUDA / Apple MPS): same architecture as sklearn's MLPClassifier in v1
# TF-IDF -> Linear(h) -> ReLU -> Linear(3); Adam lr 1e-3, batch 200, 5 epochs
import time, torch
DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
print("device:", DEVICE)
tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit(train.clean)
lab = {c: i for i, c in enumerate(ORDER)}


Xtr, Xva, Xte = (tfidf.transform(d.clean).astype(np.float32) for d in (train, val, test))  # sparse, kept on CPU
ytr = torch.tensor(train.mood.map(lab).to_numpy()).to(DEVICE)
print("TF-IDF features:", Xtr.shape[1])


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

    def predict_proba(self, texts):
        X = tfidf.transform(texts).astype(np.float32).tocsr()
        net.eval()
        with torch.no_grad():
            out = [torch.softmax(net(batch(X, np.arange(i, min(i + 2048, X.shape[0])))), 1).cpu() for i in range(0, X.shape[0], 2048)]
        return torch.cat(out).numpy()


mlp = TorchMLP()
RESULTS["mlp_device"] = DEVICE

rows = {"Baseline: always 'neutral'": scores(test.mood, np.full(len(test), "neutral"))}
for name, m in [(f"TF-IDF + MLP ({best_h})", mlp)]:
    rows[name + " train"] = scores(train.mood, m.predict(train.clean))
    rows[name + " test"] = scores(test.mood, m.predict(test.clean))
table = pd.DataFrame(rows).T.round(3)
RESULTS.update(mlp_hidden=best_h, mlp_epochs=5, scores=table.to_dict("index"))
table"""))
C.append(code("""fig, ax = plt.subplots(figsize=(5, 4.2))
for name, m in [("TF-IDF + MLP", mlp)]:
    p = m.predict(test.clean)
    ConfusionMatrixDisplay.from_predictions(test.mood, p, labels=ORDER, normalize="true", values_format=".2f", cmap="Purples", ax=ax, colorbar=False)
    ax.grid(False); ax.set_title(f"{name}: test acc {accuracy_score(test.mood, p):.2f}")
plt.tight_layout(); save("3_1_confusion"); plt.show()"""))
C.append(md("## 4. Errors: what the MLP gets wrong"))
C.append(code("""test = test.assign(pred=mlp.predict(test.clean))
wrong = test[test.mood != test.pred]
pd.set_option("display.max_colwidth", 140)
wrong.sample(10, random_state=SEED)[["text", "mood", "pred"]]"""))
C.append(md("## 5. Out-of-domain check: the AWS engagement dataset\n\nThis section also writes `data/aws_mood_pred.csv`: the MLP's mood for every AWS tweet, which Q2 and Q3 use as their Mood feature.\n\nThe v1 dataset is applied to the TweetEval-trained MLP. Its labels are a lexicon score, so the number below is **agreement with the lexicon**, not accuracy; a reliable number needs a hand-labelled sample."))
C.append(code("""p = hf_hub_download("haoxianc/paakhim10_tweets-and-engagement-metrics", "tweets-engagement-metrics.csv", repo_type="dataset", local_dir="data")
aws = pd.read_csv(p, low_memory=False).drop_duplicates("TweetID")
aws["text"] = aws["text"].astype(str)
# Export the human-trained mood for every AWS tweet: Q2 / Q3 use it instead of the lexicon score
proba = mlp.predict_proba(aws["text"].map(clean_text))
pd.DataFrame({"TweetID": aws["TweetID"].to_numpy(), "MoodScore": proba[:, 2] - proba[:, 0],
              "MoodPred": np.array(ORDER)[proba.argmax(1)]}).to_csv("data/aws_mood_pred.csv", index=False)
print("wrote data/aws_mood_pred.csv (MoodScore = P(positive) - P(negative), range -1..1)")
aws["lex"] = pd.cut(aws["Sentiment"], [-np.inf, -1e-9, 1e-9, np.inf], labels=ORDER).astype(str)
aws["clean"] = aws["text"].map(clean_text)
aws = aws.drop_duplicates("clean")
aws_share = float(aws.clean.str.contains(r"\\baws\\b").mean())
aws["pred"] = mlp.predict(aws.clean)
agree = float((aws.pred == aws.lex).mean())
print(f"{len(aws):,} unique AWS-dataset texts; {aws_share:.1%} contain the token 'aws'")
print(f"MLP vs lexicon label agreement: {agree:.3f}")
ct = pd.crosstab(aws.lex, aws.pred, normalize="index").reindex(index=ORDER, columns=ORDER).round(2)
RESULTS["aws_ood"] = {"texts": int(len(aws)), "share_with_aws_token": round(aws_share, 4), "agreement_with_lexicon": round(agree, 4),
                     "pred_share": aws.pred.value_counts(normalize=True).reindex(ORDER).round(4).to_dict()}
ct"""))
C.append(code("""json.dump(RESULTS, open("tweeteval_results.json", "w"), indent=2, default=float)
print(json.dumps(RESULTS["scores"], indent=1, default=float))"""))
C.append(md("""## 6. Summary

- **Data:** TweetEval Sentiment, human labels, general-topic tweets, official split (numbers in `tweeteval_results.json`).
- **Models:** TF-IDF + MLP, fixed hyperparameters, evaluated once on test, metric accuracy.
- **Out-of-domain:** on AWS tech tweets the model is compared with lexicon labels only; treat that as a sanity check.
- **Limits:** TweetEval tweets are 2013–2017, English only, topic-sampled for SemEval; no engagement columns, so *reach* questions (Q2/Q3) still use the AWS dataset and stay scoped to AWS-related tech Twitter."""))
nb = nbf.v4.new_notebook(); nb.cells = C
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "mood_tweeteval.ipynb")  # run from Final/
