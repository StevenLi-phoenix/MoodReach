# MoodReach

**Can a model read a tweet's mood from its text?** Team MoodReach, NYU Tandon Career Hub Data Science Bootcamp, Fall 2026, Section 2.

## Answer

On **TweetEval Sentiment** (human-labelled tweets), **Logistic Regression** on bag-of-words counts and a small **neural network** on TF-IDF features predict negative / neutral / positive with about **58% accuracy** on the official test set, against 48% for always guessing "neutral".

| Test set (12,284 tweets) | Accuracy | Recall neg / neu / pos |
|---|---|---|
| Baseline: always "neutral" | 0.483 | 0.00 / 1.00 / 0.00 |
| Logistic Regression (bag of words) | **0.583** | 0.45 / **0.68** / 0.57 |
| Neural network (TF-IDF, 1 hidden layer, 16 units) | 0.575 | **0.49** / 0.61 / **0.62** |

- The network does not beat the linear model on accuracy; it trades neutral recall for more negative and positive recall.
- Both overfit: train accuracy 0.89 (LR) and 0.97 (network).

Numbers come from [`Final/tweeteval_results.json`](Final/tweeteval_results.json), written by the notebook.

## EDA highlights

- **Label shift:** the test set is 32% negative, train only 16%.
- **Surface features barely separate moods** except "!": 33% of positive tweets vs ~13% of the others. Every mood averages 19–20 words.
- **Marker words are real mood words** (idiot, worst / amazing, congrats); neutral tweets are marked by sports and celebrity topics.
- **Topic drift:** test words such as bannon, melania, aleppo are rare in train.
- **No leakage:** no cleaned text appears in both train and test; 32 duplicate texts dropped inside train.

## Data

[TweetEval](https://huggingface.co/datasets/cardiffnlp/tweet_eval), `sentiment` subset (SemEval-2017 Task 4A): 45,615 train / 2,000 validation / 12,284 test tweets. The notebook downloads it to `Final/data/`, which git ignores.

- **Cleaning:** decode literal `\uXXXX` escapes (5.6% of tweets), lowercase, links → `http`, @mentions → `@user`.
- **Models:** fixed hyperparameters, no model selection (LR: `CountVectorizer()` on raw text + `LogisticRegression(lbfgs, max_iter=1000)`, from `sentiment_logistic_regression_bootcamp.ipynb`; network 16 hidden units, Adam, batch 200, 5 epochs, trained on CUDA / Apple MPS when available). The test set is used once.

## Limitations

- English only, 2013–2017 tweets, collected around SemEval topics.
- Bag-of-words input ignores word order and sarcasm.
- No hyperparameter tuning, by design.

## Contents

- `Final/mood_tweeteval.ipynb`: the analysis (load and clean, EDA, Logistic Regression, neural network, comparison, summary).
- `Final/build_mood_tweeteval.py`: generates the notebook.
- `Final/sentiment_logistic_regression_bootcamp.ipynb`: the team's standalone Logistic Regression notebook (source of the LR section).
- `Final/figures/te/`: figures, numbered by notebook section.
- `Final/MoodReach_Final.pptx` / `.pdf`: the earlier hand-made deck, not yet updated to this scope.
- `Final/Investigation_Report.md`: requirements and the original plan.
- `Midterm-presentation/`: midterm EDA, figures and slides (Oct 29).

## Reproduce

```bash
uv venv .venv && source .venv/bin/activate
uv pip install datasets pandas numpy scikit-learn matplotlib seaborn jupyter huggingface_hub pyarrow torch nbformat
cd Final
python build_mood_tweeteval.py   # optional: regenerate the notebook
jupyter nbconvert --to notebook --execute --inplace mood_tweeteval.ipynb   # ~1 min
```

## Team

Vince Pamolarco, John Yun, Siddharth Srivastava, Steven Li
