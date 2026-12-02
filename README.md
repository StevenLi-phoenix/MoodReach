# MoodReach

**Can a model read a tweet's mood from its text?** Team MoodReach, NYU Tandon Career Hub Data Science Bootcamp, Fall 2026, Section 2.

## Answer

On 99,999 real tweets (Jan–Apr 2016), **TF-IDF + MLP** predicts whether a tweet is negative, neutral or positive with **88% accuracy** on unseen tweets, against 65% for always guessing "neutral".

| | Accuracy |
|---|---|
| Baseline: always "neutral" (test) | 0.654 |
| TF-IDF + MLP (train) | 0.975 |
| TF-IDF + MLP (test) | **0.881** |

- Neutral and positive tweets are read well (95% and 81% correct); only half of the negative tweets are caught.
- Train accuracy is well above test accuracy, so the network partly memorizes its training tweets.

Numbers come from [`Final/results.json`](Final/results.json), written by the notebook.

## EDA highlights

- **Imbalanced labels:** 67% neutral, 27% positive, 6% negative.
- **Marker words are not only mood words.** Next to "failure", "kudos" and "congratulations", the strongest cues include non-English words ("zoeken", "olacak"), job-board templates ("awsrecruiting", "jobsearch") and brand names. Accounts that repeat one template tie all of its words to one mood.
- **Mood barely moves with time or place:** 24–30% positive on any weekday, 25–33% in any of the 8 largest countries.
- **39% of tweets repeat another tweet's text.** We keep one copy of each text so the test set holds only unseen texts.

## Data

[Tweets and Engagement Metrics](https://huggingface.co/datasets/haoxianc/paakhim10_tweets-and-engagement-metrics) (MIT; Kaggle original by Paakhi Maheshwari): 102,062 tweets with text, a lexicon sentiment score, country, weekday and hour. The notebook downloads it to `Final/data/`, which git ignores.

- **Label:** the lexicon score binned into negative (< 0), neutral (= 0) and positive (> 0).
- **Cleaning:** dropped 2,063 duplicate tweet IDs, then repeated texts (61,497 unique texts remain); links and @mentions are replaced by placeholders.
- **Split:** 80% train / 20% test, stratified by mood.

The midterm used a 732-row Kaggle set that looked synthetic; section 2.1 of the final notebook shows why we left it.

## Limitations

- The labels come from a word lexicon, not from people, so the model learns the lexicon.
- Bot templates, brand names and foreign words act as mood cues, so part of the accuracy may come from recognizing accounts and languages.
- Tech-heavy topics (AWS and cloud), 2016 data, and a bag-of-words model that cannot see sarcasm or longer negations.

## Contents

- `Final/final_analysis.ipynb`: the analysis (load and clean, EDA, TF-IDF + MLP, limitations, summary).
- `Final/figures/`: figures, numbered by notebook section.
- `Final/results.json`: every number above.
- `Final/Investigation_Report.md`: requirements, dataset decision and the original (broader) plan.
- `Final/MoodReach_Final.pptx` / `.pdf`, `Final/make_slides.py`: the earlier deck on reach, not yet updated to this scope.
- `Midterm-presentation/`: midterm EDA, figures and slides (Oct 29).

## Reproduce

```bash
uv venv .venv && source .venv/bin/activate
uv pip install pandas numpy scikit-learn matplotlib seaborn jupyter huggingface_hub
cd Final
jupyter nbconvert --to notebook --execute --inplace final_analysis.ipynb   # ~12 min on a laptop CPU, mostly the MLP
```

## Team

Vince Pamolarco, John Yun, Siddharth Srivastava, Steven Li
