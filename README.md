# Trading the Truth

**Can AI help ordinary investors read Trump's market-moving posts?**

**Francescopio Todisco** · Master in Finance (MiF AG-1), IE Business School
Capstone project, AI for Finance, December 2026 · Type A: free application

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/therealtodi/trump-posts-market/blob/main/capstone.ipynb)

---

## Summary

Presidential posts on Truth Social can move US markets within minutes, and since August 2026
trading firms can pay for early access to them. This project asks whether an ordinary investor can
use AI to anticipate which posts cause market turbulence. It matches 7,673 posts (January 2025 to
December 2026, grouped into 3,588 events) with one-minute prices of five ETFs and, from June 2026,
Bloomberg futures around the clock. Language models read each post; machine-learning models predict
whether the next 30 minutes will bring an abnormally large move; a simple rule halves equity
exposure after an alert and is evaluated net of costs. Everything is out of sample.

## Key results

| Question | Answer | Evidence |
|---|---|---|
| Does the average post move markets? | No | Large 30-minute S&P 500 moves: 6.3% after posts, 6.3% at random times |
| Do policy announcements? | Yes, within a minute | Volatility 3.1× normal in the minute of the post; large Treasury moves 2.2× more frequent (significant) |
| How much is speed worth? | Most of the move | Acting 1 minute late forgoes about 40% of the abnormal equity move, 2 minutes about 60% |
| Is the effect stable? | No | Announcements with large moves: 14.6% (2025 H1), 13.6% (2026 H1), 0 of 27 (2026 H2), overnight too |
| Can AI predict turbulence? | Yes, from the market | Random forest AUC 0.77; logit on market state alone 0.71 (difference not significant); text only 0.40 |
| Is it worth money? | No | De-risking on alerts lowers the Sharpe ratio from 1.50 to 1.18 net of costs; trading the tone wins 49% of the time |
| Robust to futures and overnight? | Yes | Bloomberg futures vs ETF on the same events: correlation 0.996; no reaction to posts, day or night |

The value of a post lies in speed, not in reading it with AI: the edge belongs to whoever reads first.

![Figure 3: abnormal one-minute volatility of the S&P 500 ETF around posts and random times](figures/figure3_event_path.png)

## Where AI is used

1. **Language models read the text.** Pre-2025 models turn each post into numbers: MiniLM sentence
   embeddings (reduced with PCA inside each training set), FinBERT tone, an announcement detector
   (policy-action dictionary plus cosine similarity to prototype sentences) and K-means themes.
2. **Machine learning predicts turbulence.** Random forest, XGBoost and a small neural network
   estimate the probability of a large move from the text features and the market state, against
   logistic-regression benchmarks, with expanding-window walk-forward validation and a one-day embargo.

## Reproduce the results

**Google Colab (recommended, no account or key needed):** click the badge above and select
*Runtime > Run all*. The notebook clones this repository, installs the requirements and regenerates
every table, figure and number of the manuscript in about 10 minutes on a free CPU.

**Locally:**

```bash
git clone https://github.com/therealtodi/trump-posts-market.git
cd trump-posts-market
pip install -r requirements.txt
python -m src.pipeline
```

- The repository contains a frozen copy of the inputs (`data/raw/`: the post archive downloaded on
  6 December 2026, one-minute Alpaca prices and the VIX), so every run gives identical results.
- The deterministic outputs of the two language models are cached in `data/processed/`;
  set `RECOMPUTE_TEXT=1` to recompute them (about 20 extra minutes on CPU).
- To download prices again, delete `data/raw/prices_*.parquet` and set `APCA_API_KEY_ID` and
  `APCA_API_SECRET_KEY` from a free Alpaca account.
- The Bloomberg file is licensed and not redistributed: the pipeline skips that step when the file
  is absent, and its results are stored in `tables/bloomberg_*` and Figure 8.
- Tested with Python 3.13 (pandas 3.0, scikit-learn 1.9, XGBoost 3.4, transformers 5.26, torch 2.15)
  and on Google Colab's default runtime (end to end in about 10 minutes).

## From the manuscript to the code

Every table and figure of the manuscript is written by `python -m src.pipeline` (or the notebook)
under the same number. Section 3 of the notebook recomputes the key numbers quoted in the text.

| Manuscript | Output file | Produced by |
|---|---|---|
| Table 1. Large-move rate after posts and at random times | `tables/table1_large_moves.csv` | `analysis.event_tests`, `pipeline.manuscript_tables` |
| Table 2. Out-of-sample model performance | `tables/table2_model_performance.csv` | `models.walk_forward`, `models.score_table` |
| Table 3. SPY managed with alerts | `tables/table3_backtest.csv` | `backtest.run`, `backtest.stats` |
| Figure 1. Workflow and AI components | `figures/figure1_pipeline.png` | `plots.pipeline_diagram` |
| Figure 2. Three largest S&P 500 reactions | `figures/figure2_largest_reactions.png` | `plots.examples` |
| Figure 3. Abnormal volatility around posts | `figures/figure3_event_path.png` | `plots.event_path` |
| Figure 4. Large moves by half-year | `figures/figure4_decay.png` | `plots.decay_by_half_year` |
| Figure 5. ROC curves and calibration | `figures/figure5_roc_calibration.png` | `plots.roc_calibration` |
| Figure 6. Group permutation importance | `figures/figure6_importance.png` | `models.interpret`, `plots.importance` |
| Figure 7. Backtest, net of costs | `figures/figure7_backtest.png` | `plots.backtest_plot` |
| Figure 8. Bloomberg futures, day and night | `figures/figure8_bloomberg.png` | `bloomberg.run`, `plots.bloomberg_plot` |
| Figures C1 and C2 (Annex C) | `figures/figureC1_topics.png`, `figures/figureC2_shap.png` | `plots.topic_bars`, `plots.shap_summary` |
| Numbers in the text | `results.json` and `tables/*.csv` | `pipeline.main` |

## Repository structure

```
capstone.ipynb        one-click reproduction (Colab)
results.json          every number quoted in the manuscript
src/
  config.py           all parameters: sample, assets, horizons, thresholds, costs, models
  data_posts.py       download, clean and group posts into events            (Section 2.1)
  data_prices.py      Alpaca one-minute prices, VIX                         (Section 2.1)
  events.py           volatility-normalised reactions, placebo times        (Section 2.2)
  text_features.py    dictionaries, FinBERT tone, MiniLM embeddings         (Section 2.3)
  models.py           logit, random forest, XGBoost, neural net; walk-forward, bootstrap, importance (Section 2.4)
  backtest.py         de-risking rule, benchmarks, Sharpe, drawdown, turnover (Section 2.5)
  analysis.py         event tests, extended hours, decay, value of speed, early access (Section 3.1)
  bloomberg.py        futures around the clock, robustness                   (Section 3.4)
  plots.py            figures
  pipeline.py         runs everything and writes tables/, figures/, results.json, Tables 1 to 3
tables/               every table, as CSV
figures/              every figure, as PNG
data/raw, data/processed   frozen inputs and cached language-model outputs
```

## Data sources

| Data | Source | Access |
|---|---|---|
| Truth Social posts, 20 Jan 2025 to 4 Dec 2026 | CNN archive, `ix.cnn.io/data/truth-social/truth_archive.csv` | public |
| One-minute bars: SPY, TLT, UUP, USO, VIXY | Alpaca Market Data API v2 (SIP feed) | free account |
| VIX daily close | Yahoo Finance (`yfinance`) | public |
| One-minute futures and indices: ES1, TY1, DXY, CL1, VIX (Jun to Dec 2026) | Bloomberg terminal, Excel add-in | licensed, not redistributed |
| Language models | `all-MiniLM-L6-v2` (2021), `ProsusAI/finbert` (2019), Hugging Face | public |

## Safeguards against look-ahead bias

- Prices are stamped at the end of each one-minute bar, and the investor acts one minute after the post.
- Likes, replies and reposts are excluded, because they are counted after publication.
- The language models were trained before the sample starts, so they cannot remember market reactions.
- Expanding-window walk-forward validation with a one-day embargo; PCA, medians and alert thresholds
  are fitted on training data only; hyperparameters are tuned on a validation fold before each test month.

## Use of generative AI

The author used Claude (Anthropic) to help design and debug the code and to draft the text, as
acknowledged in Annex A of the manuscript. The author ran every analysis, checked every result and
made the design and interpretation choices.

## Citation

Todisco, F. (2026). *Trading the Truth: Can AI Help Ordinary Investors Read Trump's Market-Moving
Posts?* Capstone project, AI for Finance, Master in Finance, IE Business School.
