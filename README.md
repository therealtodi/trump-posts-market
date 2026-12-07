# Trading the Truth

**Can AI help ordinary investors read Trump's market-moving posts?**
Capstone project, AI for Finance (MiF AG-1, IE Business School). Type A: free application.

The project measures how US markets react, minute by minute, to Donald Trump's Truth Social posts.
It then trains machine-learning models to predict, at the moment a post appears, whether it will
cause an abnormally large move in the next 30 minutes, and tests whether an investor who
temporarily halves equity exposure after an alert improves risk-adjusted returns net of costs.

## Run it

```bash
git clone <this repository>
cd trump-posts-market
pip install -r requirements.txt
python -m src.pipeline alpaca        # full run with 1-minute prices from Alpaca
```

Or open `capstone.ipynb` in Google Colab and run all cells. The notebook clones the repository,
installs the requirements and reproduces every table and figure of the manuscript.

No account is needed: the repository contains a frozen copy of the inputs used in the paper
(`data/raw/`: the post archive downloaded on 6 December 2026 and 1-minute prices from Alpaca), so
the run is exactly reproducible. To re-download prices instead, delete `data/raw/prices_*.parquet`,
create a free Alpaca account and set `APCA_API_KEY_ID` and `APCA_API_SECRET_KEY`.
Runtime: about 10 minutes on a free Colab CPU (verified on 6 December 2026). The outputs of the two pre-trained language models are cached in
`data/processed/` (deterministic; set `RECOMPUTE_TEXT=1` to recompute them, about 20 extra minutes on CPU).

## Main results

- On average a post does not move markets: in regular hours, large 30-minute moves in the S&P 500 ETF
  are as frequent after posts as at random times (6.3% vs 6.3%).
- Announcement-like posts (concrete policy actions: tariffs, pauses, sanctions, deals) are the
  exception: large-move rates are 1.4 times the random rate for equities and 2.2 times for long
  Treasuries (95% interval excludes zero for Treasuries), and abnormal volatility triples in the
  first minute (Figure 2). The effect is concentrated in 2025 H1 and 2026 H1 and vanishes in 2026 H2.
- Value of speed (`tables/value_of_speed.csv`): acting one minute after an announcement-like post
  forgoes about 40% of the abnormal equity move (60% after two minutes). After paid early access
  began (1 August 2026), the Treasury move in the minute of the post is unchanged while the next
  30 minutes show none (`tables/early_access_split.csv`; 23 events, suggestive only).
- Predicting turbulence: the state of the market just before the post (recent volatility, VIX)
  gives an out-of-sample AUC of 0.71. Adding text does not improve it significantly; text-only
  models fail out of sample (AUC 0.40), a sign of overfitting to regime-specific topics.
- Economic value: cutting equity exposure for 30 minutes after alerts lowers the Sharpe ratio
  (1.50 to 1.18 for the model, 1.44 for a simple announcement rule) because flagged windows were,
  on average, rebounds. Trading the direction of the move is not profitable.
- Bloomberg check (June to December 2026, futures around the clock, 605 events, 61% outside US
  regular hours): 30-minute returns of the S&P 500 future and of SPY correlate at 0.996 on the
  same events, validating the ETF data; no market shows abnormal moves after posts, overnight included.

## Data sources

| Data | Source | Access |
|---|---|---|
| Truth Social posts, 20 Jan 2025 to 4 Dec 2026 | CNN archive, `ix.cnn.io/data/truth-social/truth_archive.csv` | public |
| 1-minute bars SPY, TLT, UUP, USO, VIXY | Alpaca Market Data API v2 | free account |
| VIX daily close | Yahoo Finance (`yfinance`) | public |
| 1-minute futures and indices (ES1, TY1, DXY, CL1, VIX), June to December 2026, robustness | Bloomberg terminal (Excel add-in, BDH intraday bars) | licence; raw file not redistributed, results in `tables/bloomberg_*` |
| Text models | `all-MiniLM-L6-v2` (2021), `ProsusAI/finbert` (2019), Hugging Face | public |

## Structure

```
src/config.py         every parameter (sample, horizons, thresholds, costs)
src/data_posts.py     download, clean, group posts into events
src/data_prices.py    Alpaca / Bloomberg / Yahoo loaders, same output format
src/events.py         returns, volatility-normalised z-scores, placebo times, event-study path
src/text_features.py  style, topic flags, FinBERT tone, MiniLM embeddings
src/models.py         logit / random forest / XGBoost, walk-forward with embargo, bootstrap, importance
src/backtest.py       de-risking rule, benchmarks, event-window risk, directional test
src/plots.py          figures
src/pipeline.py       runs everything, writes tables/, figures/, results.json
```

## Design choices against look-ahead bias

- Prices are stamped at the end of each 1-minute bar, and the investor acts one minute after the post.
- Engagement counts (likes, replies, reposts) are excluded because they are measured after publication.
- The language models were trained before the sample starts, so they cannot remember market reactions.
- Expanding-window walk-forward validation with a one-day embargo. PCA and alert thresholds are fitted on training data only.

## Use of generative AI

Code and text were developed with the assistance of Claude (Anthropic). Every result was run and
checked by the author. See Annex A of the manuscript.
