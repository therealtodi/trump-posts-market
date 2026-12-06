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

To run without an Alpaca account, the processed datasets in `data/processed/` (events, text
features, out-of-sample predictions) let the notebook rebuild every table and figure from the
modelling step onwards. To re-download prices, create a free Alpaca account and set
`APCA_API_KEY_ID` and `APCA_API_SECRET_KEY` as environment variables.

## Data sources

| Data | Source | Access |
|---|---|---|
| Truth Social posts, 20 Jan 2025 to 4 Dec 2026 | CNN archive, `ix.cnn.io/data/truth-social/truth_archive.csv` | public |
| 1-minute bars SPY, TLT, UUP, USO, VIXY | Alpaca Market Data API v2 | free account |
| VIX daily close | Yahoo Finance (`yfinance`) | public |
| 1-minute futures (ES1, TY1, DXY, CL1), robustness | Bloomberg terminal | licence; not redistributed |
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
