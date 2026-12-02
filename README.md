# Group BK Portfolio Simulator

Streamlit backtest for the Global Defensive Multi-Asset Portfolio. Choose one of the four short/long moving-average pairs from the Group BK notebook. The default pair is 50/200. Compare the resulting portfolio against equal-weight VT/BND/GLD and 60% VT / 40% BND benchmarks over the same USD history.

The dashboard also shows ETF and cash weights, signal switches, turnover and trading costs, benchmark-relative metrics, rolling 252-session risk and performance, and calendar-year returns. The sensitivity tables compare all four SMA pairs at 10 basis points and the 50/200 baseline at 0, 10, 25 and 50 basis points.

Team Members

Rodrigo Carvalho — 62487

Afonso Nobre — 62474

Tiago Sá — 78344

João Cardoso — 62478

Vasco Sousa Coutinho - 62453

Tommaso Marcello Vantaggiato - 73265


## Live Application

Current version

Application: [Open the live Streamlit app](https://group-bk-portfolio-simulator.streamlit.app/).

## Run locally

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The app reads Yahoo Finance adjusted closes and FRED DGS3MO, so the first run needs internet access. It uses 2009 as warm-up and evaluates from the 31 December 2009 close through the 31 December 2025 close. Data providers can revise historical observations, so a fresh download may produce minor differences from saved notebook results.

## Run tests

```sh
python -m unittest discover -s tests -v
```

The tests use generated prices and mocked provider responses so they can run without network access after installation.

## Deploy on Streamlit Community Cloud

The live app deploys from this GitHub repository's `main` branch with `app.py` as the entry point in [Streamlit Community Cloud](https://share.streamlit.io/). Use Python 3.12. No app secrets are required. GitHub and Streamlit access can be granted to reviewers through the respective sharing settings.

## Notebook conventions

The portfolio targets one-third in each ETF when its short SMA exceeds its long SMA. Unallocated capital earns the previous trading session's available Treasury yield, scaled to a daily return. All portfolios rebalance at the last common monthly close using the prior close's strategy signal. New weights apply to the next return, and the model charges 10 basis points on two-way ETF turnover at rebalance. Initial formation and the final close carry no trading costs.
