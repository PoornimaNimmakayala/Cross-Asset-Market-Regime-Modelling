# Cross-Asset Market Regime Modelling

A December 2026 reconstruction of an earlier research concept; the original code, dataset and reported improvement are unavailable. This implementation does not claim to reproduce the earlier result.

## Research question
Can cross-asset volatility and dispersion identify market regimes and help discriminate future equity stress?

## Data and methodology
Seven US-listed ETF proxies (SPY, EFA, EEM, TLT, GLD, HYG, DBC), adjusted daily closes from Yahoo Finance, 2007–2025. Complete cases only. Features are the mean of 21-session annualised individual volatilities and the 21-session mean of annualised cross-sectional daily return dispersion. A three-state diagonal Gaussian HMM is fitted on observations before 2019, using five initialisations selected by training likelihood. Scaling uses training data only. States are ordered by fitted volatility; forward filtering uses only information through each observation. No test-period refitting.

The held-out period starts in 2019. An observable stress proxy is a SPY close at least 5% below the current close within the next 21 sessions. Compare high-state probability with raw rolling volatility and dispersion using ROC-AUC and average precision. These are stress discrimination metrics, not accuracy of latent state labels; the HMM is unsupervised.

## Run
`pip install -r requirements.txt`

`python analysis.py`

Alternatively supply a locally obtained adjusted close CSV with Date and seven ticker columns using `python analysis.py --prices your_prices.csv`. Do not redistribute raw data unless permitted by the provider.

## Outputs
Metrics, regime summary, transition matrix, and two charts in `results/`.

## Limitations
ETF selection, thresholds and split are research design choices, not validated optimal settings. Forward targets overlap and are serially dependent; metrics are descriptive, with no independent prospective validation or uncertainty intervals. Volatility states are not necessarily economic regimes. Data availability and provider adjustments can change. No trading profitability claim. Real-data execution pending at packaging; no empirical results are asserted.

## Empirical Results

The model was evaluated on 1,739 out-of-sample
observations, with a market stress event rate of 17.02%.

| Model | ROC-AUC | Average Precision |
|---|---:|---:|
| Hidden Markov Model | 0.6067 | 0.2322 |
| Rolling Volatility | 0.6113 | 0.2303 |
| Cross-Asset Dispersion | 0.6149 | 0.2388 |

## Key Findings

- The three-state Hidden Markov Model successfully converged during training.
- Cross-asset dispersion achieved the highest out-of-sample ROC-AUC and average precision.
- The HMM did not outperform simpler statistical baselines on ROC-AUC.
- The findings highlight the importance of benchmark selection and out-of-sample validation when evaluating complex financial models.

## Limitations and Future Research

- Predictive discrimination remains modest.
- Results depend on asset selection, feature construction and the definition of market stress.
- Future research could explore alternative regime specifications, walk-forward estimation and macroeconomic indicators.

## Research Status

Reconstructed and empirically evaluated in December 2026.
The results reflect the current implementation rather than the unrecovered original experiment.
