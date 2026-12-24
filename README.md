# FRTB Sensitivities and Capital Charge Calculator

Author: Matteo Lagona

This project computes the capital requirement for market risk of a trading book with the sensitivities-based method of the Fundamental Review of the Trading Book (FRTB). It covers the delta, vega and curvature charges for interest rates, credit spreads, equities, commodities and exchange rates, and their aggregation in the three correlation scenarios. The parameters come from the text of the Basel Framework and are cited by paragraph.

It is a simplified framework for study purposes and is not suitable for regulatory reporting. The default risk charge, the residual risk add-on and the securitisations are not included, hence the results are lower than the full standardised approach.

## 1 Introduction

When considering the capital of a trading book the internal models of a bank do not represent the whole scope, rather it is a set of prescribed weights and correlations which decides how much a position costs. A trade that reduces the risk might increase the capital, with consequences in fields such as trading, risk management and treasury.

Given the need to understand where the requirement comes from we focus on a small book of 30 positions which can be followed by hand. Firstly, we compute the sensitivities with the definitions of the regulation. We then proceed to weight and aggregate them, and to measure with the curvature what the delta does not see. Later, we analyse which correlation scenario is binding, how much each position contributes and when a hedge is recognised. The formulas are in [METHODOLOGY.md](METHODOLOGY.md).

## 2 Data

The rules are the ones of chapter MAR21 of the Basel Framework, in the version published on 23 March 2026. All of them are stored in `configs/regulation.yaml`.

The book in `configs/book.yaml` is illustrative: quantities, strikes and implied volatilities are our assumptions, as well as the dividend yield of the Euro Stoxx 50. The market data refer to 17 December 2026 and are stored in `data/`, so that the analysis can be reproduced offline.

| Data | Source |
|---|---|
| Euro zero curve | European Central Bank, AAA sovereigns |
| Dollar zero curve | Constant maturity yields of the Treasury from FRED, converted to zero rates |
| Sterling zero curve | Overnight rate SONIA from FRED, applied to all maturities |
| Exchange rates | Reference rates of the European Central Bank |
| Shares, index, futures and their history from Apr. 2007 | Yahoo Finance |
| Corporate credit spreads | ICE BofA indices by rating from FRED, issuers are invented |
| Italian credit spread | Difference between the 10-year yields of Italy and Germany, average of Nov. 2026, European Central Bank |

Table 1: Sources of the market data.

## 3 Results

### 3.1 Capital requirement

| Risk class | Delta | Vega | Curvature | Total |
|---|---|---|---|---|
| Interest rates | 1.80 | 0.37 | 0.36 | 2.53 |
| Credit spreads | 2.35 | 0.00 | 0.00 | 2.35 |
| Equity | 0.83 | 0.20 | 0.53 | 1.55 |
| Commodity | 0.47 | 0.31 | 0.24 | 1.01 |
| Exchange rates | 1.40 | 0.21 | 0.25 | 1.86 |
| Total | 6.85 | 1.08 | 1.37 | 9.30 |

Table 2: Capital requirement in million euro with high correlations, the binding scenario.

The requirement is 9.30 million euro. The totals of the medium and of the low scenario are 9.26 and 9.18 million, so the choice of the scenario changes the result by only 1.2%. This is however the sum of effects with opposite signs: higher correlations increase the delta charges of the directional positions and reduce the charges where the positions offset each other, as displayed in Figure 1.

![Figure 1](results/figures/scenario_differences.png)

Figure 1: Difference of each charge from the scenario with medium correlations.

Alone the five desks would need 14.64 million, 5.34 more than the whole book. The FX desk would need 3.34 million, but inside of the book it has a negative contribution of -0.92 million because it sells the dollars bought by the others.

### 3.2 Curvature

For a sold option the delta and the curvature charges sum exactly to the loss in the regulatory shock. The call on AAPL has a delta charge of 627 thousand euro and loses 1.17 million if the stock rises by 50%, thus the curvature adds the remaining 543 thousand. The approximation with the gamma would overstate the latter by 38%.

For a bought option the same cannot be stated. The put on the Euro Stoxx 50 is worth 137 thousand euro, which is also the most it can lose, but alone it would need 301 thousand for delta and vega. The negative curvature is floored at zero and is only useful to offset the one of other options.

### 3.3 Hedges

![Figure 2](results/figures/hedges.png)

Figure 2: Delta charge of a position with a hedge of growing size, divided by the weighted sensitivity of the position.

From Figure 2 we can see that a hedge is recognised only for what the correlation allows. Selling sterling against the same amount of dollars reduces the delta charge by 11% with medium correlations and by 29% with the high ones, but increases it by 5% with the low ones. For AAPL against JPM the hedge of the same size increases the charge in all the scenarios, from 17% to 28%, since the correlation between two stocks of the same bucket is only 25%. For WTI against Brent the charge goes to zero in the high scenario.

### 3.4 Risk weights against history

We compare the risk weights with the expected shortfall at 97.5% of the single risk factors, scaled to the liquidity horizon. Over the full sample all the eleven weights are higher. In the worst year of each series the weight is still higher for seven of them, while the index (26% against 15%) and Brent (66% against 35%) exceed it by a wide margin. A comparison for the whole book would need the history of volatilities and credit spreads and was not done.

These results indicate that the requirement depends on the correlations as much as on the weights. For a risk manager the practical takeaway is not to look only at the total, but rather at which scenario is binding and at how a trade changes each of the three.

## 4 Limitations

The total is only the sensitivities-based component of the standardised approach. For the corporate bonds the default risk charge might be relevant. Inflation, cross-currency basis and equity repo rates are excluded, and each currency has a single curve. The implied volatilities are assumptions, therefore vega and curvature depend on them. The euro and dollar curves come from government bonds and not from swaps, which overstates or understates the value of the swaps by the difference between the two. All the options are valued as European. The bucket of the FX vega is our interpretation of the text, and the local rules of each jurisdiction may differ from the ones of Basel. Further studies might find useful to include the default risk charge or a comparison with the internal models approach.

## 5 Repository Structure

```
├── configs/
│   ├── config.yaml
│   ├── book.yaml
│   └── regulation.yaml
├── data/
├── notebooks/
├── results/
├── src/frtb_sbm/
│   ├── pricing.py, market.py, instruments.py
│   ├── sensitivities.py
│   ├── regulation.py
│   ├── aggregation.py, capital.py
│   ├── analysis/
│   └── visualization/
├── tests/
└── METHODOLOGY.md
```

| Notebook | Content |
|---|---|
| `01_book_and_sensitivities.ipynb` | Book, market data, delta and vega |
| `02_delta_and_vega_step_by_step.ipynb` | Calculation by hand for equity, summary for the others |
| `03_curvature.ipynb` | Curvature against full valuation and gamma |
| `04_total_capital.ipynb` | Scenarios, contributions, hedges and risk weights |

Table 3: Notebooks, to be read in order.

The 62 tests compare the code with independent values: examples worked by hand, the formulas in the footnotes of the regulation, explicit sums, closed forms and `QuantLib` for the option formulas.

## 6 How to Use the Package

```python
from frtb_sbm.workspace import load_workspace

workspace = load_workspace()
capital = workspace.calculator.capital()
capital.total, capital.binding
capital.components

workspace.sensitivities.delta
workspace.calculator.breakdown("Equity", "Delta", "medium").buckets
workspace.calculator.capital(workspace.calculator.selection(["AAPL shares", "AAPL call Jun. 2027"])).total
```

A different book only requires changing `configs/book.yaml`.

## 7 How to Run

The project requires Python 3.10 or later. The folder should be opened on its own and not from a parent folder which contains other projects, as otherwise the editor might not find the virtual environment.

The simplest way is VS Code, which also works when `python` is not available in the terminal. After opening the folder, run "Python: Create Environment" from the command palette (`Ctrl+Shift+P`), choose Venv and then `requirements-dev.txt` as the dependency file. The environment `.venv` has to be selected as the kernel of the notebooks.

Alternatively from the terminal:

```bash
python -m venv .venv
source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
pytest tests/ -v
jupyter notebook notebooks
```

Each notebook takes less than one minute. Running `python -m frtb_sbm.data` downloads the market data again and overwrites the snapshot. All the parameters are in `configs/`.

## References

[1] Basel Committee on Banking Supervision (2019). Minimum capital requirements for market risk. Bank for International Settlements.

[2] Basel Committee on Banking Supervision (2026). Basel Framework, MAR21: Standardised approach: sensitivities-based method. Bank for International Settlements.

[3] Black, F. (1976). The pricing of commodity contracts. Journal of Financial Economics.

[4] Garman, M. B., & Kohlhagen, S. W. (1983). Foreign currency option values. Journal of International Money and Finance.

[5] Svensson, L. E. O. (1994). Estimating and interpreting forward interest rates: Sweden 1992-1994. NBER Working Paper.

[6] Tasche, D. (2007). Capital allocation to business units and sub-portfolios: the Euler principle. arXiv.
