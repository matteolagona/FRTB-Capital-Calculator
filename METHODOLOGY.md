# Methodology

This document contains the formulas implemented in `src/frtb_sbm/`, with the paragraphs of the Basel Framework they come from. The notebooks refer to it instead of repeating the derivations. The references are at the end of the [README](README.md).

## 1. Source and Scope

The rules are the ones of chapter MAR21 of the Basel Framework, in the version published on 23 March 2026 and in force since 1 January 2023. It contains the standard of the Basel Committee of January 2019 with the later answers to the questions of the banks. One difference matters here: in the 2019 document the curvature shock uses the largest delta weight of the risk class, while in the current text it is the largest one of the bucket (MAR21.99). We use the latter. All the parameters are in `configs/regulation.yaml` and each table has its paragraph next to it. The local versions of the rules, such as the European and the American ones, may differ and were not considered.

| Included | Excluded |
|---|---|
| General interest rate risk (GIRR), credit spread risk of non-securitisations (CSR), equity, commodity, and FX | Securitisations, with and without the correlation trading portfolio |
| Delta, vega, and curvature | Default risk charge and residual risk add-on |
| One risk-free curve per currency, one bond curve per issuer | Inflation, cross-currency basis, more curves in one currency, bond-CDS basis |
| Equity spot prices | Equity repo rates |
| Commodity prices by maturity | Delivery location of the commodities |

Table 1: Scope of the implementation.

The standardised approach is the sum of the sensitivities-based method, the default risk charge and the residual risk add-on (MAR20.4), so the results are only the first of the three components. For a book with corporate bonds the second would not be negligible. The repo rate has a weight equal to 1% of the one of the spot price (MAR21.77) and its sensitivity is the one of the forward multiplied by the maturity, thus for options up to one year it would add around 1% of the weighted delta.

## 2. Market and Pricing

### 2.1 Curves

Zero rates $z(t)$ are continuously compounded, defined on the ten tenors of MAR21.8 and interpolated linearly, with constant values outside. An issuer has a spread $s(t)$ defined on the five tenors of MAR21.9:

```math
D(t) = e^{-(z(t) + s(t)) \, t}
```

The euro curve uses the Svensson parameters of the ECB (Svensson, L. E. O. 1994). For the dollar we solve for the zero rates which give back the par yields of the Treasury, with coupons every six months. The par yield at 15 years is not published and is interpolated between 10 and 20. For sterling the overnight rate is used at every tenor.

### 2.2 Instruments

| Instrument | Value |
|---|---|
| Bond | Discounted cash flows with the curve and the spread of the issuer, coupons included |
| Swap | $`N (1 - D(T) - K \sum_i D(i))`$ for the payer of the fixed rate, with annual payments |
| Swaption | Normal model of Bachelier on the forward swap rate |
| Equity option | Black-Scholes with a continuous dividend yield |
| FX forward and option | Covered interest parity and Garman-Kohlhagen |
| Commodity future and option | Change of the futures price, model of Black |

Table 2: Pricing of the instruments.

All the options are European, also the ones which on the market are American. The normal model for swaptions is allowed by MAR21.28, which requires the lognormal one for equities, commodities and exchange rates. The value is converted to euro, therefore each instrument in a foreign currency also has an exchange rate risk.

## 3. Sensitivities

### 3.1 Delta

| Risk class | Risk factor | Shift | Paragraph |
|---|---|---|---|
| GIRR | Zero rate at each tenor | 0.0001 | MAR21.8, MAR21.19 |
| CSR | Credit spread at each tenor | 0.0001 | MAR21.9, MAR21.20 |
| Equity | Spot price | 1% | MAR21.12, MAR21.21 |
| Commodity | Price at each tenor | 1% | MAR21.13, MAR21.23 |
| FX | Exchange rate against the euro | 1% | MAR21.14, MAR21.24 |

Table 3: Risk factors and shifts of the delta.

```math
s_k = \frac{V(x_k + \text{shift}) - V(x_k)}{\text{shift}}
```

The shift is applied in one direction only and the implied volatility does not change ("sticky strike", MAR21.27). For an option with cash gamma $`\Gamma = S^2 \, \partial^2 V / \partial S^2`$ the result is then close to $`S \, \partial V / \partial S + 0.005 \, \Gamma`$. A shift at one tenor decreases linearly to zero at the two adjacent ones, hence the sum over the tenors is the sensitivity to a parallel move.

### 3.2 Vega

```math
s_k = \sigma \, \frac{\partial V}{\partial \sigma}
```

It is computed with a central difference and split linearly between the two closest option maturities of 0.5, 1, 3, 5 and 10 years, for swaptions also between the residual maturities of the swap (MAR21.8, MAR21.25). For exchange rates we use one bucket for each currency pair, since the risk factor is the volatility of the pair and the text does not give a more specific rule. This is our interpretation.

### 3.3 Curvature

Only for the instruments with optionality (MAR21.2), with $`x_k^{\pm}`$ the factor after the shock (MAR21.5):

```math
CVR_k^{+} = -\sum_i \left( V_i(x_k^{+}) - V_i(x_k) - RW_k \, s_{ik} \right), \qquad CVR_k^{-} = -\sum_i \left( V_i(x_k^{-}) - V_i(x_k) + RW_k \, s_{ik} \right)
```

where $`s_{ik}`$ is the same delta of section 3.1, summed over the tenors. The shock is relative for equities, exchange rates and commodities and a parallel shift for the curves. For the options between two currencies different from the euro the FX values are divided by 1.5 (MAR21.98).

## 4. Aggregation

### 4.1 Delta and vega

With $`WS_k = RW_k \, s_k`$ and net sensitivities (MAR21.4):

```math
K_b = \sqrt{\max\left(0, \; \sum_k WS_k^2 + \sum_k \sum_{l \neq k} \rho_{kl} \, WS_k \, WS_l \right)}, \qquad \text{Charge} = \sqrt{\sum_b K_b^2 + \sum_b \sum_{c \neq b} \gamma_{bc} \, S_b \, S_c}
```

where $`S_b = \sum_k WS_k`$. If the quantity under the second root is negative, the alternative specification is used:

```math
S_b = \max\left( \min\left( \sum_k WS_k, \; K_b \right), \; -K_b \right)
```

For the "other sector" buckets of credit and equity $`K_b = \sum_k |WS_k|`$ (MAR21.56, MAR21.79).

### 4.2 Curvature

```math
K_b^{\pm} = \sqrt{\max\left(0, \; \sum_k \max(CVR_k^{\pm}, 0)^2 + \sum_k \sum_{l \neq k} \rho_{kl} \, CVR_k^{\pm} \, CVR_l^{\pm} \, \psi(CVR_k^{\pm}, CVR_l^{\pm}) \right)}
```

$`K_b = \max(K_b^{+}, K_b^{-})`$ and $S_b$ is the sum of the $CVR$ of the selected side. If the two are equal the side with the larger sum is selected. The function $\psi$ is 0 when both arguments are negative and 1 otherwise, and across the buckets:

```math
\text{Charge} = \sqrt{\max\left(0, \; \sum_b K_b^2 + \sum_b \sum_{c \neq b} \gamma_{bc} \, S_b \, S_c \, \psi(S_b, S_c) \right)}
```

The correlations are the squares of the delta ones, without the dimensions of tenor and basis (MAR21.100, MAR21.101).

### 4.3 Scenarios and total

| Scenario | Correlation |
|---|---|
| Low | $`\max(2\rho - 1, \; 0.75 \rho)`$ |
| Medium | $\rho$ |
| High | $`\min(1.25 \rho, \; 1)`$ |

Table 4: Correlation scenarios (MAR21.6), the same for $\gamma$. For curvature they are applied after the square.

The charges of all risk classes and measures are summed for each scenario and the requirement is the largest of the three sums (MAR21.7).

## 5. Parameters

| Parameter | Value | Paragraph |
|---|---|---|
| GIRR delta weights | From 1.7% at 0.25 years to 1.1% from 5 years on | MAR21.42 |
| Division by $\sqrt{2}$ | EUR, USD, GBP, AUD, JPY, SEK, CAD and the reporting currency | MAR21.44 |
| GIRR correlations | Table of the text, equal to $`\max(e^{-0.03 \lvert T_k - T_l \rvert / \min(T_k, T_l)}, \; 40\%)`$ rounded; 50% across currencies | MAR21.46, MAR21.50 |
| CSR buckets and weights | 18 buckets, from 0.5% to 12% | MAR21.51, MAR21.53 |
| CSR correlations | 35% between names (80% for indices), 65% between tenors; across buckets rating and sector | MAR21.54 to MAR21.57 |
| Equity buckets and weights | 13 buckets, from 15% to 70% | MAR21.72, MAR21.77 |
| Equity correlations | From 7.5% to 25% between names (80% for indices); 15%, 45% and 75% across buckets | MAR21.78, MAR21.80 |
| Commodity weights | 11 buckets, from 20% to 80% | MAR21.82 |
| Commodity correlations | From 15% to 95% between commodities, 99% between tenors; 20% across buckets | MAR21.83, MAR21.85 |
| FX | 15%, divided by $\sqrt{2}$ for the main pairs and their crosses; 60% across currencies | MAR21.87 to MAR21.89 |
| Vega weights | $`\min(55\% \sqrt{LH / 10}, \; 100\%)`$: 77.78% for large companies and indices, 100% for the rest | MAR21.92 |
| Vega correlations | $`e^{-0.01 \lvert T_k - T_l \rvert / \min(T_k, T_l)}`$ by the delta correlation, or by the same term on the underlying maturity | MAR21.93 to MAR21.95 |
| Curvature shocks | Largest delta weight of the bucket | MAR21.98, MAR21.99 |

Table 5: Parameters and their paragraphs.

The tables were compared number by number with the text of the regulation after being written.

## 6. Analysis

### 6.1 Contributions

The capital $C$ is homogeneous of degree one in the size of the positions, hence with the Euler principle (Tasche, D. 2007):

```math
C = \sum_i w_i \frac{\partial C}{\partial w_i}, \qquad w_i = 1
```

The derivatives are central differences with a step of 0.0001, in the binding scenario. The incremental capital is instead the capital of the book minus the one without the position, and does not sum to the total.

### 6.2 Size of a hedge

For a position and a hedge with weighted sensitivities 1 and $-h$ and correlation $\rho$ the charge is $`\sqrt{1 + h^2 - 2\rho h}`$. It is lowest at $h = \rho$ and equal to the one without hedge at $h = 2\rho$.

### 6.3 Historical expected shortfall

Given the returns over 10 days with overlapping observations, the expected shortfall is the average of the worst 2.5%, where the last observation enters only with the fraction needed. It is computed for a long and for a short position and we keep the larger. The scaling is $`\sqrt{LH / 10}`$ with the liquidity horizon $LH$ of MAR33.12. The value in stress is the highest of all the windows of 250 observations.
