# Did Congestion Pricing Push New Yorkers onto the Subway?

*Matrix-Completion Counterfactual Estimation for Subway Trips into Manhattan's Congestion Relief Zone*

Suchen Hou · December 18, 2026

## 1. Problem Statement

On January 5, 2025, New York started charging cars nine dollars to enter Manhattan at or below 60th Street, which is called the Congestion Relief Zone (CRZ). Overnight the toll is 75% lower ($2.25). Peak hours are 5am–9pm on weekdays and 9am–9pm on weekends. The MTA reports that about 73,000 fewer vehicles entered the zone per day in 2025.

Meanwhile, a natural question for policy makers is whether this would encourage more people to take public transportation, and several studies actually disagree on this. A [station-level difference-in-differences study](https://github.com/yusriso/nyc-congestion-pricing-diff-in-diff) finds no significant change at stations, while a [forecasting study](https://arxiv.org/html/2606.17530v1) finds subway demand about 6% above its no-policy forecast.

**Research question:** after the enactment of congestion relief tolls, how does it causally affect the ridership in NYC subway, measured by building a counterfactual ridership data for the affected station under the policy?

I picked this problem because it's a nice combination of two of my personal interests. First, as an aspiring applied microeconomist, I am fascinated by using different identification methods and designs to establish causal claims, and it is absolutely thrilled for me to see how the content we learned in class can be used to achieve this. Meanwhile, since high school I have been an enthusiast in railway (train history, train photography, transportation systems, etc., without going too much into it).

To answer this question, I define treatment by the destination of a trip. I believe that since the toll will most reasonably affect people's transportation decision, whether to drive or to take the MTA, when travelling from outside the zone into it. Luckily, I have access to use origin–destination dataset: for each station outside the zone, I compare its trips into the zone with its trips to stations outside Manhattan.

## 2. Dataset

All data is public on NY Open Data (dataset IDs and download details are in [`data/README.md`](data/README.md)).

| Dataset | What it gives | Role |
|---|---|---|
| MTA Subway Origin-Destination Ridership Estimate (2023, 2024, 2025) | origin station × destination station × month × day of week × hour; estimated average trips | main outcome |
| MTA Central Business District Geofence | the zone boundary | labels 65 station complexes as inside the zone |
| MTA Subway Hourly Ridership | entries by station and hour, with real dates | day-by-day cross-check |

Each observation in the main dataset is the average trips from station A to station B in one certain hour, on one day of the week, within one month. For example, a typical unit would look like 'Jackson Heights → Grand Central, Tuesdays 8–9am, in March 2025'.

**Remark.** The MTA models these trips from where a rider taps next, instead of counting them directly. And the files have over 100 million rows a year, so the download script sums trips on the server through the API before downloading.

### 2.1 Data Cleaning

I condensed the data into one main matrix to analyse, following the 2 × 3 structure suggested by Professor Teal:

- **Rows (718).** Each of the 359 origin stations outside the zone gives two rows: a treated row (the sum of its trips into the zone) and a control row (the sum of its trips to stations outside Manhattan). Manhattan destinations north of 60th St are left out of the controls because they might be affected by the toll; a robustness check adds them back.
- **Columns (368).** Each column is one month and one of eight time bands that follow the toll schedule (weekday overnight, AM peak, midday, PM peak, evening; weekend overnight, day, evening), so we can compare different hours of the day. Then, I consider the columns to contain three different clocks: first is from 2023–24 (Pre-treatment period, 192 columns), 2025 with a toll at the destination (88 columns), and the same 2025 slots without a toll at the destination (88 columns). January 2025 is dropped because it was the time the toll started.
- **Cells.** Each cell is computed as log(1 + average daily trips). Months when a station was closed are marked missing.

![The 2 x 3 matrix](figures/fig0_matrix_blocks_2x3.png)

*Figure 1: Left: which blocks are observed and which we predict. Right: the real matrix (darker = more trips, light orange = missing).*

The major challenge in causal inference is that we cannot observe the counterfactual, which is what we are using lower-rank methods to estimate here. In our case, in 2025, each flow has two potential outcomes: with a toll at its destination and without one. Trips into the zone are observed only with the toll, and trips outside Manhattan only without the toll. Hence, as seen in the right graph, the two '?' blocks are the counterfactuals. While we need this six-block structure to successfully estimate each blank region, our estimation of policy effect will only use the estimation for the upper-right missing block. The policy effect is the treated row's observed block (treated) minus its predicted block (untreated), as a percentage of total trips:

$$
\hat\tau_{ATT} = \frac{\sum_{(i,t)} \left(e^{Y^{\text{treated}}_{it}} - 1\right)}{\sum_{(i,t)} \left(e^{\hat Y^{\text{untreated}}_{it}} - 1\right)} - 1, \qquad i \in \text{treated rows},\ t \in \text{2025 slots}.
$$

## 3. Methods

### 3.1 Intuition

We believe that ridership is driven by a few underlying shared patterns, like commuting rhythm, seasons and holidays, so every single flow should follow them to varying degree. In other words, each cell can be written as the linear combination of its usual flow, time-slot characteristics, as well as other shared, higher-level patterns.

$$
Y_{it} = \alpha_i + \gamma_t + u_i^\top v_t + \varepsilon_{it}
$$

A treated flow's profile $u_i$ comes from its 2023–24 data and its observed 2025 data; the no-toll 2025 patterns $v_t$ come from the control flows. As we will see later, using the first one singular value alone can account for about 83% of the variation in the matrix.

All three low-rank methods include the fixed effects (each flow's level in each time band, and each column's level), as in the MC-NNM method of Athey et al. (2021). Without them, soft-impute pulled the hidden block toward zero and its predictions on the test block were off by about +140%.

### 3.2 Five Algorithms

| Method | Idea | Tuned |
|---|---|---|
| Difference-in-differences (baseline) | last year's value for the same flow and slot + how much the other group changed since | – |
| Rank-1 (baseline) | every flow follows one citywide pattern | – |
| Hard-impute | keep only the top k singular values from a truncated SVD, refill the missing cells, repeat | k |
| Soft-impute (MC-NNM) | keep all singular values but shrink each by λ (nuclear-norm penalty) | λ |
| ALS | learn each flow's and each slot's profile directly by alternating ridge regressions | k, λ |

As for the baseline, I chose difference-in-differences because it is the standard answer in economics (which is a very brittle solution that often does not guarantee unbiasedness), so it is the benchmark that matters most. Rank-1 tests whether more than one pattern is needed. The three low-rank methods are the three ways we completed matrices in class:

$$
\text{hard-impute: } \min_{\operatorname{rank}(L)\le k} \sum_{(i,t)\in\Omega}(R_{it}-L_{it})^2, \qquad
\text{soft-impute: } \min_{L} \sum_{(i,t)\in\Omega}(R_{it}-L_{it})^2 + \lambda\lVert L\rVert_*,
$$

$$
\text{ALS: } \min_{U,V} \sum_{(i,t)\in\Omega}(R_{it}-u_i^\top v_t)^2 + \lambda\left(\lVert U\rVert_F^2+\lVert V\rVert_F^2\right),
$$

where $\Omega$ is the set of observed cells and $R$ is $Y$ after removing the fixed effects.

### 3.3 Falsification & Robustness Checks

To conclude that the method is success in predicting the causal effect, they each have to answer two questions.

**1. Performance on the test block.** I hide the treated rows (trips into the zone) for July–December 2024, before the toll, where there should be no true treatment effect. Before actually estimating our desired block, I use each method to predict this test block from the same data, and I compare its predictions with what we actually observe. The goal is to get as close as possible.

- **RMSE**, the typical error per cell (each cell counts equally), and
- **total-trip error**, the error after adding up all trips, which is the same quantity as our effect (big flows count more).

This block also allow me to choose values for the parameters k and λ.

**2. Robustness against False Dates and Treatment Assignment.** This is a classic falsification test in causal inference. If we pretend the policy started at a different time, or treated a different group, the fake estimates should not be as large as the real one.

- **Fake dates:** using 2023–24 data only, I pretend the toll started in each month of 2024 (12 runs). The success criterion from my proposal is that the real estimate beats at least 95% of these.
- **Fake flows:** I relabel a random 20% of control rows as treated, 100 times, and count how often a fake estimate is as extreme as the real one (a permutation p-value).
- **Robustness:** I add trips to uptown Manhattan stations to the control group.

## 4. Results

### 4.1 Test Block

| Method | Setting | Test-block RMSE (log) | Total-trip error |
|---|---|---|---|
| Difference-in-differences | – | 0.331 | −0.8% |
| Rank-1 | k = 1 | 0.639 | +25.5% |
| Hard-impute | k = 3 | 0.265 | +3.6% |
| Soft-impute (MC-NNM) | λ = 0.0016 σ_max | **0.234** | +4.4% |
| ALS | k = 12, λ = 10 | 0.247 | +4.2% |

Cell by cell, low rank does the best: all three low-rank methods do better than either baselines in RMSE, and specifically soft-impute is about 30% better than difference-in-differences. In total trips, however, difference-in-differences seem to perform the best. After adding up trips, the observation is around 4% more than the low-rank estimations, meaning our models are predicting too low. When we take the sum, random cell errors cancel each other, but a systematic bias does not. So the low-rank methods seem to share a consistent bias of about +4% (Note this is around the same magnitude after I switched to the 2-by-3 block structure). Hard-impute is also unstable for k ≥ 4 (see [`figures/fig2_model_comparison_2x3.png`](figures/fig2_model_comparison_2x3.png)).

### 4.2 Observed vs. no-toll counterfactual

![Observed vs counterfactual](figures/fig1_observed_vs_counterfactual_2x3.png)

*Figure 2: Average daily trips into the zone. Blue: what happened. Orange: soft-impute's no-toll prediction. Dashed: its prediction on the 2024 test block.*

In 2025, observed trips into the zone are 1.2% higher than soft-impute's no-toll prediction, roughly 9,500 of about 790,000 daily trips. ALS gives +1.5%, difference-in-differences −2.6%, and hard-impute −6.3% (unstable at k = 3).

One caveat: in the second half of 2024, before any toll, the dashed line already falls below the observed line. The model misses a trend that may also affect 2025, so this estimate is likely biased upward.

### 4.3 Fake toll dates and fake flows

![Placebo tests](figures/fig4_placebo_tests_2x3.png)

*Figure 3: Each method's real estimate (blue) next to the 12 fake start dates (orange) and 100 fake flows (gray).*

| Method | Real estimate | 12 fake start dates | Fake-stations p-value |
|---|---|---|---|
| Difference-in-differences | −2.6% | −2.9% to +1.9% | 0.27 |
| Hard-impute | −6.3% | −52% to +4.6% | 0.49 |
| Soft-impute | +1.2% | +2.2% to +5.2% | 0.42 |
| ALS | +1.5% | +2.5% to +5.4% | 0.34 |

For soft-impute, the fake dates give increases of 2.2% to 5.2%, all higher than the real 1.2%. The same holds for ALS. So the success criterion fails, and we cannot conclude that the toll caused a change in subway ridership into the zone. The fake dates give larger "effects" than the real one because the model's bias of about +4% shows up whether or not anything happened (I am personally still baffled by this result).

For the fake-station repetitions, we calculate the p-value as the percentage of repetitions where the estimation is as extreme as or more extreme than the actual effect. Since all the p-values are larger than 0.05, we cannot conclude that our estimation is truly a causal effect caused by the policy (as picking random stations and consider them as treated can, with a fairly large probability, give us effects of the same or larger magnitude). Furthermore, adding uptown Manhattan to the controls barely matters (soft-impute +1.7%, ALS +2.0%, DiD −2.1%).

### 4.4 Estimated change by origin station

![Map by origin station](figures/fig3_map_by_origin_2x3.png)

*Figure 4: Soft-impute's estimated 2025 change in trips into the zone for each origin station. Dot size = trips into the zone; blue = more than predicted, red = fewer.*

The citywide numbers can hide local effects, so this map breaks the estimate down by origin station. If the toll had a clear effect, I would expect blue to probably cluster somewhere, for example in neighborhoods where many people used to drive to work. Instead, the changes are small (within about ±5%) and mostly light blue (meaning uniformly increasing ridership from almost all places), with no part of the city standing out. Since the model reports about +4% even when nothing happened, the majority-positive result is probably caused by the same bias rather than the toll.

### 4.5 Discussion: Using Actual Data

![Change by hour](figures/fig5_change_by_hour.png)

*Figure 5: Change in trips from Feb–Dec 2024 to Feb–Dec 2025, by hour. Blue: trips into the zone. Green: control trips. Gray: cheaper overnight hours.*

To corroborate the existence of bias, I also checked the raw data before applying the algorithms. If the toll encouraged drivers to take the subway, trips into the zone should grow more than the controls, especially in the higher toll (shaded) hours. Instead, they grew 7.2%, less than the 9.0% of the controls, at almost every hour and on every day of the week. Hence, the raw data show no sign of a positive effect, which is consistent with the positive model estimates coming from bias.

## 5. Discussion

I here wish to present several conjectures or remarks upon why we are not seeing a significant result (not saying that we should conduct research assuming the existence of an effect; rather, this is a reflection that prompt us consider the caveats of identification methods or improvements to the design).

First, the magnitude of increase might be too small to be distinguished from noise. The MTA reports 73,000 fewer vehicles entering the zone each day, which is small next to about 790,000 subway trips into the zone. Even if a third of those drivers switched to the subway (my own assumption), the effect would be about 3%, the same size as the methods' noise and bias.

Second, there exists a confound as I hinted earlier. Before the toll, trips into the zone were already catching up faster than other trips: in the first half of 2024 they grew about 2% year over year while the controls fell, possibly as people returned to the office, and this pretrend is probably not picked up by our model. Even as we used the treated rows' 2025 data in the 2 × 3 design, it improved the fit but did not remove the bias.

Third, the data itself still have flaws I need to note. We only see the subway, while drivers may switch to buses, PATH or the LIRR; many of the missing vehicles are trucks, taxis or through traffic; and the trips are modelled by the MTA, not counted.

Next steps I would try: add a separate trend for the treated flows, weight the fit by trip volume, or compare with synthetic control.

## 6. Conclusion

Relative to the counterfactual data constructed from matrix-completion, subway trips into the CRZ show no statistically significant change in 2025. This is also reflected by the raw data, where zone-bound trips grew less than the other trips, with no extra growth in tolled hours.

Besides the conclusion on the causal claim, I wish to address the algorithms we used. Low-rank completion fit the test block about 30% better than baseline diff-in-diff, yet it carried a bias of about +4% that only the placebo tests revealed. Hence, although we can determine which one gives the best fit by observing RMSE, we need the falsification checks alongside it to reveal the biases.

## Decide, Execute, Deliver

I chose the question, determined the definition of treated and control trips, then decided which comparisons and falsification checks. AI (Claude) helped write the data pipeline, fit the code and the Beamer/LaTeX formatting, as well as assist me in preparing for what to submit. After that, I designed and verified the robustness checks. The 2 × 3 structure was suggested by my professor after the presentation.

## Reproducing the Analysis

*Note: Everything in this section is completed with the assistance of Claude AI (including some parts of the writeup).*

**Dependencies:** Python 3.10+ and the packages in `requirements.txt`:

```
pip install -r requirements.txt
```

**Data:** no account or API key is needed; everything is downloaded from NY Open Data (see [`data/README.md`](data/README.md)).

**One command** downloads the data, builds the matrices, runs every method and check, and writes all figures to `figures/` (run it from the top of this repository, e.g. in the VS Code terminal):

```
python run_all.py
```

It takes several hours on a laptop, mostly for the placebo tests. (On macOS/Linux, `bash run_all.sh` does the same.) Downloaded and generated data (`data/raw/`, `data/processed/`, `results/*.pkl`) are not committed.

**Repository layout**

```
run_all.py            one command to reproduce everything (run_all.sh: same, for macOS/Linux)
requirements.txt      Python packages
data/README.md        how to obtain the data
src/
  download*.py        download from NY Open Data (summed on the server)
  stations.py         label stations inside / outside the zone
  build_matrix.py     build the flow x time-slot matrices
  methods.py          hard-impute, soft-impute, ALS, difference-in-differences
  analysis.py         fitting and tuning helpers
  run2.py, space2.py  2 x 3 design (reported here): tuning, estimates, placebo tests
  run.py              first 2 x 2 design (kept for comparison)
  figures*.py         all figures
figures/              all figures (the 2 x 3 versions used here end in _2x3)
results/              result summaries (JSON) and tables
```

## References

- Athey, S., Bayati, M., Doudchenko, N., Imbens, G., and Khosravi, K. (2021). Matrix Completion Methods for Causal Panel Data Models. *Journal of the American Statistical Association*. https://arxiv.org/abs/1710.10251
- MTA. Introducing the Subway Origin-Destination Ridership dataset. https://www.mta.info/article/introducing-subway-origin-destination-ridership-dataset
- MTA. About the Congestion Relief Zone toll. https://www.mta.info/fares-tolls/tolls/congestion-relief-zone/about
