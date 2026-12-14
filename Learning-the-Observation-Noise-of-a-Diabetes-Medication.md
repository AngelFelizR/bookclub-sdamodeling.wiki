# Learning the Observation Noise of a Diabetes Medication

## A practical extension of Chapter 4 of Warren B. Powell's *Sequential Decision Analytics and Modeling*

**Purpose.** Chapter 4 explains how beliefs about the effect of a medication change after a new observation. Our narrower question is how to **estimate the observation precision** for an individual patient. We are not proposing to update the probability distribution of $\beta_x^W$ sequentially. Instead, we seek a defensible estimate from the patient's observations, while recognizing its limitations. This is a statistical illustration, not clinical guidance.

## 1. The question left open by the original model

Imagine a clinician trying to identify which medication produces the greatest reduction in a patient's A1c. The true effect of each medication is unknown. The clinician begins with a belief about that effect and learns from the patient's response.

Powell separates two quantities: the medication's **true effect** on the patient, $\mu_x$, and the **effect observed** in an experiment, $W^{n+1}$. The model is

$$
W^{n+1}=\mu_x+\varepsilon^{n+1}.
$$

Here $\varepsilon^{n+1}$ is the difference between the observation and the true effect. It can reflect measurement error and other unexplained fluctuations, provided that systematic changes have been appropriately modeled. An observation is not necessarily the truth.

In the chapter, observation noise is assumed to have zero mean and **known variance**. That assumption makes it possible to focus on learning the medication's effect. Our practical difficulty is that the observation variance for one patient may not be known. Moreover, variability across a population can include differences between patients, not just observation noise within one patient. We therefore need a way to estimate the relevant noise without confusing it with changes in treatment response.

## 2. Why observation precision matters

Suppose two observations both indicate a 0.30-percentage-point reduction in A1c. In one case, repeated observations stay close to the expected reduction. In the other, they fluctuate widely. The numerical reductions are equal, but they should not necessarily carry equal evidential weight.

We express the difference using **observation precision**:

$$
\beta_x^W=\frac{1}{\sigma_{W,x}^2}.
$$

The quantity $\sigma_{W,x}$ is the standard deviation of the observation error for medication $x$ under a specified measurement protocol. Small variance means high precision; large variance means low precision. This is different from the precision of our *belief* about the true effect $\mu_x$.

In Powell's model, a more precise observation receives more weight when updating beliefs about the medication's effect. **Our analysis stops at estimating $\beta_x^W$**. We do not introduce a Gamma prior, a posterior update for this parameter, or a separate sequence of experiments intended solely to learn it.

## 3. What should we measure?

A natural starting point is to measure A1c before treatment and then observe it during follow-up. Let $A_t$ be the A1c measurement at time $t$. We propose improving the baseline by taking three measurements and averaging them:

$$
\widehat A_0=\frac{A_{0,1}+A_{0,2}+A_{0,3}}{3}.
$$

If their errors are independent, unbiased, and have common variance $\sigma_A^2$, the variance of the baseline mean's measurement error is $\sigma_A^2/3$. Averaging reduces random error, but not a shared systematic bias. Three readings of the same specimen mainly inform analytical repeatability; measurements on different dates can also include biological variation. These are not interchangeable designs.

We then define the observed reduction as

$$
Y_t=\widehat A_0-A_t.
$$

For example, if the baseline is 7.40% and the later A1c is 7.10%, the observed reduction is **0.30 percentage points**, not a 0.30% relative reduction.

There is an important complication. Every $Y_t$ uses the same estimated baseline, so all reductions share any error in $\widehat A_0$. Subtracting the sample mean removes that common error from the centered residuals, but **does not remove its contribution to uncertainty about the absolute treatment effect**. Furthermore, A1c reflects glycemic exposure over preceding weeks; closely spaced measurements may overlap physiologically and be temporally dependent. The effect of treatment may also evolve over time.

Consequently, the standard deviation of all observed reductions is not automatically an estimate of Powell's observation noise. First, we need to determine whether the patient has reached a reasonably stable response or is still following a systematic trajectory. Any real measurement schedule must be established by clinicians; monthly observations here are a statistical illustration, not a clinical recommendation.

## 4. Is the treatment effect stable?

Imagine that the patient's measured reduction differs slightly from month to month. We need to distinguish three possibilities: 

- The expected effect is changing
- Consecutive observations are correlated
- Oservations fluctuate around a stable effect.

These possibilities call for different models.

### Is there an evolving trajectory?

ADF, Phillips–Perron (PP), and KPSS tests can help examine the time-series properties of the observed reductions. ADF and PP test a unit-root null hypothesis, whereas KPSS tests stationarity around a level or trend, depending on its specification. **None of these tests establishes that a medication has reached its final effect.** With short individual series, statistical power may be low, and apparently conflicting results are possible.

The deterministic terms (constant or trend) should be chosen consistently with the scientific question. A p-value alone should not determine the model.

**R**

```r
# Unit-root and stationarity diagnostics
urca::ur.df(observations$Y, type = "drift", selectlags = "AIC")
urca::ur.pp(observations$Y, type = "Z-tau", model = "constant")
urca::ur.kpss(observations$Y, type = "mu")
```

**Python**

```python
from statsmodels.tsa.stattools import adfuller, kpss
from arch.unitroot import PhillipsPerron

adfuller(observations["Y"], regression="c", autolag="AIC")
PhillipsPerron(observations["Y"], trend="c")
kpss(observations["Y"], regression="c", nlags="auto")
```

These are diagnostic tools, not an automatic decision rule. A visible trend or credible evidence of systematic change points toward modeling $m_x(t)$. A failure to detect a trend does not prove the effect is constant.

### Do successive observations contain independent information?

Even when the mean effect is stable, observations taken close together may be correlated. The autocorrelation function (ACF) describes relationships across time lags. The Ljung–Box test examines whether several autocorrelations are jointly consistent with zero.

We generally apply these tools to **residuals from the chosen model**, rather than assuming that raw reductions have a constant mean. In the snippets below, `observations` is a data frame with columns `Y` and `month`, and `residuals` refers to residuals obtained from the selected model (illustrated in Section 5.2).

**R**

```r
stats::acf(residuals)
stats::Box.test(residuals, lag = 3, type = "Ljung-Box", fitdf = 0)
```

**Python**

```python
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.stats.diagnostic import acorr_ljungbox

plot_acf(residuals)
acorr_ljungbox(residuals, lags=[3], return_df=True)
```

The selected lag must be reasonable relative to the sample size. Degrees of freedom may need adjustment when testing residuals from fitted time-series models. A non-significant result **does not prove independence**, especially with few observations. If residual dependence remains, we must model it or avoid interpreting a simple residual variance as the variance of independent observation errors.

### What if the diagnostics disagree with our assumptions?

We should investigate changes in dose, adherence, measurement conditions, trends, and temporal dependence. A failed diagnostic is not something to ignore, but neither does it automatically invalidate all the observations. If we cannot distinguish systematic change from noise, the honest conclusion is that we cannot yet estimate individual observation precision reliably.

## 5. Two ways to separate treatment effect from noise

### 5.1. When the response appears stable

After an adaptation period, suppose the observed reductions fluctuate around a roughly constant level and the relevant conditions remain comparable. We can write

$$
Y_t=\mu_x+e_t.
$$

The sample mean estimates the average reduction during that period, while deviations around the mean estimate within-period variability:

$$
\widehat\mu_x=\overline Y,
\qquad
\widehat\sigma_W^2=\frac{1}{N-1}\sum_{t=1}^{N}(Y_t-\overline Y)^2,
\qquad
\widehat\beta_x^W=\frac{1}{\widehat\sigma_W^2}.
$$

This **stable-period approach** is easy to understand and requires few parameters. But its interpretation depends on the observations being comparable and on the residuals having an appropriate dependence structure. Because the same baseline estimate is shared, the centered residual variance does not capture uncertainty in that baseline. It estimates within-series fluctuations, **not necessarily the full uncertainty** of a future reduction measured against a new baseline.

### 5.2. When the expected effect changes over time

Suppose the reduction grows gradually over several months. The overall standard deviation would then combine systematic improvement with observation noise. Instead, we write

$$
Y_t=m_x(t)+e_t,
$$

where $m_x(t)$ is the expected response trajectory and $e_t$ is the deviation from it. A simple trend or a carefully controlled smooth curve can represent $m_x(t)$. We should not fit a highly flexible curve merely to make the residual variance small. In the examples, `observations` contains `Y` and `month`.

**R**

```r
# Linear trend or a smooth trajectory
linear_model <- lm(Y ~ month, data = observations)
smooth_model <- mgcv::gam(Y ~ s(month, k = 5), data = observations)
residuals <- residuals(smooth_model)
```

**Python**

```python
import statsmodels.formula.api as smf
from pygam import LinearGAM, s

linear_model = smf.ols("Y ~ month", data=observations).fit()
smooth_model = LinearGAM(s(0)).fit(
    observations[["month"]].to_numpy(), observations["Y"].to_numpy()
)
residuals = observations["Y"].to_numpy() - smooth_model.predict(
    observations[["month"]].to_numpy()
)
```

A smooth curve requires enough observations to justify its complexity. With only a handful of data points, a simpler model and an explicit statement of uncertainty may be more defensible.

After estimating the trajectory, we examine the residuals. If the residual process is adequately specified, its variance provides an estimate of **conditional residual variability**:

$$
\widehat\beta_{x,\mathrm{res}}^W
=\frac{1}{\widehat{\operatorname{Var}}(e_t)}.
$$

This is not automatically the same as the marginal precision of a new observation. The former is conditional on a fitted trajectory; the latter may include uncertainty about that trajectory and the shared baseline. To connect the estimate to Powell's $\beta_x^W$, we must make the observation model explicit.

**The choice between a constant effect and a time-varying trajectory is a modeling decision supported by evidence, not a contest to pass the greatest number of statistical tests.**

## 6. Conclusion: estimating useful precision without multiplying trials

The patient's objective is not to obtain a perfect estimate of variance. It is to find an effective medication with as few trials as reasonably possible. Powell's Chapter 4 explains how observations can improve beliefs about medication effects when observation precision is assumed known. Our narrower contribution is to **estimate that precision from observations already collected during follow-up**, rather than add trials solely to estimate $\beta_x^W$. We do not update $\beta_x^W$ through a Gamma model or any other sequential posterior distribution in this analysis.

The practical sequence is to define the observed reduction carefully, improve baseline measurement where justified, determine whether the expected effect is stable or changing, and examine the remaining fluctuations and temporal dependence. We then estimate variance from a model whose residuals have a defensible interpretation. **The difficult part is not taking the reciprocal of a variance; it is establishing that the variance corresponds to the observation noise we intend to represent.** A shared baseline, overlapping A1c measurements, and uncertainty in the fitted trajectory can all prevent a simple residual variance from capturing the complete observation uncertainty.

Ultimately, a useful estimate of $\beta_x^W$ is one that helps us judge how informative an observation is, without giving it more weight than the evidence supports. If the available data cannot distinguish noise from systematic change, we should acknowledge that limitation rather than manufacture precision. The broader goal remains efficient sequential decision-making, subject to clinical safety and professional judgment, not statistical estimation for its own sake.

---

## Methodological note and sources

- **Conceptual foundation:** Warren B. Powell, *Sequential Decision Analytics and Modeling*, 2nd edition, Chapter 4. The observation equation and the assumption of known observation variance come from the chapter.
- **Adapted working document:** *2026-12-12-Guía práctica para estimar y actualizar β^W.md* (user-provided revision). Its retained scope includes measurement definition, stability diagnostics, residual analysis, and estimation of precision.
- **Scope:** Estimation of $\beta_x^W$ is our proposed practical extension, not a procedure attributed to Powell. There is **no sequential Bayesian update of $\beta_x^W$** in this document. Numerical examples and measurement schedules are illustrative and require separate clinical validation.
