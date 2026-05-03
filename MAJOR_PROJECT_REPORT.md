# FinBERT–LSTM Multimodal Financial Forecasting
## Minor → Major Project: Full Development Record

**B.Tech Project-II | AY 2025-26**  
Tanmay Khanna (2K22/CO/470) · Satvik Saini (2K22/CO/417) · Sarthak Asotra (2K22/CO/411)  
Guide: Dr. Anurag Goel

---
V
## 1. Problem Statement

**Does integrating financial news sentiment with stock price data improve forecasting accuracy over price-only models?**

Both the minor and major projects attempt to answer this using Alcoa Corporation (AA) as the primary ticker — a commodity-driven stock where macro news (aluminium prices, tariffs, smelter capacity) is expected to carry stronger predictive signal than for companies driven primarily by internal earnings.

---

## 2. Minor Project — What Was Built

### 2.1 Data

| Source | File | Coverage | Rows |
|---|---|---|---|
| Price data | `AA 2.csv` | 1970–2024 (full history) | 13,642 |
| News data | `filtered_AA.csv` | 2016–2024 | 1,502 articles |

The news data came from the FNSPID dataset (KDD 2024 paper), pre-processed with LSA summaries already available in the `Lsa_summary` column. No external data extension was attempted.

**Effective usable rows after merging price + news:** ~2,035 (restricted to the 2016–2024 news window).

---

### 2.2 FinBERT Sentiment Scoring

```python
tokenizer = AutoTokenizer.from_pretrained("ProsusAI/finbert")
model     = AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert")

pipe = pipeline("sentiment-analysis", model=model, tokenizer=tokenizer,
                return_all_scores=True, truncation=True, max_length=512)
```

FinBERT (`ProsusAI/finbert`) was used to score each article, outputting `positive`, `negative`, and `neutral` probabilities per article.

**Bug identified:** FinBERT was run **twice** — once into `outputs` (result discarded) and again into `outputs_ordered` (result used). This doubled the computation time with no benefit.

---

### 2.3 Sentiment Aggregation

```python
daily_sentiment = final_df.groupby('Date')[sentiment_cols].mean()
```

A **simple mean** was used — every article on a given day contributed equally to the daily sentiment score regardless of how confident or uncertain FinBERT was about that article.

---

### 2.4 Temporal Integration — Critical Bug

```python
def fill_missing_dates_with_exp_decay(df, date_column, sentiment_cols, decay_lambda=np.log(2)):
    full_dates = pd.date_range(start=..., end=..., freq="D")   # ALL calendar days
    full_df = pd.DataFrame({date_column: full_dates})
    full_df = full_df.merge(df, on=date_column, how="left")
    ...
```

This function injected **every calendar day** (including Saturdays, Sundays, and public holidays) into the dataframe using `pd.date_range(freq="D")`. When this was merged back with price data (which only has trading days), all the weekend/holiday rows had no price data and were eventually discarded — but not before corrupting the decay calculation.

**Decay parameter:** `λ = ln(2)`, giving a **half-life of 1 trading day** — extremely aggressive. Sentiment dropped to 50% of its original value after just one day.

**Downstream bug:** After the decay fill, the code used:
```python
sentiment_data = combined_df.dropna(subset=sentiment_cols, how='all')
```
This dropped **all trading days that had no news**, which was the majority of rows. The result was a severely truncated dataset where the model only trained on days with actual news — removing the very trading days the exponential decay was supposed to fill.

---

### 2.5 Baseline LSTM — Architecture and Results

```
Input: (10 timesteps × 4 features: open, high, low, volume)
→ LSTM(50, return_sequences=True) → Dropout(0.2)
→ LSTM(64) → Dropout(0.2)
→ Dense(128, ReLU) → Dense(64, ReLU) → Dense(1)
Optimizer: adam (default lr=0.001) | No EarlyStopping | 100 epochs fixed
```

**Result:**
| Metric | Value |
|---|---|
| MSE | 97.4556 |
| R² | **0.4512** |

The R² of 0.4512 is not a model failure — it is a **data failure** caused by the `dropna` bug above. Training on only news-present days means the model never sees extended quiet periods, making it unable to generalise across the full test set.

---

### 2.6 Multimodal Model — Not Trained

The 7-feature dataset (`sentiment_data.csv`) was prepared with columns `[open, high, low, volume, positive, negative, neutral]`, and feature/target arrays were defined. However, **no multimodal model was ever trained** — the code ended after defining `X` and `y`.

---

### 2.7 Backtesting

A basic rolling-window backtesting loop was implemented, computing MSE and R² across the test set. No trading strategy simulation was included.

---

## 3. Major Project — Improvements and Logic

### 3.1 Dataset Extension via HuggingFace Streaming

**What changed:** Added chunk-based streaming of the FNSPID HuggingFace release (`All_external.csv`, 5.73 GB) to retrieve historical AA news covering 2009–2020 — data that was not in the local FNSPID copy.

```
Source              | Articles | Date Range
Local FNSPID        | 1,502    | 2016–2024
HuggingFace stream  | 2,953    | 2009–2020
After deduplication | 1,854    | 2009–2024
```

URL-based deduplication removed overlapping articles from the 2016–2020 overlap period.

**Logic:** With only 2,035 usable rows (8 years of data), the minor project LSTM had limited exposure to varied market conditions. 3,797 rows (15 years) covers the 2009 financial recovery, 2015 commodity downturn, 2016 aluminium cycle, 2020 COVID crash, 2021–2022 aluminium supercycle, and 2022 bear market — giving the model a far more representative training distribution.

**Effect:** +86% more training sequences (1,628 → 3,029), which is the single largest improvement to model reliability.

---

### 3.2 FinBERT Pipeline Fix

**What changed:**
- Removed the duplicate scoring pass
- Replaced deprecated `return_all_scores=True` with `top_k=None`
- Added automatic device detection: CUDA GPU → Apple Silicon MPS → CPU

```python
device = 0 if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else -1

finbert_pipe = pipeline("sentiment-analysis", model=model_fb, tokenizer=tokenizer_fb,
                        top_k=None, truncation=True, max_length=512, device=device)
```

**Logic:** `return_all_scores=True` is deprecated in newer versions of `transformers` and raises warnings. `top_k=None` is the correct replacement. Device detection ensures the notebook runs efficiently on both cloud GPUs (Colab) and local Apple Silicon machines without manual configuration.

---

### 3.3 Confidence-Weighted Sentiment Aggregation

**What changed:** Replaced simple mean with weighted mean, where each article's weight equals the maximum probability FinBERT assigned to any class.

```python
news_scored['confidence'] = news_scored[sentiment_cols].max(axis=1)

daily_sentiment = news_scored.groupby('date').apply(
    lambda g: pd.Series({
        col: np.average(g[col], weights=g['confidence']) for col in sentiment_cols
    })
)
```

**Logic:** Consider two articles on the same day:
- Article A: FinBERT outputs `{positive: 0.97, negative: 0.02, neutral: 0.01}` → confidence = 0.97 (very certain)
- Article B: FinBERT outputs `{positive: 0.36, negative: 0.33, neutral: 0.31}` → confidence = 0.36 (uncertain)

A simple mean gives both articles equal weight. Article B is likely a generic market overview that FinBERT found ambiguous — it adds noise, not signal. The confidence-weighted mean lets Article A dominate the daily score, which better reflects the actual news impact on the stock.

---

### 3.4 Temporal Integration Overhaul

**Three specific fixes were made:**

#### Fix 1: Remove Calendar Day Injection

**Minor project (broken):**
```python
full_dates = pd.date_range(start=..., end=..., freq="D")  # includes weekends
```

**Major project (fixed):**
```python
combined = pd.merge(price_df, daily_sentiment, on='date', how='left')
# Left join on price_df which already contains only trading days
```

**Logic:** Markets only operate on trading days. Injecting Saturday and Sunday rows creates phantom data that has no corresponding price information. The left join on the price dataframe naturally restricts the merged dataset to the exact set of trading days where the model will be evaluated.

#### Fix 2: Increase Decay Half-Life from 1 Day to 7 Days

**Minor project:** `λ = ln(2)` → half-life = 1 day (50% decay overnight)  
**Major project:** `λ = ln(2)/7` → half-life = 7 days (50% decay over one trading week)

| Days since last news | Minor (λ=ln2) | Major (λ=ln2/7) |
|---|---|---|
| 1 day | 50.0% | 90.6% |
| 3 days | 12.5% | 74.1% |
| 7 days | 0.78% | 50.0% |
| 14 days | ~0% | 25.0% |

**Logic:** A significant earnings announcement (e.g., "Alcoa misses earnings by 40%") does not lose its market impact overnight. Institutional investors and analysts continue to act on the news for days. A 1-day half-life caused sentiment to collapse to near-zero almost immediately between news events, creating spiky, noisy sentiment signals that the LSTM had to ignore. A 7-day half-life reflects a more realistic market memory window.

#### Fix 3: Keep All Trading Days (Remove the dropna Bug)

**Minor project (broken):**
```python
sentiment_data = combined_df.dropna(subset=sentiment_cols, how='all')
# Drops all trading days without news — most rows eliminated
```

**Major project (fixed):**
```python
combined = apply_exp_decay_on_trading_days(combined, SENTIMENT_COLS, DECAY_LAMBDA)
for col in SENTIMENT_COLS:
    combined[col] = combined[col].fillna(1/3)   # pre-news era gets neutral
```

**Logic:** The entire point of exponential decay is to provide a sentiment value for every trading day — not just news days. Dropping rows after the decay fill defeats its purpose entirely. In the major project, every trading day has a sentiment value: either a real FinBERT score, an exponentially decayed value from a recent article, or neutral `1/3` for the pre-news era (before August 2009).

---

### 3.5 Training Window Restriction

**What changed:** Added `TRAIN_START = '2009-01-01'` to exclude all price data before news coverage began.

**Logic:** Price data goes back to 1970, but news data starts only in August 2009. Including 1970–2008 in training would give the LSTM 39 years of rows where all sentiment is identically `0.333` (flat neutral fill). This teaches the model that flat sentiment is the natural baseline state — meaning it effectively learns to ignore the sentiment features, since they carry no variation for most of its training history. Restricting to the news-covered period ensures the model sees meaningful sentiment variation from its first training sample.

---

### 3.6 Baseline LSTM — Same Architecture, Radically Different Results

The baseline architecture is identical to the minor project:
```
LSTM(50) → Dropout(0.2) → LSTM(64) → Dropout(0.2) → Dense(128) → Dense(64) → Dense(1)
```

**Results comparison:**

| Metric | Minor Project | Major Project | Change |
|---|---|---|---|
| MSE | 97.4556 | 13.35 | −86% |
| R² | 0.4512 | 0.9356 | +0.484 |

The dramatic improvement comes entirely from the data fixes — the model architecture did not change. This confirms that the minor project's poor results were a data pipeline failure, not a model architecture problem.

**Additional training improvement:** `EarlyStopping(patience=10, restore_best_weights=True)` added to prevent overfitting. The minor project trained for a fixed 100 epochs regardless of convergence.

---

### 3.7 Temporal Attention LSTM — New Architecture

**What changed:** Replaced naive feature concatenation with a temporal attention mechanism plus a residual connection.

#### 3.7.1 Why Naive Concatenation Failed

Before the attention model, a naive multimodal LSTM was tried — simply feeding all 7 features into the same standard LSTM architecture. This produced inconsistent results across training runs (R² std ≈ 0.017 vs 0.005 for the baseline). The root cause: 55.5% of sentiment values are decay-filled (synthetic). The LSTM treats a day with real strong news identically to a day carrying a faded echo of a week-old article. It could not reliably learn to weight sentiment appropriately under this ambiguity.

#### 3.7.2 The Attention Architecture

```
Input: (10 timesteps × 7 features)
     ↓
LSTM(50, return_sequences=True)
     ↓
Dropout(0.2)
     ↓
LSTM(64, return_sequences=True)   ← all 10 hidden states preserved
     ↓
Dropout(0.2)
     ↓
Dense(1, tanh)                    ← score each of the 10 timesteps
     ↓
Softmax(axis=1)                   ← normalise scores to sum = 1 across time
     ↓
Σ (hidden_state × weight)         ← weighted context vector (batch, 64)
     ↓
Concatenate([context, last_hidden])   ← residual connection (batch, 128)
     ↓
Dense(128, ReLU) → Dropout(0.2) → Dense(64, ReLU) → Dense(1)
```

**Logic behind `return_sequences=True` on the second LSTM:**  
In the standard LSTM (minor project and baseline), the second LSTM returns only the final hidden state — the summary of the entire sequence. The attention model needs access to all 10 hidden states so it can independently score each timestep. `return_sequences=True` produces a `(batch, 10, 64)` output.

**Logic behind the attention scoring:**  
`Dense(1, activation='tanh')` maps each 64-dimensional hidden state to a single scalar score. These 10 scores are then passed through `Softmax(axis=1)` to produce attention weights that sum to 1 across the time dimension. The final context vector is the weighted sum of all 10 hidden states — essentially a learned "which of the past 10 days matters most?" operation.

**Logic behind the residual connection:**  
Without the residual, the attention context vector completely replaces the LSTM's natural output. LSTM gates inherently give more weight to recent inputs — the most recent hidden state already carries strong recency bias, which is exactly what you want for stock price prediction ("tomorrow ≈ today + trend"). If the attention mechanism learns imperfect weights, replacing the final hidden state with an attention context can hurt performance. The residual connection adds both paths:
- **Attention path:** `context` — learns which past days had additional signal
- **Recency path:** `last_hidden` — preserves the baseline "yesterday matters most" behavior

If attention learns nothing useful, the recency path alone matches the baseline. The model **cannot perform worse than baseline in theory** — it has strictly more information available.

**Optimizer change:** `Adam(lr=0.0005)` instead of default `adam` (lr=0.001). Lower learning rate for more stable convergence in the more complex dual-path model. `EarlyStopping(patience=15)` gives extra epochs for the more complex model to find its optimum.

---

### 3.8 Evaluation Improvements

| Metric | Minor Project | Major Project |
|---|---|---|
| MSE | ✓ | ✓ |
| MAE | ✗ | ✓ |
| R² | ✓ | ✓ |
| Direction Accuracy | ✗ | ✓ |
| Recall (upward moves) | ✗ | ✓ |
| Training/validation curves | ✓ (basic) | ✓ |
| Attention weight heatmap | ✗ | ✓ |
| Direction confusion matrices | ✗ | ✓ |
| Day-by-day error difference | ✗ | ✓ |
| Backtesting (trading strategies) | Basic | Buy & Hold vs Baseline vs Attention with Sharpe, Max Drawdown, Win Rate |

**Logic behind Direction Accuracy and Recall:**  
R² is misleading for stock prediction. A model that always predicts "tomorrow ≈ today" achieves high R² (strong autocorrelation in prices) while being useless for trading. Direction Accuracy measures whether the model correctly predicts price movement direction (up or down). Recall specifically measures how many actual upward moves the model catches — critical for a buy-signal system where missing a real upward move (false negative) is costly.

---

## 4. Experiments Tried and Rejected in Major Project

| Experiment | What Was Tried | Result | Why Rejected |
|---|---|---|---|
| Cross-modal attention | Separate LSTM stream for price, Dense stream for sentiment, cross-attention between them | Collapsed at epoch 1 — MSE=99.05 | 107K parameters with only 3,029 training sequences. Optimisation landscape too complex to converge at this data scale |
| Multi-head attention (4 heads) | 4 parallel attention heads instead of 1 | Higher variance across seeds, gains not reproducible | Each head competes for limited gradient signal; instability outweighs potential benefit |
| T=20 sequence length | 20-step input window (4 trading weeks) | Consistently worse than T=10 across all 3 seeds | At AA's news density, the extra 10 days of context carry more noise than signal |
| Sentiment momentum (9 features) | Added `positive - negative` and its day-over-day change | Added noise, no improvement | These are derivatives of an already noisy, exponentially-decayed signal — amplifying noise rather than signal |
| news_flag as LSTM input | Added binary `news_flag` column as a 9th LSTM input feature | Worse than 7-feature baseline | Feeding a binary 0/1 flag into the LSTM disrupts hidden state encoding. The LSTM tries to learn a mapping from a binary switch to price — meaningless. Sentiment values already implicitly encode real vs decayed days through their magnitude and variation patterns |
| news_flag as attention bias | Added `news_flag` directly to attention scores before Softmax | Better than above but still worse than original 7f | The sentiment values themselves already encode this information — real news days have sharp probability distributions (e.g., pos=0.97), decay days have gradual fade. The LSTM learns this texture without the explicit flag |
| RSI-14 + MACD (9 features) | Added Relative Strength Index and MACD line to the 7 features | R²=0.8454±0.0624 vs 0.9103±0.0172 for 7f | At 3K sample scale, adding 2 more derived features increases complexity without sufficient data to learn their interactions. More stable in walk-forward CV but consistently lower Recall |
| Temperature scaling (T=5.0) | Multiplied attention scores by 5.0 before Softmax to force sharper distributions | Std improved (0.0004→0.0088) but MSE/MAE/R² all degraded | The `Dense(1)` scorer outputs are near-zero in magnitude — amplifying them by 5× introduces larger gradients through the attention path that destabilise LSTM training |

---

## 5. Attention Mechanism Finding

The attention weights converge to a near-uniform distribution (std=0.0004) across all 10 timesteps. Temperature scaling to 5.0 produced mildly more selective weights (std=0.0088) but hurt all performance metrics.

**Interpretation:** The residual connection (`last_hidden`) provides such a strong and direct prediction signal that the attention path receives negligible gradient — the model converges on "use yesterday's hidden state" and the attention scorer never learns to differentiate days. The attention context contributes a near-equal weighted average of all hidden states, which combined with the residual amounts to a slightly smoothed version of the standard LSTM output.

**What this means:** The performance improvement over the baseline (particularly Recall) is attributable to the **FinBERT sentiment features changing what the LSTM hidden states encode**, not to the attention mechanism selectively focusing on particular days. The attention architecture still outperforms the naive concatenation because the residual connection stabilises training — but temporal selectivity is not the operative mechanism.

---

## 6. Walk-Forward Cross-Validation Results

To validate that results are not specific to one lucky 80/20 split, 5 expanding-window folds were evaluated (initial training: 50% of data, each fold adds ~10%, tests on the next 10%).

| Model | Mean R² | R² std | Mean Recall |
|---|---|---|---|
| Baseline (4 features) | 0.8820 | 0.0604 | 19.66% |
| **Attention LSTM (7 features)** | 0.8534 | 0.1691 | **41.77%** |

**Key finding:** The Attention model wins on Recall in all 5 folds, with a mean advantage of +22.11 percentage points over the baseline. This confirms the result is not specific to a single test period.

**Known limitation:** Fold 3 (2019-07-24 → 2021-01-22, covering the COVID crash) collapses the Attention model's R² to 0.5562 while the baseline scores 0.9098. The model was trained exclusively on pre-COVID price dynamics and does not generalise to the volatility regime of March–May 2020. This is an expected limitation of any model trained on historical data without regime-change awareness.

---

## 7. Final Model Performance

| Model | MSE | MAE | R² | Dir Acc | Recall |
|---|---|---|---|---|---|
| Minor project baseline | 97.4556 | — | 0.4512 | — | — |
| Major project baseline | 13.35 | 2.725 | 0.9356 | 48.88% | 10.67% |
| **Major project attention** | **12.41** | **2.551** | **0.9401** | **50.99%** | **20.27%** |

**Backtesting (test period Jan 2021 – Feb 2024, $100K initial capital):**

| Strategy | Final Value | Total Return | Sharpe | Max Drawdown |
|---|---|---|---|---|
| Buy & Hold | $167,378 | +67.38% | 0.504 | -75.03% |
| Baseline LSTM | $153,495 | +53.49% | 0.460 | -28.67% |
| **Attention LSTM** | **$204,424** | **+104.42%** | **0.911** | **-23.04%** |

---

## 8. Summary of Contributions

1. **Dataset extension** — HuggingFace streaming pipeline that doubled usable training data by recovering 2009–2015 historical coverage, enabling the model to train across multiple market cycles

2. **Confidence-weighted aggregation** — simple but effective improvement over naive averaging that amplifies high-signal articles and reduces noise from uncertain FinBERT outputs

3. **Trading-day-only exponential decay** — fixed the calendar injection bug and increased half-life from 1 day to 7 days, producing smooth, market-realistic sentiment signals instead of spiky single-day echoes

4. **Residual attention architecture** — a temporal attention mechanism combined with a last-hidden residual connection that preserves the recency advantage of standard LSTM while adding a learnable temporal weighting path

5. **Direction Accuracy and Recall as primary metrics** — demonstrated that R² alone is misleading for financial forecasting (achievable by trivial lag-1 autoregression) and proposed direction-based metrics as more practically relevant for trading applications

6. **Walk-forward validation** — 5-fold expanding-window CV showing the Recall advantage (+22pp) holds across all market regimes tested, including pre-COVID bull, COVID crash, post-COVID recovery, and 2022 bear market
