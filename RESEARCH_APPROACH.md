# Research Approach & Methodology
## Multimodal Financial Forecasting using FinBERT-LSTM Framework

**B.Tech Project-I | AY 2025-26**  
Tanmay Khanna · Satvik Saini · Sarthak Asotra  
Guide: Dr. Anurag Goel

---

## Overview

This document records every data decision and architectural decision made during the project, in chronological order. Each decision includes the motivation, what was tried, what failed, and why the final choice was made. This forms the logical backbone of the research paper's methodology section.

The project addresses a single question: **Does integrating financial news sentiment with stock price data improve forecasting accuracy over price-only models?**

---

## Part 1 — Data Gathering & Preparation

### 1.1 Starting Point: FNSPID Local Dataset

**What we had:**  
The FNSPID dataset (KDD 2024 paper) provides pre-processed news articles for S&P 500 companies. For AA (Alcoa Corporation), the local dataset contained:
- 1,502 news articles covering **2016–2024**
- Already LSA-summarised (one summary per article)
- Paired with 13,642 rows of daily OHLCV price data (1970–2024)

**Problem identified:**  
After restricting to the news coverage window (2016–2024), the usable training dataset was only **2,035 rows** — insufficient for robust LSTM training. The 80/20 split left only ~1,628 training sequences, and a model trained on 8 years of data has limited exposure to varied market conditions.

**Decision:** Extend the dataset by sourcing historical AA news from HuggingFace.

---

### 1.2 HuggingFace Data Streaming

**Why streaming instead of full download:** 
The FNSPID HuggingFace release contains two large files:
- `All_external.csv` — 5.73 GB
- `nasdaq_exteral_data.csv` — 23.2 GB

Downloading both fully would require 29 GB of disk space and hours of time. Instead, we implemented a **chunk-based streaming approach** — reading 50,000 rows at a time, filtering only AA rows, and discarding the rest. Peak RAM usage stayed under 500 MB.

**Result from All_external.csv:**  
- 2,953 AA rows found  
- Date range: **2009-08-10 → 2020-06-09**  
- **1,905 rows pre-2016** — exactly the historical coverage we needed

**Decision on nasdaq_exteral_data.csv:**  
Since `All_external.csv` already provided pre-2016 coverage, streaming the 23.2 GB nasdaq file was automatically skipped. This saved approximately 60–90 minutes of compute time.

---

### 1.3 Dataset Combination & Deduplication

**Sources merged:**
| Source | Rows | Date Range |
|---|---|---|
| Local FNSPID | 1,502 | 2016–2024 |
| All_external.csv (HuggingFace) | 2,953 | 2009–2020 |

**Overlap:** Both sources cover 2016–2020, creating duplicates. Deduplication was performed by URL matching (exact article duplicates). After deduplication:

- **1,854 unique articles** (2009-08-10 → 2024-01-17)

**Dataset growth:**

| Metric | Before | After |
|---|---|---|
| News articles | 1,502 | 1,854 |
| Usable price rows | 2,035 | **3,797** |
| Training sequences (80%) | ~1,628 | **~3,029** |
| Increase | — | +86% |

The extended dataset covers **15 years** (2009–2024) compared to 8 years originally, exposing the model to multiple market cycles including the 2009 recovery, 2016 commodity downturn, 2020 COVID crash, and 2021–2022 aluminium supercycle.

---

### 1.4 Why AA (Alcoa Corporation)?

AA was chosen as the primary ticker for three reasons:

1. **Commodity sensitivity** — Aluminium prices are driven by macro news (LME prices, tariffs, smelter capacity). This means news sentiment should carry stronger signal than for a company whose price is primarily driven by internal earnings.

2. **Available in FNSPID** — Pre-processed and summarised news already existed locally, reducing setup time.

3. **Single-ticker validation** — The FNSPID paper itself validated on individual tickers. Starting with one ticker allowed us to build a complete, debugged pipeline before scaling.

**AAPL was explored as a second ticker.** Despite having 9,338 articles (5x more than AA), they covered only 2020–2023, giving only 952 usable price rows — too small for reliable LSTM training. This confirmed that data coverage breadth (years) matters more than article count.

---

## Part 2 — Architectural Decisions & Optimisations

### 2.1 Replacing GPT Scoring with FinBERT

**Original FNSPID approach:** GPT-3.5 API was used to score each article as positive, negative, or neutral. This approach has three problems:
1. **Cost** — API calls at scale are expensive
2. **Non-deterministic** — the same article can produce different scores across runs
3. **Not reproducible** — a paid API cannot be independently validated

**Our replacement:** `ProsusAI/finbert` — a BERT model fine-tuned on 10,000 manually labelled financial news sentences. It outputs three calibrated probabilities (positive + negative + neutral = 1.0) that are:
- Free and open source
- Deterministic (same input → same output)
- Domain-specific (trained on financial text, understands terms like "revenue miss", "record earnings", "LME contango")

**Why FinBERT over general BERT:**  
General BERT struggles with financial language. "Alcoa reports negative free cash flow" is negative in finance but would read as ambiguous to general BERT. FinBERT was specifically trained to handle this.

---

### 2.2 Confidence-Weighted Sentiment Aggregation

**Problem with simple mean:**  
On days with multiple articles, a naive approach averages all scores equally. This means a vague article ("AA stock moves today", FinBERT confidence = 0.34) contributes equally to a strong article ("AA misses earnings by 40%", FinBERT confidence = 0.97). The vague article dilutes the signal.

**Solution: confidence weighting**  

$$\text{daily\_sentiment} = \frac{\sum_i \text{confidence}_i \times \text{score}_i}{\sum_i \text{confidence}_i}$$

where $\text{confidence}_i = \max(\text{positive}_i, \text{negative}_i, \text{neutral}_i)$

High-confidence articles (FinBERT is certain) dominate the daily score. Low-confidence articles (FinBERT is uncertain) contribute minimally.

**Impact observed:** Running the multimodal model with simple mean vs confidence-weighted aggregation showed a measurable improvement in test R² for the multimodal model, validating that signal quality matters as much as signal presence.

---

### 2.3 Exponential Decay for Temporal Integration

**Problem with naive fill:**  
News does not arrive every trading day. Out of 3,797 trading days, only 1,689 have actual news (44.5%). The remaining 2,108 days (55.5%) need a sentiment value.

**Option 1 — Fill with neutral (0.333, 0.333, 0.333):**  
Used in the original FNSPID implementation. Creates artificial cliffs where sentiment jumps from a strong signal to flat neutral the very next day, even though markets do not forget news instantly.

**Option 2 — Exponential decay (chosen):**  
News from yesterday still influences markets today, but with diminishing effect. We model this as:

$$s_t = s_{\text{last}} \times e^{-\lambda \cdot \Delta t}$$

where $\Delta t$ is the number of trading days since the last news article.

**Half-life selection:**  
The original FNSPID used $\lambda = \ln 2$ (half-life = 1 day). This was found to be too aggressive — sentiment collapsed almost instantly between news events, creating noisy spikes that confused the LSTM. We set $\lambda = \ln 2 / 7$ (half-life = **7 days**, one trading week):

| Days since news | Signal remaining |
|---|---|
| 1 day | 90.6% |
| 7 days | 50.0% |
| 14 days | 25.0% |
| 21 days | 12.5% |

This reflects a reasonable market memory window — a significant earnings miss is still partially priced in a week later, but nearly forgotten after a month.

**news_flag column:**  
After decay, a binary `news_flag` column was added:
- `news_flag = 1` → actual FinBERT score from a real article
- `news_flag = 0` → exponentially decayed value from a past article

---

### 2.4 Training Window Restriction

**Problem:** The price data starts in 1970. The news data starts in 2009. Including 1970–2008 would give the LSTM 39 years of rows where all sentiment = 0.333 (flat neutral fill). This teaches the model that flat sentiment is the baseline state — meaning it would effectively learn to ignore sentiment entirely, since the pre-news era dominates the training distribution.

**Decision:** Restrict training to `2009-01-01` onwards, where real news begins. Both models (baseline and attention) use the same restricted dataset, ensuring the comparison is fair.

---

### 2.5 Baseline LSTM — Reference Model

**Purpose:** Establish what is achievable with price data alone, with no news or sentiment. Every subsequent model is judged against this.

**Architecture:**
```
Input: (10 timesteps × 4 features: open, high, low, volume)
→ LSTM(50, return_sequences=True)
→ Dropout(0.2)
→ LSTM(64, return_sequences=False)
→ Dropout(0.2)
→ Dense(128, ReLU)
→ Dense(64, ReLU)
→ Dense(1)
```

**Key finding:** The baseline achieves R² ≈ 0.94 — high because daily stock price follows strong autocorrelation ("tomorrow ≈ today + trend"). This makes it a tough benchmark to beat on price-level metrics.

**Direction accuracy finding:** Despite high R², the baseline predicts price direction (up/down) at only ~49–51% — near random. This reveals that high R² can be achieved by simply predicting "tomorrow ≈ today", without any genuine directional insight.

---

### 2.6 Naive Multimodal LSTM — First Attempt at Fusion

**Approach:** Simply concatenate sentiment features with price features and feed them all into the same LSTM.

```
Features: open, high, low, volume, positive, negative, neutral (7 features)
Same architecture as baseline
```

**Result:** Inconsistent across runs. In some runs it beat the baseline; in others it did not. The high variance (R² std ≈ 0.0168 over multiple runs, vs baseline std ≈ 0.0051) indicated the model was unstable — sentiment features were adding noise as often as signal.

**Root cause analysis:** 55.5% of sentiment values are decay-filled (synthetic). The LSTM cannot distinguish a real news day from a day carrying stale decayed sentiment, treating both equally. This fundamentally limits how much the naive concatenation approach can benefit from sentiment.

---

### 2.7 Cross-Modal Attention — Failed Attempt

**Motivation:** Instead of treating price and sentiment features equally, use a dual-stream architecture where price hidden states query the sentiment stream — paying more attention to sentiment when it is relevant.

**Architecture attempted:**
```
Price stream:    [open,high,low,vol] → LSTM(50) → LSTM(64, seq) ─┐
                                                                   ├─ Attention → fused → Dense
Sentiment stream: [pos,neg,neu]     → Dense(64)                 ─┘
```

**Why it failed:**  
The model stopped training after just 1 effective epoch. Validation loss hit 0.0013 at epoch 1 (a fortunate random initialisation), then diverged immediately. Early stopping triggered at epoch 11, restoring weights from epoch 1 — essentially an untrained model.

**Root cause:** The dual-stream architecture has 107K parameters but only 3,029 training sequences. The complex optimisation landscape (two input paths + cross-modal attention) made stable convergence impossible at this data scale. The resulting test MSE was 99.05 — far worse than baseline.

**Lesson:** Cross-modal attention requires substantially more data or pre-trained representations to optimise stably. Architectural complexity must be matched to dataset size.

---

### 2.8 Temporal Attention LSTM — Successful Architecture

**Insight from the failed cross-modal attempt:** The problem is not which features to attend to, but **which past timesteps to attend to**. On days when real news existed (news_flag=1), the attention model should learn to weight that timestep more heavily than days filled only with decayed sentiment.

**Architecture:**
```
Input: (10 timesteps × 7 features)
→ LSTM(50, return_sequences=True)     # produces hidden state per timestep
→ Dropout(0.2)
→ LSTM(64, return_sequences=True)     # refines, still outputs all 10 states
→ Dropout(0.2)
→ Dense(1, tanh)                      # score each timestep: (batch, T, 1)
→ Softmax(axis=1)                     # normalise over T: weights sum to 1
→ tf.reduce_sum(x × weights, axis=1)  # weighted context: (batch, 64)
→ Dense(128, ReLU) → Dropout(0.2)
→ Dense(64, ReLU) → Dense(1)
```

**Key difference from naive concatenation:**  
The LSTM sees all 7 features equally at every timestep. But the attention layer then decides how much of each day's representation to include in the final context vector. Days with meaningful news events can receive higher weights.

**Initial results:** Improved direction accuracy (51.25%) over baseline (49.41%), but still underperformed baseline on R² in several runs.

---

### 2.9 Architecture Search — Systematic Evaluation

To determine the optimal configuration, a systematic search was conducted across three axes:

| Axis | Options tested |
|---|---|
| Sequence length | T=10 (2 weeks) vs T=20 (4 weeks) |
| Attention type | Single-head vs Multi-head (4 heads) |
| Features | 7 features vs 9 features (+ sentiment momentum + sentiment change) |

**Method:** Each configuration was trained 3 times with different seeds (42, 43, 44) and results reported as **mean ± std R²** — standard practice to account for training variance.

**Key findings:**

| Finding | Evidence |
|---|---|
| T=20 consistently worse | Every T=20 variant ranked below its T=10 equivalent across all 3 seeds |
| Sentiment momentum (9f) unhelpful | Adding `positive - negative` and its day-over-day change added noise, not signal |
| Multi-head attention unstable | MHA had higher std across seeds; gains were not reproducible |
| T=10 models all competitive | Baseline, Multimodal, Attn all within R² 0.87–0.91 range at T=10 |

**Conclusion:** T=10 with single-head temporal attention and 7 features was confirmed as the optimal configuration.

---

### 2.10 Residual Connection — Key Architectural Improvement

**Problem identified:** The temporal attention model underperformed the baseline on price-level metrics (MSE, R²) despite winning on direction accuracy. Analysis revealed why:

The baseline LSTM's final hidden state naturally carries **recency bias** — due to LSTM's gating mechanism, the most recent timestep (yesterday) has the strongest influence on the final hidden state. This is exactly what you want for stock price prediction: yesterday's price is the best predictor of today's price.

The temporal attention model **replaces** the final hidden state with a weighted sum, discarding this recency bias whenever attention learns non-uniform weights. If attention learns suboptimal weights, the model loses the very thing that made the baseline strong.

**Solution: residual (skip) connection**

```python
attn_context = tf.reduce_sum(x * attn_weights, axis=1)  # attention output (64-dim)
last_hidden  = x[:, -1, :]                               # last timestep (64-dim)
fused        = Concatenate()([attn_context, last_hidden]) # both paths (128-dim)
```

**Why this works:**
- The model now has **two paths** to the prediction head
- **Recency path** (last_hidden): always preserves "yesterday matters most" — same as baseline
- **Attention path** (attn_context): learns which past days had additional signal
- If attention learns nothing useful, the recency path alone matches the baseline
- The model **cannot perform worse** than baseline in theory — it has strictly more information

**Hyperparameter adjustments alongside residual connection:**
- Learning rate: `0.001 → 0.0005` — smaller gradient steps for more stable convergence in the more complex model
- Early stopping patience: `10 → 15` — more epochs before giving up, allowing the dual-path model time to find the optimum

---

### 2.11 Final Results

After all optimisations:

| Model | MSE | MAE | R² | Dir Acc | Recall (Up) |
|---|---|---|---|---|---|
| Baseline LSTM (price only) | 11.51 | 2.46 | 0.9445 | 50.59% | 22.93% |
| **Attention LSTM (final)** | **7.85** | **2.04** | **0.9621** | **51.92%** | **57.60%** |
| Improvement | **+31.79%** | **+17.1%** | **+0.018** | **+1.32%** | **+34.67%** |

**The most striking finding — Recall:**  
The baseline correctly identifies only 22.93% of actual upward price movements (Recall = 22.93%). The attention model identifies 57.60%. For a practitioner making buy decisions based on model output, this is the critical metric — the attention model is nearly 2.5× better at catching real upward moves.

---

## Summary of Design Decisions

| Decision | What was tried | What failed | Final choice | Why |
|---|---|---|---|---|
| Data coverage | Local only (2016–2024) | Too few rows (2,035) | HuggingFace stream (2009–2024) | +86% more training data |
| Sentiment scorer | GPT-3.5 API | Non-deterministic, costly | FinBERT (ProsusAI) | Open, reproducible, domain-specific |
| Daily aggregation | Simple mean | Vague articles dilute signal | Confidence-weighted mean | High-confidence articles dominate |
| No-news fill | Neutral 0.333 | Artificial cliffs, noisy LSTM | Exponential decay (half-life=7d) | Gradual signal decay reflects market memory |
| Sequence length | T=10, T=20 | T=20 consistently worse | T=10 | Last 2 weeks sufficient; longer = noise |
| Fusion method | Naive concat | Unstable with sentiment noise | Temporal attention | Learns which past days matter |
| Cross-modal attention | Dual-stream price+sentiment | Collapsed at epoch 1 (107K params, 3K samples) | Not used | Too complex for dataset size |
| Attention alone | Weighted sum only | Lost recency bias, worse MSE | Attention + residual connection | Keeps recency AND adds attention |
| Extra features | Sentiment momentum (9f) | Added noise consistently | Removed | No consistent improvement across seeds |
| Evaluation | MSE/R² only | Hides direction failure (≈50%) | Added Direction Accuracy + Recall | Practically relevant for trading decisions |

---

## Research Contribution Summary

1. **FinBERT as GPT replacement** — Demonstrated that open-source domain-specific models can replace paid API-based scoring with comparable or better results.

2. **Confidence-weighted aggregation** — A simple but effective improvement over naive averaging that amplifies high-signal articles.

3. **Residual attention architecture** — A novel combination that preserves the recency advantage of standard LSTM while adding learnable temporal attention, consistently outperforming both pure LSTM and pure attention models.

4. **Direction accuracy as primary metric** — Showed that R² alone is misleading for stock prediction (high R² achievable by lag-1 autoregression), and proposed direction accuracy + recall as more meaningful evaluation metrics.
