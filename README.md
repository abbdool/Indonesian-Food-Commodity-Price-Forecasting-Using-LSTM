# Indonesian Food Commodity Price Forecasting Using LSTM

## 1. Introduction

This project applies a Long Short-Term Memory (LSTM) neural network to
forecast Indonesian food commodity prices. It uses historical price
movements from multiple commodities to predict their next-step price
changes.

## 2. Case Description

Food commodity prices can fluctuate over time and show different
patterns across commodities. This project investigates whether an LSTM
model can learn these patterns from historical data and use them to
estimate the next observed price.

The model uses the previous **30 observations** of **27 commodities** to
predict the next-step percentage change for all 27 commodities
simultaneously. The predicted percentage changes are then converted back
into prices.

-   **Problem:** Multivariate time-series forecasting
-   **Model:** Stacked Long Short-Term Memory (LSTM)
-   **Input window:** 30 time steps
-   **Input features:** 27 commodity price-change series
-   **Output:** Next-step percentage changes for 27 commodities
-   **Forecast type:** One-step-ahead prediction

## 3. Data Description

**Dataset:** Indonesia Fiscal Pressure\
**Source:** [Hugging Face --
raihanpka/indonesia-fiscal-pressure](https://huggingface.co/datasets/raihanpka/indonesia-fiscal-pressure)

The original dataset contains **84,203 records and 6 columns**, covering
**May 20, 2013 to June 15, 2026**. It includes several indicators,
regions, measurement units, and data sources.

For this experiment, the data was filtered using: - Source containing
`PIHPS` - Region: `NASIONAL` - Unit: `IDR_per_kg`

After filtering, duplicate/conflicting observations were handled, and
the 27 commodity indicators with a common date range were selected. The
final modeling dataset contains:

  Description                                                        Value
  --------------------------------- --------------------------------------
  Commodities                                                           27
  Observations                                                       1,776
  Period used                         January 1, 2018 -- November 26, 2024
  Price unit                                                    IDR per kg
  Missing values in final dataset                                        0

**Important:** Although the original dataset extends to June 2026, the
27 selected PIHPS commodity series used in this notebook have a common
complete date range only through November 26, 2024. Therefore, the model
was trained and tested on data ending in 2024, not 2026.

### Preprocessing

1.  Filter PIHPS records for the national region and IDR-per-kg unit.
2.  Remove invalid values and handle duplicate or conflicting
    date--commodity records.
3.  Transform the data into a table with dates as rows and commodities
    as columns.
4.  Keep the common date range across the selected 27 commodities and
    remove rows with missing values.
5.  Calculate percentage price changes using `pct_change()`.
6.  Split the data chronologically into training, validation, and
    testing sets.
7.  Standardize the percentage changes using `StandardScaler`, fitted on
    the training set only.
8.  Generate sequences using a 30-step look-back window.

### Data Split

  Set            Samples Date range                   Share
  ------------ --------- -------------------------- -------
  Training         1,242 2018-01-02 -- 2022-11-09       70%
  Validation         266 2022-11-10 -- 2023-11-16       15%
  Testing            267 2023-11-17 -- 2024-11-26       15%

The resulting sequence shapes are: - `X_train`: `(1212, 30, 27)` and
`y_train`: `(1212, 27)` - `X_val`: `(266, 30, 27)` and `y_val`:
`(266, 27)` - `X_test`: `(267, 30, 27)` and `y_test`: `(267, 27)`

## 4. Performance Analysis

### Model Architecture

  Layer     Configuration
  --------- -----------------------------------
  Input     30 time steps × 27 features
  LSTM      64 units, `return_sequences=True`
  Dropout   0.2
  LSTM      32 units
  Dropout   0.2
  Dense     27 output units

The model has **36,859 trainable parameters**.

### Training Configuration

  Parameter                          Value
  ---------------------------------- ---------------------------
  Optimizer                          Adam
  Learning rate                      0.001
  Loss function                      Mean Squared Error (MSE)
  Training metric                    Mean Absolute Error (MAE)
  Maximum epochs                     100
  Batch size                         32
  Early stopping patience            15
  Learning-rate reduction patience   7
  Shuffle                            False
  Random seed                        42

Training stopped at epoch 18, and the weights from the best
validation-loss epoch (epoch 3) were restored.

### Test Results

The model was evaluated against a baseline that predicts the next price
using the previous observed price.

  Metric         LSTM   Baseline
  -------- ---------- ----------
  MAE        323.3568   311.0972
  RMSE       602.6478   603.7510
  R²           0.8903     0.8897

These values are the **average of the metric scores calculated
separately for each of the 27 commodities**.

### Interpretation

-   The LSTM achieved a slightly lower average RMSE than the baseline.
-   Its average R² was also slightly higher.
-   However, its average MAE was higher than the baseline.
-   The LSTM achieved a lower MAE for 2 of 27 commodities and a lower
    RMSE for 11 of 27 commodities.
-   All 27 commodities had a positive LSTM R² score.

Overall, the LSTM learned useful patterns from the historical price
changes, but it did not outperform the simple previous-price baseline on
every metric. The results show that a more complex model does not
necessarily produce more accurate forecasts for every commodity.

**Evaluation note:** The notebook reconstructs each test-day price using
the previous observed price. This is a rolling one-step-ahead
evaluation, rather than a recursive forecast of the entire test period
without updating with actual observations.

## 5. Coding

The complete implementation is provided in Google Colab.

**Google Colab Notebook:** https://colab.research.google.com/drive/1ARtevSxYv0Gv0kO53pGKmf4CI76XCEdf?usp=sharing


The notebook covers: 1. Installing and importing the required libraries.
2. Loading the dataset from Hugging Face. 3. Filtering and preprocessing
the commodity price data. 4. Creating the multivariate time-series
dataset. 5. Splitting and scaling the data. 6. Generating 30-step input
sequences. 7. Building and training the LSTM model. 8. Predicting price
changes and reconstructing prices. 9. Evaluating the model against the
baseline. 10. Visualizing actual prices, LSTM predictions, and baseline
predictions.

### Libraries

-   TensorFlow / Keras
-   Hugging Face Datasets
-   Pandas
-   NumPy
-   Scikit-learn
-   Matplotlib
-   Seaborn

------------------------------------------------------------------------

**Project:** Indonesian Food Commodity Price Forecasting Using LSTM\
**Task:** RNN and LSTM Practice\
**Model:** Long Short-Term Memory (LSTM)
