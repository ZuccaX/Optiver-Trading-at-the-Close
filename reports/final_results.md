# Final Results

The project compares tabular, sequential, and ensemble methods for predicting short-term price movement in the Optiver closing auction setting.

## Test Set Performance

| Model | MAE | RMSE | R2 |
|---|---:|---:|---:|
| XGBoost | 5.87348 | 8.80134 | 0.01703 |
| GRU | 5.80721 | 8.68048 | 0.02462 |
| Transformer | 5.81066 | 8.68587 | 0.02341 |
| GRU + Transformer (0.5 / 0.5) | 5.80361 | 8.67655 | 0.02550 |
| Ensemble, equal weight | 5.80136 | 8.67631 | 0.02556 |
| Ensemble, weighted (0.2 / 0.3 / 0.5) | **5.80127** | **8.67533** | **0.02578** |

The best model by MAE is the weighted late-fusion ensemble combining XGBoost, GRU, and Transformer predictions.

## Model Pipeline

```mermaid
graph TD
    A[Raw Optiver auction data] --> B[Cleaning and feature engineering]
    B --> C1[2D tabular features]
    B --> C2[3D sliding-window tensors]
    C1 --> D1[XGBoost]
    C2 --> D2[Stacked GRU]
    C2 --> D3[Time-Series Transformer]
    D1 --> E[Prediction alignment by row_id]
    D2 --> E
    D3 --> E
    E --> F[Late-fusion ensemble]
    F --> G[MAE, RMSE, R2 evaluation]
```
