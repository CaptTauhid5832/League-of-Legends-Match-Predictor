# League of Legends Match Predictor
# Final Project IBM-Introduction to Neural Networks with PyTorch

A logistic regression model built with PyTorch that predicts whether a League of Legends match will be won or lost from in-game player statistics.

## Dataset

`league_of_legends_data_large.csv`: 1,000 matches, 8 features and 1 target.

| Feature | Description |
|---|---|
| kills | Number of kills |
| deaths | Number of deaths |
| assists | Number of assists |
| gold_earned | Total gold earned |
| cs | Creep score (minions killed) |
| wards_placed | Wards placed |
| wards_killed | Enemy wards destroyed |
| damage_dealt | Total damage dealt |
| **win** | Target: 1 = win, 0 = loss |

## Requirements

```
pip install numpy pandas torch matplotlib scikit-learn
```

Tested with Python 3.15 and PyTorch 2.14+.

## Project Steps

1. **Data loading and preprocessing:** load the CSV, split 80/20 into train and test sets (`random_state=42`), standardize with `StandardScaler`, and convert to PyTorch tensors.
2. **Model:** `LogisticRegressionModel`, a single `nn.Linear(8, 1)` layer with a sigmoid activation.
3. **Training:** 1,000 epochs with `BCELoss` and `SGD` (lr = 0.01).
4. **Optimization:** retrain with L2 regularization (`weight_decay=0.01`).
5. **Evaluation:** confusion matrix, ROC curve and AUC, and a classification report.
6. **Model persistence:** save the weights with `torch.save(model.state_dict(), ...)`, reload them, and check that the test accuracy is unchanged.
7. **Hyperparameter tuning:** compare learning rates of 0.01, 0.05 and 0.1 over 100 epochs each.
8. **Feature importance:** rank features by their learned weights.

## Results

| Model | Train Accuracy | Test Accuracy |
|---|---|---|
| Baseline | 54.75% | 50.00% |
| L2 regularized | 54.87% | 52.50% |

- **ROC AUC:** 0.50
- **Best learning rate:** 0.01 (52.00% test accuracy)
- **Top features:** `gold_earned`, `kills`, `wards_placed` (positive influence on winning)

## Interpretation

The model performs close to random guessing (AUC ≈ 0.50). These 8 features have weak linear predictive power for match outcomes. Gold earned, kills and wards placed have the strongest positive weights, and deaths has a negative weight, which fits how the game is played. All the weights are small, though.

Possible improvements:
- Use non-linear models such as a neural network or gradient boosting.
- Engineer new features such as KDA ratio and gold per minute.
- Use a larger or richer dataset.

## Files

| File | Description |
|---|---|
| `Final_Project_League_of_Legends.ipynb` | Main notebook |
| `league_of_legends_data_large.csv` | Dataset |
| `lol_logistic_model.pth` | Saved model weights |
| `README.md` | This file |
