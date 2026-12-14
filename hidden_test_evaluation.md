# Hidden Test Evaluation

I used the model saved in Stage 1 to predict the hidden test set. I did not retrain or change the model.

## Accuracy

The model got **75.7%** of the 600 hidden test reviews correct (454 out of 600).

## Confusion Matrix

- Actual negative: 221 predicted negative, 79 predicted positive
- Actual positive: 67 predicted negative, 233 predicted positive

- 221 of 300 negative reviews were correct.
- 233 of 300 positive reviews were correct.

## Comparison with Public Test

- Public test accuracy: 76.0%
- Hidden test accuracy: 75.7%

The results are almost the same, so the model works about the same on new reviews. On the public test the model did better on negative reviews, and on the hidden test it did a little better on positive reviews.

## Next Steps

- Try a pretrained model, so it does better on words not in the training data.
- Focus more on the end of the review, where reviewers usually give their final opinion.
- Handle "not", so that "not good" is not read as "good".

## Files

- stage2_notebook.ipynb: loads the Stage 1 model and evaluates the hidden test set
- hidden_test_predictions.csv: hidden test predictions (id, predicted_label)
