# Handoff T-metrics
by me-agy at 2026-12-04T16:45:57.864Z

## Summary
Implemented accuracy and confusion matrix evaluation metrics in src/metrics.py with unit tests in tests/test_metrics.py (11 passed).

## Contracts
- src/metrics.py exports accuracy(y_true, y_pred), confusion_matrix(y_true, y_pred, num_classes=None), per_class_accuracy(cm), format_confusion_matrix(cm, class_names=None), and evaluate_predictions(y_true, y_pred, num_classes=None).
- Accepts 1D integer class indices or 2D logits/probabilities (argmax over axis=1) as lists, NumPy arrays, or torch.Tensor-like objects without requiring torch.

## Gotchas
- none

## Follow-ups
- none
