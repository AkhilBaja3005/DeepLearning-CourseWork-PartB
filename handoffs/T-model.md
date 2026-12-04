# Handoff T-model
by akhilkumarbaja at 2026-12-04T16:41:22.688Z

## Summary
MnistCNN in src/model.py on branch claude/T-model @ fc9ad93 (not merged to main)

## Contracts
- build_model(num_classes=10) -> MnistCNN; forward: (N,1,28,28) float -> logits (N,10)

## Gotchas
- PyTorch assumed; untested, torch not installed locally

## Follow-ups
- T-train: use CrossEntropyLoss on logits
