# Tiny GPT in NumPy

[Model](model.py) · [Training loop](train.py) · [Tests](../test_portfolio.py)

Train a one-block, character-level decoder on synthetic routes. This educational implementation uses the decoder architecture explored in Sebastian Raschka’s *Build a Large Language Model (From Scratch)*. It uses manual differentiation and a small synthetic dataset so every gradient can be checked on CPU.

```bash
python -m tiny_gpt.train --steps 600
python -m unittest test_portfolio.ModelTests -v
```

## What happens in one step?

A window of 25 characters produces 24 inputs and the same sequence shifted one character ahead as targets. Token and position embeddings sum to a 24 × 32 matrix. Four attention heads each use eight features. Each head computes

$$A = \operatorname{softmax}(QK^T/\sqrt{8} + M)$$

The mask adds negative infinity above the diagonal so the model cannot see future targets. The heads mix values, concatenate and project back to 32 features. Residual connections surround attention and a 32 → 64 → 32 ReLU network. Layer normalization has no learned scale or bias. Adam updates every parameter using cross-entropy gradients.

## Experiment

Six cities produce 30 directed routes excluding self-trips. Six ordered pairs are reserved before training. All city names and the sentence pattern occur in training.

| CPU run · seed 7 for weights, 42 for sampling | Held-out loss (nats per character) |
| --- | ---: |
| Initial | 3.437 |
| After 600 updates | 0.272 |

This measures learning a repetitive grammar. Generated pairs can be arbitrary and the model has no knowledge of real routes. Try 10 updates to see how quickly it learns the common prefix. The tests perturb future tokens and compare every scalar gradient of a reduced model with centered finite differences.
