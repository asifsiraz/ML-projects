"""Train on a synthetic route grammar with held-out city pairs."""
import argparse
import numpy as np
from .model import Decoder, softmax


def run(steps=600):
    cities = ["goa", "delhi", "pune", "kochi", "jaipur", "mumbai"]
    lines = [[], []]
    for i, start in enumerate(cities):
        for j, end in enumerate(cities):
            if i != j:
                lines[int(j == (i+1) % len(cities))].append(f"from {start} to {end}\n")
    vocab = sorted(set("".join(lines[0])))
    train, test = [np.array([vocab.index(c) for c in "".join(split)]) for split in lines]
    model = Decoder(len(vocab))
    rng = np.random.default_rng(42)
    m, v = [{k: np.zeros_like(w) for k, w in model.p.items()} for _ in range(2)]

    def evaluate():
        losses = []
        for i in range(0, len(test)-1, model.context):
            chunk = test[i:i+model.context+1]
            loss, _ = model.forward(chunk[:-1], chunk[1:])
            losses.extend([loss] * (len(chunk)-1))
        return np.mean(losses)

    print(f"Initial held-out loss: {evaluate():.3f} nats/character")
    for step in range(1, steps+1):
        i = rng.integers(len(train)-model.context)
        batch = train[i:i+model.context+1]
        _, grads = model.forward(batch[:-1], batch[1:])
        for name, g in grads.items():
            m[name] = .9*m[name] + .1*g
            v[name] = .999*v[name] + .001*g*g
            corrected = m[name] / (1-.9**step)
            model.p[name] -= .003*corrected / (np.sqrt(v[name]/(1-.999**step))+1e-8)
    print(f"Final held-out loss: {evaluate():.3f} nats/character")
    ids = [vocab.index(c) for c in "from "]
    for _ in range(90):
        logits = model.forward(np.array(ids[-model.context:]))[-1]
        ids.append(rng.choice(len(vocab), p=softmax(logits / .8)))
    print("".join(vocab[i] for i in ids))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=600)
    steps = parser.parse_args().steps
    if steps < 0:
        parser.error("Steps must be nonnegative")
    run(steps)
