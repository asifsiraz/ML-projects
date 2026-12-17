"""One pre-norm decoder block. All tensors use (time, features) unless noted."""
import numpy as np


def softmax(x):
    p = np.exp(x - x.max(axis=-1, keepdims=True))
    return p / p.sum(axis=-1, keepdims=True)


def norm(x):
    z = x - x.mean(axis=1, keepdims=True)
    inv = (np.mean(z**2, axis=1, keepdims=True) + 1e-5)**-0.5
    return z * inv, inv


def norm_grad(g, z, inv):
    return inv * (g - g.mean(1, keepdims=True) - z * (g*z).mean(1, keepdims=True))


class Decoder:
    def __init__(self, vocab, context=24, width=32, heads=4, seed=7):
        if any(type(n) is not int or n < 1 for n in (width, context, heads, vocab)):
            raise ValueError("Model dimensions must be positive integers")
        if width % heads:
            raise ValueError("Use positive context and equal head widths")
        self.context, self.heads = context, heads
        rng = np.random.default_rng(seed)
        shapes = dict(token=(vocab, width), position=(context, width),
                      qkv=(width, 3*width), out=(width, width),
                      up=(width, 2*width), down=(2*width, width),
                      readout=(width, vocab))
        self.p = {k: rng.normal(0, width**-0.5, shape) for k, shape in shapes.items()}

    def forward(self, ids, targets=None):
        def checked(values):
            arr = np.asarray(values)
            if (arr.ndim != 1 or arr.dtype.kind not in "iu" or
                    np.any(arr < 0) or np.any(arr >= len(self.p["token"]))):
                raise ValueError("Expected a vector of valid token IDs")
            return arr

        ids = checked(ids)
        if targets is not None:
            targets = checked(targets)
            if targets.shape != ids.shape:
                raise ValueError("Supply one target per input")
        p, t, h = self.p, len(ids), self.heads
        if not 1 <= t <= self.context:
            raise ValueError("Input length outside context")
        x = p["token"][ids] + p["position"][:t]
        a, ia = norm(x)
        # Split packed projections into (heads, time, head width).
        q, k, v = (a @ p["qkv"]).reshape(t, 3, h, -1).transpose(1, 2, 0, 3)
        scale = q.shape[-1]**-0.5
        scores = (q @ k.swapaxes(1, 2)) * scale
        scores[:, np.triu(np.ones((t, t), dtype=bool), 1)] = -np.inf
        weights = softmax(scores)
        mix = (weights @ v).transpose(1, 0, 2).reshape(t, -1)
        r = x + mix @ p["out"]
        b, ib = norm(r)
        hidden = np.maximum(0, b @ p["up"])
        z, iz = norm(r + hidden @ p["down"])
        logits = z @ p["readout"]
        if targets is None:
            return logits

        rows = np.arange(t)
        loss = (np.logaddexp.reduce(logits, axis=1) - logits[rows, targets]).mean()
        dl = softmax(logits)
        dl[rows, targets] -= 1
        dl /= t
        grad = {"readout": z.T @ dl}
        dy = norm_grad(dl @ p["readout"].T, z, iz)
        grad["down"] = hidden.T @ dy
        du = (dy @ p["down"].T) * (hidden > 0)
        grad["up"] = b.T @ du
        dr = dy + norm_grad(du @ p["up"].T, b, ib)
        grad["out"] = mix.T @ dr
        dm = (dr @ p["out"].T).reshape(t, h, -1).transpose(1, 0, 2)
        dv = weights.swapaxes(1, 2) @ dm
        dw = dm @ v.swapaxes(1, 2)
        # Softmax vector-Jacobian product, including zeroed future positions.
        ds = weights * (dw - (weights*dw).sum(-1, keepdims=True)) * scale
        dq, dk = ds @ k, ds.swapaxes(1, 2) @ q
        packed = np.stack([dq, dk, dv]).transpose(2, 0, 1, 3).reshape(t, -1)
        grad["qkv"] = a.T @ packed
        dx = dr + norm_grad(packed @ p["qkv"].T, a, ia)
        grad["position"] = np.zeros_like(p["position"])
        grad["position"][:t] = dx
        grad["token"] = np.zeros_like(p["token"])
        np.add.at(grad["token"], ids, dx)
        return loss, grad
