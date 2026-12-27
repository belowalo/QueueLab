"""Small causal sequence encoder with analytic NumPy gradients."""

import numpy as np


def initialize(rng, features, width, outputs):
    def layer(inputs, units):
        scale = np.sqrt(2 / (inputs + units))
        return rng.normal(0, scale, size=(inputs, units)), np.zeros(units)

    a, ab = layer(features, width)
    b, bb = layer(2 * width, width)
    c, cb = layer(width, outputs)
    return dict(a=a, ab=ab, b=b, bb=bb, c=c, cb=cb)


def forward(weights, tokens, valid):
    mask = valid[..., None]
    first = np.tanh(tokens @ weights["a"] + weights["ab"]) * mask
    # Strictly earlier positions feed the context. Only the pointwise branch
    # sees the current input, which is hidden at reconstruction positions.
    previous_count = np.maximum(np.cumsum(mask, axis=1) - mask, 1)
    earlier = (np.cumsum(first, axis=1) - first) / previous_count
    joined = np.concatenate((first, earlier), axis=-1)
    hidden = np.tanh(joined @ weights["b"] + weights["bb"])
    output = hidden @ weights["c"] + weights["cb"]
    return output, (tokens, mask, first, previous_count, joined, hidden)


def backward(weights, cache, error):
    tokens, mask, first, previous_count, joined, hidden = cache
    error2 = (error @ weights["c"].T) * (1 - hidden**2)
    direct, context = np.split(error2 @ weights["b"].T, 2, axis=-1)
    scaled = context / previous_count
    from_later = np.flip(np.cumsum(np.flip(scaled, axis=1), axis=1), axis=1) - scaled
    error1 = (direct + from_later) * (1 - first**2) * mask

    def layer_grad(x, grad):
        flat = grad.reshape(-1, grad.shape[-1])
        return x.reshape(-1, x.shape[-1]).T @ flat, flat.sum(axis=0)

    a, ab = layer_grad(tokens, error1)
    b, bb = layer_grad(joined, error2)
    c, cb = layer_grad(hidden, error)
    return dict(a=a, ab=ab, b=b, bb=bb, c=c, cb=cb)


def sigmoid(z):
    return np.exp(-np.logaddexp(0, -z))


def supervised_loss(scores, labels):
    logits = scores[:, -1, 0]
    error = np.zeros_like(scores)
    error[:, -1, 0] = (sigmoid(logits) - labels) / len(labels)
    return float(np.mean(np.logaddexp(0, logits) - labels * logits)), error


def reconstruction_loss(scores, target, masked):
    residual = (scores - target)[masked]
    error = np.zeros_like(scores)
    error[masked] = (2 / residual.size) * residual
    return float(np.mean(residual**2)), error


def hide_block(tokens, valid, length, rng):
    """Hide one contiguous block of real positions, leaving real context before it."""
    first_real = valid.shape[1] - valid.sum(axis=1)
    start = rng.integers(first_real + 1, valid.shape[1] - length + 1)
    positions = np.arange(valid.shape[1])
    masked = (positions >= start[:, None]) & (positions < start[:, None] + length)
    hidden = tokens.copy()
    hidden[masked] = 0
    hidden[..., -1] = masked
    return hidden, masked


class Adam:
    def __init__(self, weights, lr):
        self.lr = lr
        self.step = 0
        self.mean = {k: np.zeros_like(v) for k, v in weights.items()}
        self.square = {k: np.zeros_like(v) for k, v in weights.items()}

    def update(self, weights, gradients):
        self.step += 1
        for key, grad in gradients.items():
            mean = self.mean[key]
            square = self.square[key]
            mean *= 0.9
            mean += 0.1 * grad
            square *= 0.999
            square += 0.001 * grad**2
            corrected_mean = mean / (1 - 0.9**self.step)
            corrected_square = square / (1 - 0.999**self.step)
            weights[key] -= self.lr * corrected_mean / (np.sqrt(corrected_square) + 1e-8)
