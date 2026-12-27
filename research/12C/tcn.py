"""Two-tap dilated causal convolution and analytic reverse pass."""

import numpy as np

RESIDUAL_SCALE = np.sqrt(0.5)


def initialize(features, width, dilations, seed):
    rng = np.random.default_rng(seed)

    def layer(inputs, units):
        scale = np.sqrt(2 / (inputs + units))
        return rng.normal(0, scale, (inputs, units)), np.zeros(units)

    weights = {}
    layers = [("input", features, width), ("output", width, 1)]
    layers.extend((f"conv{i}", width*2, width) for i in range(len(dilations)))
    for name, inputs, units in layers:
        weights[name], weights[name + "_bias"] = layer(inputs, units)
    return weights


def forward(weights, tokens, valid, dilations):
    mask = valid[..., None]
    projected = np.tanh(tokens @ weights["input"] + weights["input_bias"]) * mask
    hidden = projected
    layers = []
    for i, dilation in enumerate(dilations):
        lagged = np.zeros_like(hidden)
        lagged[:, dilation:] = hidden[:, :-dilation]
        inputs = np.concatenate((hidden, lagged), axis=-1)
        name = f"conv{i}"
        nonlinear = np.tanh(inputs @ weights[name] + weights[name + "_bias"])
        hidden = (hidden + nonlinear) * RESIDUAL_SCALE * mask
        layers.append((inputs, nonlinear))
    scores = hidden @ weights["output"] + weights["output_bias"]
    return scores[..., 0], (tokens, mask, projected, layers, hidden)


def backward(weights, cache, errors, dilations):
    tokens, mask, projected, layers, hidden = cache
    gradients = {}

    def linear(name, features, derivative):
        flat = derivative.reshape(-1, derivative.shape[-1])
        gradients[name] = features.reshape(-1, features.shape[-1]).T @ flat
        gradients[name + "_bias"] = flat.sum(axis=0)
        return derivative @ weights[name].T

    grad = linear("output", hidden, errors[..., None])
    for i in reversed(range(len(dilations))):
        dilation = dilations[i]
        inputs, nonlinear = layers[i]
        grad = grad * mask * RESIDUAL_SCALE
        from_conv = linear(f"conv{i}", inputs, grad * (1 - nonlinear**2))
        current, delayed = np.split(from_conv, 2, axis=-1)
        grad = grad + current
        grad[:, :-dilation] += delayed[:, dilation:]

    input_grad = grad * (1 - projected**2) * mask
    flat = input_grad.reshape(-1, input_grad.shape[-1])
    gradients["input"] = tokens.reshape(-1, tokens.shape[-1]).T @ flat
    gradients["input_bias"] = flat.sum(axis=0)
    return gradients


def loss(scores, labels):
    logits = scores[:, -1]
    probabilities = np.exp(-np.logaddexp(0, -logits))
    errors = np.zeros_like(scores)
    errors[:, -1] = (probabilities - labels) / len(labels)
    return float(np.mean(np.logaddexp(0, logits) - labels * logits)), errors
