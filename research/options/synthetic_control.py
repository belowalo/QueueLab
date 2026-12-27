"""Synthetic positive and negative controls for predicting first FIFO execution.
A one-unit child joins at the back. Each earlier order independently cancels
with probability 1/2. Then one market order consumes a known volume. No fees.
"""
import random
from statistics import mean
from itertools import product

def match(sizes, cancelled, flow):
    remaining = flow
    for size, removed in zip(sizes, cancelled, strict=True):
        if not removed:
            remaining -= size
            if remaining <= 0:
                return False
    return remaining > 0

def test_control():
    rng = random.Random(41)
    for flow in (5, 10):
        histories = [(10,), (5, 5)]
        truth = []
        for queue in histories:
            flags = list(product([True, False], repeat=len(queue)))
            truth.append(mean(match(queue, f, flow) for f in flags))
        pooled = mean(truth)
        expected = mean((p-pooled)**2 for p in truth)
        differences = []
        for _ in range(20000):
            index = rng.randrange(2)
            queue = histories[index]
            y = match(queue, [rng.random()<0.5 for _ in queue], flow)
            differences.append((y-pooled)**2-(y-truth[index])**2)
        assert truth == ([0.5,0.25] if flow==5 else [0.5,0.75])
        assert abs(mean(differences)-expected)<0.004
        print('flow',flow,'order-aware',truth,'aggregate',pooled,
              'expected Brier gain',expected,'observed',round(mean(differences),6))
    # Negative control: changing IDs without changing the size partition.
    for flags in product([True, False],repeat=2):
        for flow in range(12):
            assert match((5,5),flags,flow) == (flow > 5 * (2-sum(flags)))
    # At 11 units both partitions always fill. Information gain must vanish.
    assert all(match(queue,flags,11) for queue in histories
               for flags in product([True,False],repeat=len(queue)))

if __name__=='__main__':
    test_control()
