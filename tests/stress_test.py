import collections
import random
import sys
import time

import torch
import torch.nn.functional as F

import scatter_conv_rot as S

count = int(sys.argv[1]) if len(sys.argv) > 1 else 200
random.seed(5)
torch.manual_seed(5)
start, wrong, runs = time.time(), 0, collections.Counter()
for number in range(count):
    banks = number % 4 + 1
    N = random.choice([1, 1, 2, 3])
    H = random.choice([1, 2, 3, 13, 14, 15, 16, 17, 29, 30, 31, 32, 33, 46, 47, 48, 49, 62, 63, 64, 65, 79])
    W = random.choice([1, 2, 3, 14, 15, 16, 17, 30, 31, 32, 45, 46, 65])
    C = random.choice([1, 2, 3, 4, 7, 8, 12, 16, 17, 24, 32, 40, 72])
    K = random.choice([1, 2, 5, 8, 9, 15, 16, 17, 24, 31, 32, 33, 48, 64, 65, 96, 128, 130])
    if N*H*W*C*K*banks > 3e6:
        N, C, K = 1, min(C, 17), min(K, 17)
    layouts, types = [torch.contiguous_format, torch.channels_last], [torch.float32, torch.float16]
    x = torch.randint(-1, 2, (N, C, H, W)).to(random.choice(types)).contiguous(memory_format=random.choice(layouts))
    dtype = random.choice(types)
    filters = [(torch.randint(-2, 3, (K, C, 3, 3)).float()*4*banks).to(dtype).contiguous(memory_format=random.choice(layouts)) for _ in range(banks)]
    responses = torch.stack([F.conv2d(x.double(), torch.rot90(w.double(), -r, (2, 3)), padding=1) for w in filters for r in range(4)])
    average, maximum = responses.mean(0), responses.amax(0)
    first_winner = (responses == maximum).int().argmax(0)
    given = filters[0] if banks == 1 and random.random() < 0.5 else filters
    cases = [(None, average, maximum, first_winner)]
    if banks == 2:
        steer = [(random.randint(-2, 2), random.randint(-2, 2)) for _ in range(random.choice([1, 2, 4, 16]))]
        steered = torch.stack([a*responses[r] + b*responses[4 + r] for a, b in steer for r in range(4)])
        cases.append((steer, None, steered.amax(0), (steered == steered.amax(0)).int().argmax(0)))
        if len(steer) in (1, 2):
            cases[1] = (steer, steered.mean(0), *cases[1][2:])
    for steer, average, maximum, first_winner in cases:
        for pool in ('avg', 'max'):
            if pool == 'avg' and average is None:
                continue
            for half_sums in (False, True):
                packed = S.pack(given, pool, half_sums, steer)
                names = S.variants(x, given, pool, half_sums)
                for index in range(-1, len(names)):
                    S.force_variant(index)
                    torch.backends.cudnn.benchmark = random.random() < 0.5
                    reuse = packed if index >= 0 else None
                    if pool == 'max' and (random.random() < 0.5 or index < 0):
                        y, winner = S.forward_max(x, given, half_sums, steer, reuse)
                        ok = torch.equal(winner.long(), first_winner)
                    else:
                        y, ok = S.forward(x, given, pool, half_sums, steer, reuse), True
                    ok = ok and y.dtype == x.dtype and torch.equal(y.double(), average if pool == 'avg' else maximum)
                    if index >= 0:
                        what = f"{banks} filters{' steered' if steer else ''}" if pool == 'max' else 'any filters'
                        runs[f"{pool}, {names[index]}, {what}, FP{16 if half_sums else 32} sums"] += 1
                    wrong += not ok
                    if not ok:
                        print('WRONG', tuple(x.shape), f'{banks} x', tuple(filters[0].shape), x.dtype, dtype, pool, steer,
                              names[index] if index >= 0 else 'automatic', 'FP16 sums' if half_sums else 'FP32 sums', flush=True)
    S.force_variant(-1)
print(f'{count} random shapes, {len(runs)} kernel variants, {sum(runs.values())} runs (at least {min(runs.values())} per variant),'
      f' {wrong} wrong, {time.time() - start:.0f} s')
sys.exit(wrong > 0)
