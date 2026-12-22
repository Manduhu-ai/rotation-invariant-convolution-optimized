import argparse
import math
import random
import statistics
import sys
import time

import torch
import torch.nn.functional as F

import cudnn_conv_rot as cudnn
import scatter_conv_rot as scatter

NCHW, NHWC = torch.contiguous_format, torch.channels_last

CHECK_SHAPES = [
    (4, 3, 40, 1, 1), (2, 1, 1, 9, 17), (2, 3, 5, 9, 17), (1, 16, 16, 14, 14), (1, 8, 8, 15, 13), (2, 24, 40, 16, 29),
    (1, 4, 10, 28, 15), (1, 19, 33, 30, 7), (3, 64, 8, 20, 20), (1, 80, 24, 14, 33), (1, 5, 7, 2, 43),
    (1, 16, 32, 66, 17), (1, 8, 70, 47, 31),
]
LARGE_CHECK_SHAPES = [(1, 16, 64, 256, 256), (2, 64, 64, 128, 128), (8, 3, 64, 96, 128), (1, 256, 128, 64, 64), (1, 512, 512, 32, 32)]
UNET_SHAPES = [
    (4, 3, 64, 256, 256), (4, 128, 128, 128, 128), (4, 256, 256, 64, 64), (4, 512, 512, 32, 32), (4, 1024, 1024, 16, 16),
    (4, 2048, 512, 32, 32), (4, 1024, 256, 64, 64), (4, 512, 128, 128, 128), (4, 256, 64, 256, 256),
]
STEER16 = [(math.cos(k*math.pi/8), math.sin(k*math.pi/8)) for k in range(4)]
KINDS = [('FP32', torch.float32, False), ('FP16', torch.float16, False), ('FP16, FP16 sums', torch.float16, True)]


def turned(w, r):
    return torch.rot90(w, -r, (2, 3))


def steered(filters, steer):
    return [a*filters[0] + b*filters[1] for a, b in steer] if steer else filters


def average_filter(filters):
    return sum(turned(w, r) for w in filters for r in range(4))/(4*len(filters))


def definition(x, filters):
    return torch.stack([F.conv2d(x.double(), turned(w.double(), r), padding=1) for w in filters for r in range(4)])


def relative_error(a, b):
    return ((a.double() - b.double()).abs().max()/b.double().abs().max().clamp_min(1e-30)).item()


def rounding_limit(c_in, half_sums):
    return 5e-3*max(1, c_in/64)**0.5 if half_sums else 2e-3


def name_of(shape):
    return '{} x {} -> {}, {} x {}'.format(*shape)


def all_variants(x, filters, pool, half_sums, steer=None):
    results = []
    try:
        for index, name in enumerate(scatter.variants(x, filters, pool, half_sums)):
            scatter.force_variant(index)
            y, winner = scatter.forward_max(x, filters, half_sums, steer) if pool == 'max' else (scatter.forward(x, filters, pool, half_sums, steer), None)
            results.append((name, y, winner))
    finally:
        scatter.force_variant(-1)
    return results


def check(device):
    saved = torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    shapes = CHECK_SHAPES + (LARGE_CHECK_SHAPES if device.type == 'cuda' else [])
    cases = [('4 rotations', 1, None, None), ('8 rotations', 2, None, None), ('12 rotations', 3, None, None), ('16 rotations', 4, None, None),
             ('16 steered rotations', 2, STEER16, [(1, 0), (1, 1), (0, 1), (-1, 1)])]
    data = torch.Generator()

    def normal(*size):
        return torch.randn(size, generator=data).to(device)

    def integers(largest, *size):
        return torch.randint(-largest, largest + 1, size, generator=data).float().to(device)

    print('Every variant of the scatter kernels against cuDNN and against the definition (one convolution per rotation, with')
    print('rot90 filters). Each line shows the worst of five cases: 4, 8, 12 and 16 rotations of 1, 2, 3 and 4 filters, and')
    print('16 rotations steered from 2 filters.')
    print(f"{'N x Cin -> Cout, H x W':26} {'type':5} {'pool':4} {'integers':>9} {'vs cuDNN':>9} {'FP16 sums':>9} {'same':>7}"
          f" {'grad x':>8} {'grad w':>8}")
    print(f"{'':37} {'exact':>9} {'max err':>9} {'max err':>9} {'winner':>7} {'max err':>8} {'max err':>8}")
    failures = 0
    for shape in shapes:
        n, c_in, c_out, h, w = shape
        for dtype in (torch.float32, torch.float16):
            for pool in ('avg', 'max'):
                data.manual_seed(sum(shape))
                problems, exact, errors, same, grad_errors = [], True, {False: 0.0, True: 0.0}, 1.0, [0.0, 0.0]
                for case, count, steer, int_steer in cases:
                    scale = 16 if steer else 4*count
                    ints = integers(1, n, c_in, h, w)
                    if c_in > 64:
                        ints *= torch.rand(ints.shape, generator=data).to(device) < 64/c_in
                    ints = ints.to(dtype)
                    int_filters = [integers(2, c_out, c_in, 3, 3)*scale for _ in range(count)]
                    truth = definition(ints, steered(int_filters, int_steer))
                    truth = (truth.mean(0) if pool == 'avg' else truth.amax(0)).to(dtype)

                    x = normal(n, c_in, h, w).to(dtype).to(memory_format=NHWC)
                    filters = [normal(c_out, c_in, 3, 3) for _ in range(count)]
                    their_filters = steered(filters, steer)
                    theirs, their_winner = (cudnn.forward_max(x, their_filters, 1, 1) if pool == 'max'
                                            else (cudnn.forward(x, their_filters, 1, 1, pool), None))
                    for half_sums in (False, True):
                        sums = ', FP16 sums' if half_sums else ''
                        for name, y, _ in all_variants(ints, int_filters, pool, half_sums, int_steer):
                            if not torch.equal(y, truth):
                                exact, wrong = False, (y.double() - truth.double()).abs()
                                problems.append(f'{case}, {name}{sums}: {int((wrong > 0).sum())} of {wrong.numel()} integers off by up to {wrong.max():.1e}')
                        for name, y, winner in all_variants(x, filters, pool, half_sums, steer):
                            error = relative_error(y, theirs)
                            errors[half_sums] = max(errors[half_sums], error)
                            if not error < rounding_limit(c_in, half_sums):
                                problems.append(f'{case}, {name}{sums}: error {error:.1e}')
                            if pool == 'max' and not half_sums:
                                same = min(same, (winner == their_winner).float().mean().item())
                    del truth

                    grad = normal(n, c_out, h, w).to(dtype)
                    winner = scatter.forward_max(x, filters, steer=steer)[1] if pool == 'max' else None
                    a, bs = x.double().requires_grad_(), [f.double().requires_grad_() for f in filters]
                    responses = definition(a, steered(bs, steer))
                    pooled = responses.mean(0) if pool == 'avg' else responses.gather(0, winner.long()[None])[0]
                    true_x, *true_filters = torch.autograd.grad(pooled, (a, *bs), grad.double())
                    del responses, pooled
                    grad_x, grad_filters = cudnn.backward(x, filters, grad, 1, 1, pool, winner, steer)
                    grad_errors = [max(grad_errors[0], relative_error(grad_x, true_x)),
                                   max(grad_errors[1], *(relative_error(g, t) for g, t in zip(grad_filters, true_filters)))]

                if not same > 0.95:
                    problems.append('the winners differ')
                if not max(grad_errors) < (2e-3 if dtype == torch.float32 else 5e-3):
                    problems.append('the gradients differ')
                failures += bool(problems)
                print(f"{name_of(shape):26} {'FP32' if dtype == torch.float32 else 'FP16':5} {pool:4} {'yes' if exact else 'NO':>9}"
                      f" {errors[False]:9.1e} {errors[True]:9.1e} {f'{100*same:.1f}%' if pool == 'max' else '-':>7}"
                      f" {grad_errors[0]:8.1e} {grad_errors[1]:8.1e}{'   <-- FAILED ' if problems else ''}{'; '.join(problems)}", flush=True)
    torch.backends.cudnn.allow_tf32 = saved

    print('\nScatter: difference between the output for an input turned by 90, 180 or 270 degrees and the turned output,')
    print('relative to the largest value')
    data.manual_seed(0)
    x = normal(2, 24, 48, 48)
    filters = [normal(32, 24, 3, 3) for _ in range(4)]
    for pool in ('avg', 'max'):
        for name, dtype, half_sums in KINDS:
            error = 0.0
            for _, count, steer, _ in cases:
                upright = all_variants(x.to(dtype), filters[:count], pool, half_sums, steer)
                error = max([error] + [relative_error(y, turned(y0, r)) for r in (1, 2, 3)
                            for (_, y0, _), (_, y, _) in zip(upright, all_variants(turned(x.to(dtype), r), filters[:count], pool, half_sums, steer))])
            ok = error < rounding_limit(24, True)
            failures += not ok
            print(f"{pool}, {name}: {error:.1e}{'' if ok else '   <-- FAILED'}")
    print(f"\n{'All checks passed.' if not failures else f'{failures} checks FAILED.'}\n")
    return failures


def time_all(methods, rounds):
    def run(call, repeats):
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(repeats):
            call()
        torch.cuda.synchronize()
        return (time.perf_counter() - start)*1e3

    repeats = {}
    for name, call in methods.items():
        run(call, 2)
        repeats[name] = max(1, min(200, math.ceil(5/max(run(call, 3)/3, 1e-3))))
    samples = {name: [] for name in methods}
    for _ in range(rounds):
        for name in random.sample(list(methods), len(methods)):
            samples[name].append(run(methods[name], repeats[name])/repeats[name])
    return {name: statistics.median(s) for name, s in samples.items()}


def cudnn_methods(name, x, prepare, convolve, half_sums, with_weights):
    methods = {}
    for layout, layout_name in ((NCHW, 'NCHW'), (NHWC, 'NHWC')):
        data = x.contiguous(memory_format=layout)
        for cast in ((False, True) if x.dtype == torch.float32 else (False,)):
            def banks(layout=layout, cast=cast):
                return prepare().to(torch.float16 if cast else x.dtype).contiguous(memory_format=layout)
            ready = None if with_weights else banks()
            for sums in ((False, True) if half_sums else (False,)):
                def call(data=data, cast=cast, banks=banks, ready=ready, sums=sums):
                    return convolve(data.half() if cast else data, banks() if ready is None else ready, sums).to(x.dtype)
                full_name = f"{name}, {layout_name}{', cast' if cast else ''}{', FP16 sums' if sums else ''}"
                if sums:
                    try:
                        call()
                    except torch.OutOfMemoryError:
                        raise
                    except RuntimeError:
                        continue
                methods[full_name] = call
    return methods


def bench_layer(shape, dtype, half_sums, pool, cases, rounds, with_weights):
    n, c_in, c_out, h, w = shape
    x = torch.randn(n, c_in, h, w, device='cuda', dtype=dtype).to(memory_format=NHWC)
    all_filters = [torch.randn(c_out, c_in, 3, 3, device='cuda') for _ in range(max(count for _, count, _ in cases))]
    best, details = {}, []
    for case in cases:
        rotations, count, steer = case
        filters = all_filters[:count]
        methods = cudnn_methods('cuDNN', x, lambda: cudnn.rotate(filters),
                                lambda a, banks, sums: cudnn.forward(a, filters, 1, 1, pool, steer, True, banks, sums), half_sums, with_weights)
        any_number = pool == 'avg'
        if not any_number or case == cases[-1]:
            packed = None if with_weights else scatter.pack(filters, pool, half_sums, steer)
            methods['scatter'] = lambda: scatter.forward(x, filters, pool, half_sums, steer, packed)
            if any_number:
                methods.update(cudnn_methods('averaged filter', x, lambda: average_filter(steered(filters, steer)),
                                             lambda a, mean, sums: cudnn.conv2d(a, mean, 1, 1, True, sums), half_sums, with_weights))
        reference = methods['cuDNN, NHWC']()
        errors = {name: relative_error(call(), reference) for name, call in methods.items()}
        del reference
        ms = time_all(methods, rounds)
        for who in dict.fromkeys(name.split(', ')[0] for name in ms):
            best[who, None if any_number and who != 'cuDNN' else rotations] = min(v for name, v in ms.items() if name.split(', ')[0] == who)
        used = scatter.variants(x, filters, pool, half_sums)[scatter.chosen_variant(x, filters, pool, half_sums, steer)]
        label = f'{rotations} steered' if steer else rotations
        details += [(label, f'scatter, {used}' if name == 'scatter' else name, ms[name], errors[name]) for name in ms]
        del methods
        torch.cuda.empty_cache()
    return best, details


def print_gpu():
    print(f"{torch.cuda.get_device_name()}, PyTorch {torch.__version__}, cuDNN {torch.backends.cudnn.version()}")


def bench(shapes, counts, rounds, with_weights, csv):
    torch.backends.cudnn.benchmark = True
    print_gpu()
    print('Milliseconds per call, median. Both sides pick their fastest algorithm by timing. cuDNN also gets the faster layout')
    print('(NCHW or NHWC) and FP32 data cast to FP16 and back (casts included). FP16 sums: both add up in FP16.')
    print(f"Weight preparation is {'included' if with_weights else 'not included'} for both.")
    rows, wide = [], 28

    def table(columns, line, runs):
        totals, complete = dict.fromkeys(columns, 0.0), True
        for shape in shapes:
            ms, off = {}, []
            try:
                for kind, dtype, half_sums, pool, cases in runs:
                    best, details = bench_layer(shape, dtype, half_sums, pool, cases, rounds, with_weights)
                    ms.update(best if len(runs) == 1 else {(who, kind): v for (who, _), v in best.items()})
                    limit = rounding_limit(shape[1], True)
                    off += [f'{name}, {rotations} rotations: {e:.0e}' for rotations, name, _, e in details if not e < (limit if name.startswith('scatter') else 5e-2)]
                    rows.extend((*shape, kind.replace(',', ''), pool, rotations, name.replace(',', ''), f'{v:.4f}', f'{e:.2e}') for rotations, name, v, e in details)
            except torch.OutOfMemoryError:
                print(f'{name_of(shape):{wide}} not enough GPU memory')
                torch.cuda.empty_cache()
                complete = False
                continue
            for column in columns:
                totals[column] += ms[column]
            print(line(name_of(shape), ms) + (f"   <-- off by more than rounding: {'; '.join(off)}" if off else ''), flush=True)
        if len(shapes) > 1 and complete:
            print(line('all layers together', totals))

    def pairs(groups):
        columns = [(who, group) for group in groups for who in ('cuDNN', 'scatter')]
        header = f"{'N x Cin -> Cout, H x W':{wide}}" + f"{'cuDNN':>10}{'scatter':>8}{'speedup':>8}"*len(groups)
        return columns, header, lambda name, ms: f'{name:{wide}}' + ''.join(
            f"{ms['cuDNN', g]:10.3f}{ms['scatter', g]:8.3f}{ms['cuDNN', g]/ms['scatter', g]:7.2f}x" for g in groups)

    cases = [(4*count, count, None) for count in counts]
    rotations = [4*count for count in counts]
    for kind, dtype, half_sums in KINDS:
        columns, header, line = pairs(rotations)
        print(f"\n{f'maximum, {kind}':{wide}}" + ''.join(f"{f'{r} rotations':>26}" for r in rotations) + f'\n{header}')
        table(columns, line, [(kind, dtype, half_sums, 'max', cases)])

    columns, header, line = pairs([kind for kind, _, _ in KINDS])
    print(f"\n{'maximum, 16 rotations':{wide}}" + ''.join(f'{kind:>26}' for kind, _, _ in KINDS) + f"\n{'steered from 2 filters':{wide}}")
    print(header)
    table(columns, line, [(*kind, 'max', [(16, 2, STEER16)]) for kind in KINDS])

    last, group = rotations[-1], max(24, 8*len(rotations))
    for kind, dtype, half_sums in KINDS:
        def line(name, ms):
            ours, mean = ms['scatter', None], ms['averaged filter', None]
            return (f'{name:{wide}}' + ''.join(f"{ms['cuDNN', r]:8.3f}" for r in rotations).rjust(group) + f'{mean:17.3f}{ours:9.3f}'
                    + f"{ms['cuDNN', last]/ours:14.2f}x{mean/ours:9.2f}x")

        print(f"\n{f'average, {kind}':{wide}}{'cuDNN, rotated filters':>{group}}{'any number of rotations':>26}{'speedup of scatter':>25}")
        print(f"{'N x Cin -> Cout, H x W':{wide}}" + ''.join(f"{f'{r} rot.':>8}" for r in rotations).rjust(group)
              + f"{'cuDNN averaged':>17}{'scatter':>9}{f'vs {last} rot.':>15}{'averaged':>10}")
        table([('cuDNN', r) for r in rotations] + [('averaged filter', None), ('scatter', None)], line, [(kind, dtype, half_sums, 'avg', cases)])
    if csv:
        with open(csv, 'w') as file:
            file.write('N,C_in,C_out,H,W,type,pool,rotations,method,ms,max_relative_error\n')
            file.writelines(','.join(map(str, row)) + '\n' for row in rows)
        print(f'\nAll timings: {csv}')


def compare_variants(shapes, counts, rounds):
    torch.backends.cudnn.benchmark = False
    print_gpu()
    print('Milliseconds per call of every variant (tile or filters per block), median. * = the one that forward() chooses by rule.')
    print('With torch.backends.cudnn.benchmark = True it times them and uses the fastest.')
    for pool in ('max', 'avg'):
        for kind, dtype, half_sums in KINDS:
            for count in (counts if pool == 'max' else counts[-1:]):
                print(f"\n{'maximum' if pool == 'max' else 'average'}, {kind}, {4*count if pool == 'max' else 'any number of'} rotations")
                for shape in shapes:
                    n, c_in, c_out, h, w = shape
                    x = torch.randn(n, c_in, h, w, device='cuda', dtype=dtype).to(memory_format=NHWC)
                    filters = [torch.randn(c_out, c_in, 3, 3, device='cuda') for _ in range(count)]
                    packed = scatter.pack(filters, pool, half_sums)

                    def call(index):
                        scatter.force_variant(index)
                        return scatter.forward(x, filters, pool, half_sums, packed=packed)

                    names = scatter.variants(x, filters, pool, half_sums)
                    chosen = scatter.chosen_variant(x, filters, pool, half_sums)
                    try:
                        ms = time_all({name: lambda i=i: call(i) for i, name in enumerate(names)}, rounds)
                    finally:
                        scatter.force_variant(-1)
                    print(f'{name_of(shape):28}' + ''.join(f"{name:>14}{v:8.3f}{'*' if i == chosen else ' '}" for i, (name, v) in enumerate(ms.items())), flush=True)


def main():
    parser = argparse.ArgumentParser(description='Checks the scatter kernels against the cuDNN version '
                                                 'and compares their speed.')
    parser.add_argument('--check', action='store_true', help='only check correctness')
    parser.add_argument('--bench', action='store_true', help='only compare speed')
    parser.add_argument('--variants', action='store_true', help='only time every variant of the scatter kernels')
    parser.add_argument('--shape', type=int, nargs=5, action='append', metavar=('N', 'CIN', 'COUT', 'H', 'W'),
                        help='layer to time instead of the UNet layers; can be repeated')
    parser.add_argument('--rotations', type=int, nargs='+', choices=(4, 8, 12, 16), default=[4, 8, 12, 16], help='numbers of rotations to time')
    parser.add_argument('--rounds', type=int, default=9, help='timing samples per method')
    parser.add_argument('--with-weights', action='store_true',
                        help='also time the weight preparation (training does it every step)')
    parser.add_argument('--csv', help='write every timing to this file')
    parser.add_argument('--device', default='cuda', help=argparse.SUPPRESS)
    args = parser.parse_args()
    device = torch.device(args.device)
    everything = not (args.check or args.bench or args.variants)
    failures = check(device) if args.check or everything else 0
    if args.bench or args.variants or everything:
        if device.type != 'cuda':
            sys.exit('Timing needs a GPU.')
        shapes = [tuple(s) for s in args.shape] if args.shape else UNET_SHAPES
        counts = sorted({r//4 for r in args.rotations})
        if args.bench or everything:
            bench(shapes, counts, args.rounds, args.with_weights, args.csv)
        if args.variants:
            compare_variants(shapes, counts, args.rounds)
    sys.exit(1 if failures else 0)


if __name__ == '__main__':
    main()
