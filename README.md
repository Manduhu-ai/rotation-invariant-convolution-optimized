# Rotation-invariant convolution with up to 16 rotations, optimized in CUDA

![Time for nine UNet layers with the maximum over 4, 8, 12 and 16 rotations: cuDNN 41.6, 83.3, 124.1 and 163.0 ms, scatter kernel 12.9, 24.2, 44.9 and 48.1 ms](docs/speedup_vs_cudnn.png)

A 3×3 convolution whose output is the maximum (or the average) over 4, 8, 12 or 16 rotations of its filters. It is a
PyTorch extension built from fused Tensor Core kernels. A cuDNN version of the same operation is included, so you can
check the results and compare the speed.

## Paper

This repository is related to our paper:

> M. Manduhu, A. Dow, G. Dooly, and J. Riordan, "Accelerated Rotation-Invariant Convolution for UAV Image Segmentation,"
> *IEEE Transactions on Geoscience and Remote Sensing*, vol. 64, 2026, Art. no. 4404016.
> [doi:10.1109/TGRS.2026.3664979](https://doi.org/10.1109/TGRS.2026.3664979),
> [arXiv:2512.08888](https://arxiv.org/abs/2512.08888)


## The idea

You pass 1 to 4 filters, one for each angle in the first quadrant:

| Rotations | Angles of the filters you pass |
|---|---|
| 4 | 0° |
| 8 | 0°, 45° |
| 12 | 0°, 30°, 60° |
| 16 | 0°, 22.5°, 45°, 67.5° |

The kernel adds the other three quadrants by turning each filter by 90°, 180° and 270°. A quarter turn only moves the
nine weights of a 3×3 filter to other positions. So every input pixel is multiplied by a filter only once, and the
products are scattered to the outputs of all four quarter turns. The maximum over all rotations is taken inside the
kernel, so the responses to the single rotations are never written to GPU memory.

Multiplications per pixel, input channel and output channel, for the maximum:

| Rotations | 4 | 8 | 12 | 16 |
|---|---|---|---|---|
| cuDNN: one convolution per rotation | 36 | 72 | 108 | 144 |
| Scatter kernel | 9 | 18 | 27 | 36 |

## Results against cuDNN

Nine typical UNet layers, measured with `compare_rot.py --bench` on an RTX 3080 Ti Laptop GPU (PyTorch 2.5.1, CUDA 12.1,
cuDNN 9.1). Each value is the time of cuDNN divided by the time of the scatter kernel, so **above 1 means the scatter kernel
was faster**.

**Maximum over the rotations**, all nine layers together:

| Rotations | 4 | 8 | 12 | 16 |
|---|---|---|---|---|
| FP32 tensors | 2.91 | 3.03 | 2.53 | 2.86 |
| FP16 tensors | 3.22 | 3.44 | 2.76 | 3.39 |
| FP16 tensors and FP16 sums | 2.82 | 3.03 | 2.34 | 3.11 |

With FP16 tensors, 16 rotations take 48.1 ms with the scatter kernel. That is only 16% more than 4 rotations with cuDNN
(41.6 ms).

Each layer with FP16 tensors:

| N × C_in → C_out, H × W | 4 | 8 | 12 | 16 |
|---|---|---|---|---|
| 4 × 3 → 64, 256 × 256 | 2.17 | 2.12 | 1.62 | 2.01 |
| 4 × 128 → 128, 128 × 128 | 3.11 | 3.04 | 2.66 | 2.94 |
| 4 × 256 → 256, 64 × 64 | 3.02 | 3.24 | 2.54 | 3.51 |
| 4 × 512 → 512, 32 × 32 | 3.44 | 3.67 | 3.02 | 4.03 |
| 4 × 1024 → 1024, 16 × 16 | 6.10 | 7.12 | 6.47 | 5.46 |
| 4 × 2048 → 512, 32 × 32 | 3.20 | 3.66 | 2.64 | 3.57 |
| 4 × 1024 → 256, 64 × 64 | 3.13 | 3.30 | 2.46 | 3.50 |
| 4 × 512 → 128, 128 × 128 | 3.22 | 3.30 | 2.81 | 3.11 |
| 4 × 256 → 64, 256 × 256 | 2.95 | 3.09 | 2.66 | 3.12 |

**Average over the rotations.** The average is one convolution with an averaged filter, so the scatter kernel takes the same
time for any number of rotations: 4.1 ms for the nine layers with FP16 tensors. cuDNN takes 11.3 ms with the averaged
filter and 169.6 ms with 16 rotated filters.

These are median times of the forward pass. The preparation of the filters is not included for either side. For each layer,
cuDNN uses its fastest algorithm and the faster of NCHW and NHWC, and it may cast FP32 tensors to FP16 and back. The
[full output](docs/results_rtx_3080_ti_laptop.txt) has all times in milliseconds.

## Creating the filters in the first quadrant

The filter for 0° is your learned filter. The filters for the angles between 0° and 90° have to be made from it, because a
3×3 filter can only be turned by 90° by moving its weights. There are two common ways.

### Rotation matrix and interpolation

1. Put the centre of the filter at (0, 0), with x to the right and y down.
2. For each of the nine positions (x, y) of the turned filter, use the rotation matrix to find the point of the original
   filter that it comes from:

   x' = x·cos θ + y·sin θ<br>
   y' = −x·sin θ + y·cos θ

3. This point usually lies between the weights. Read the original filter there with bilinear or bicubic interpolation.
   Points outside the 3×3 grid count as zero or take the nearest weight.

This works for any filter, so all nine weights can be learned freely. But a 3×3 filter is very small. At 45°, every corner
of the turned filter comes from a point outside the grid, and every edge weight comes from a point between four weights. The
result is only an approximation of the turned filter.

### Steering

Steering avoids the interpolation. Each filter is a sum of fixed patterns that can be turned with a formula, and only the
factors of the patterns are learned:

- **f_0** is made of patterns that look the same at every angle: the centre weight and the ring of the eight outer weights.
- **f_x** is an edge pattern, like a Sobel filter or the first derivative of a Gaussian, in a learned direction.
- **f_y** is f_x turned by 90°. This is an exact quarter turn.

The filter at the angle θ is then

    ψ(θ) = f_0 + cos θ · f_x + sin θ · f_y

All angles use the same learned factors. The formula needs f_x to be such an edge pattern and f_y to be its quarter turn.

The paper uses a variant of this without f_0: both f_x and f_y are learned base filters, and two regularization losses keep
them orthogonal and of similar magnitude.

### Which one to use

| | Interpolation | Steering |
|---|---|---|
| Learned per 3×3 slice | 9 free weights | 4 factors: centre, ring and two edge directions |
| Shape of the filter | any | sums of the fixed patterns |
| Filter between the quarter turns | approximate | from a formula, without interpolation |
| Good choice for | filters that must keep a free shape | invariance to angles between the quarter turns |

Either way, compute the filters in PyTorch and pass them to the kernel in the order of their angles. Autograd carries the
gradients back through the interpolation or the steering to the learned weights. The kernel treats all filters alike, so its
speed does not depend on how you made them.


## Files

| File | Purpose |
|---|---|
| `scatter_conv_rot.cu` | The optimized kernels |
| `cudnn_conv_rot.cu` | The cuDNN version. It also computes the gradients for both. |
| `rot_conv.py` | `rot_conv2d`: either version with autograd |
| `compare_rot.py` | Checks the two versions against each other and compares their speed |
| `setup.py` | Builds both extensions |
| `tests/` | Runs the checks on a CPU. Only needed after changing a kernel. |
| `docs/` | The chart at the top of this README and the full output of the speed comparison |
| `LICENSE`, `CITATION.cff` | Apache License 2.0; citation data for GitHub's "Cite this repository" |

## Build

You need an NVIDIA GPU with sm_80 or newer (RTX 30 series or later), PyTorch with CUDA, a CUDA toolkit with the same
major version as `torch.version.cuda`, and cuDNN with its headers. Developed with PyTorch 2.5.1, CUDA 12.1 and cuDNN 9.1.

```bash
git clone https://github.com/Manduhu-ai/rotation-invariant-convolution-optimized
cd rotation-invariant-convolution-optimized
python3 setup.py build_ext --inplace
```

To import the modules from another folder, add this one to `PYTHONPATH`.

## Use

```python
import torch
from rot_conv import rot_conv2d

x = torch.randn(4, 64, 128, 128, device='cuda').to(memory_format=torch.channels_last)    # [N, C_in, H, W]
w0 = torch.randn(32, 64, 3, 3, device='cuda', requires_grad=True)                         # [C_out, C_in, 3, 3]
w45 = torch.randn(32, 64, 3, 3, device='cuda', requires_grad=True)

y = rot_conv2d(x, [w0, w45], pool='max')      # maximum over 8 rotations: [N, C_out, H, W]
y.square().mean().backward()
```

- Pass one filter for 4 rotations, two for 8, three for 12 and four for 16. The random filters here only show the
  shapes. [Creating the filters in the first quadrant](#creating-the-filters-in-the-first-quadrant) explains how to make
  real ones.
- `x` and the filters can be FP32 or FP16. Stride and padding are 1.
- Keep `x` in `channels_last`. The kernels read it in place, while NCHW input is converted on every call.
- If your input sizes stay the same, set `torch.backends.cudnn.benchmark = True`. Both versions then time their variants
  on the first call for each size and keep the fastest.
- `pool='avg'` gives the average over all rotations.

Without autograd, you can call the extensions directly:

```python
import scatter_conv_rot, cudnn_conv_rot

y = scatter_conv_rot.forward(x, [w0, w45], pool='max')
y, winner = scatter_conv_rot.forward_max(x, [w0, w45])       # winner: 4*filter + number of clockwise quarter turns
y = cudnn_conv_rot.forward(x, [w0, w45], 1, 1, pool='max')   # the same with cuDNN: stride 1, padding 1
```

**Steered filters.** If the filters at all angles are sums `a*w_x + b*w_y` of the same two filters, for example with
`a = cos(θ)` and `b = sin(θ)`, pass these two and the factors. The kernel then multiplies by two filters only, so 16
rotations cost as much as 8:

```python
import math

steer = [(math.cos(t), math.sin(t)) for t in (0, math.pi/8, math.pi/4, 3*math.pi/8)]
y = rot_conv2d(x, [w_x, w_y], pool='max', steer=steer)
```

## Compare with cuDNN

```bash
python3 compare_rot.py            # correctness, then speed
```

**Correctness** (`--check`). Every variant of the scatter kernels is compared with the cuDNN version and with the
definition, one convolution per rotated filter, for 4, 8, 12 and 16 rotations. With small integers, the results must be
equal to the bit. With random numbers, they may differ by the rounding to FP16. The gradients are compared with autograd.

**Speed** (`--bench`). Nine typical UNet layers are timed for 4, 8, 12 and 16 rotations, with FP32 and FP16 tensors.
cuDNN runs its fastest algorithm for each layer, in NCHW and in NHWC, and the table shows the speed-up over the better of
the two. This takes several minutes.

```bash
python3 compare_rot.py --bench --rotations 8              # 8 rotations only
python3 compare_rot.py --bench --shape 4 64 64 256 256    # one layer: N C_in C_out H W
python3 compare_rot.py --bench --csv results.csv          # write every timing to a file
```

To compare the two in your own code, switch the backend:

```python
y = rot_conv2d(x, [w0, w45], pool='max', backend='scatter')
z = rot_conv2d(x, [w0, w45], pool='max', backend='cudnn')
print(((y - z).norm()/z.norm()).item())                      # below 1e-3: rounding to FP16
```

## How the kernels work

- FP16 operands on Tensor Cores, with sums in FP32.
- `cp.async` copies the next 16 channels while the current ones are being multiplied.
- All filters of an output are multiplied in the same block, so the block can take the maximum over all rotations itself.
- The scatter step uses warp shuffles and one exchange through shared memory, without atomics.
- Input and output are NHWC. FP32 input is rounded to FP16 inside the kernel, without a separate pass.
- Only the pooled result is written to global memory.

`half_sums=True` adds up in FP16. GeForce cards run these instructions up to twice as fast, but the rounding error is
larger and grows with the number of input channels.

## Limits

- 3×3 filters, stride 1, padding 1. The cuDNN version takes any square filter, stride and padding.
- The backward pass uses cuDNN with every rotated filter for both versions, so training gains less than inference.
- When two rotations give almost the same response, rounding can decide which one wins. The output is the same up to
  rounding, but the gradient goes to the winner.

## Citation

If you use this code, please cite the paper:

```bibtex
@article{manduhu2026accelerated,
  title   = {Accelerated Rotation-Invariant Convolution for {UAV} Image Segmentation},
  author  = {Manduhu, Manduhu and Dow, Alexander and Dooly, Gerard and Riordan, James},
  journal = {IEEE Transactions on Geoscience and Remote Sensing},
  volume  = {64},
  pages   = {4404016},
  year    = {2026},
  doi     = {10.1109/TGRS.2026.3664979}
}
```

## License

Copyright 2026 Manduhu. The code is licensed under the [Apache License 2.0](LICENSE).
