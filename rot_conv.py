import torch
from torch.autograd import Function
from torch.autograd.function import once_differentiable

import cudnn_conv_rot
import scatter_conv_rot


class _RotConv(Function):
    @staticmethod
    def forward(ctx, x, padding, pool, steer, backend, half_sums, *filters):
        ctx.padding, ctx.pool, ctx.steer = padding, pool, steer
        train_max = pool == 'max' and any(ctx.needs_input_grad)
        winner = None
        if backend == 'scatter':
            if padding != 1:
                raise ValueError("the scatter kernels need padding=1; use backend='cudnn' for other paddings")
            if train_max:
                y, winner = scatter_conv_rot.forward_max(x, filters, half_sums, steer)
            else:
                y = scatter_conv_rot.forward(x, filters, pool, half_sums, steer)
        elif backend == 'cudnn':
            if train_max:
                y, winner = cudnn_conv_rot.forward_max(x, filters, 1, padding, steer, half_sums=half_sums)
            else:
                y = cudnn_conv_rot.forward(x, filters, 1, padding, pool, steer, half_sums=half_sums)
        else:
            raise ValueError(f"backend must be 'scatter' or 'cudnn', got {backend!r}")
        ctx.save_for_backward(x, winner, *filters)
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        x, winner, *filters = ctx.saved_tensors
        need_x, need_filters = ctx.needs_input_grad[0], any(ctx.needs_input_grad[6:])
        grad_x, grads = cudnn_conv_rot.backward(x, filters, grad_output, 1, ctx.padding, ctx.pool, winner, ctx.steer, need_x, need_filters)
        return (grad_x, None, None, None, None, None, *(grads or [None]*len(filters)))


def rot_conv2d(x, filters, pool='max', padding=1, steer=None, backend='scatter', half_sums=False):
    filters = [filters] if isinstance(filters, torch.Tensor) else list(filters)
    return _RotConv.apply(x, padding, pool, steer, backend, half_sums, *filters)
