import os

import torch
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

if not torch.cuda.is_available():
    os.environ.setdefault('TORCH_CUDA_ARCH_LIST', '8.0;8.6;8.9')

flags = {'cxx': ['-O3', '-std=c++17'], 'nvcc': ['-O3', '-std=c++17']}
setup(
    name='rot_conv',
    version='4.1',
    py_modules=['rot_conv'],
    ext_modules=[
        CUDAExtension('cudnn_conv_rot', ['cudnn_conv_rot.cu'], libraries=['cudnn'], extra_compile_args=flags),
        CUDAExtension('scatter_conv_rot', ['scatter_conv_rot.cu'], extra_compile_args=flags),
    ],
    cmdclass={'build_ext': BuildExtension},
)
