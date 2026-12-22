#!/bin/bash
set -e
cd "$(dirname "$0")/.."
out=${TMPDIR:-/tmp}/rot_on_cpu
mkdir -p "$out"
flags=$(python3 - <<'PY'
import sysconfig, torch
from torch.utils.cpp_extension import include_paths, library_paths
lib = library_paths()[0]
print(*('-I' + p for p in include_paths() + [sysconfig.get_paths()['include']]), f'-L{lib} -Wl,-rpath,{lib}',
      f'-D_GLIBCXX_USE_CXX11_ABI={int(torch._C._GLIBCXX_USE_CXX11_ABI)}')
PY
)
grep -qsw fma /proc/cpuinfo && flags="-mfma $flags"
for module in cudnn_conv_rot scatter_conv_rot; do
    echo "Building $module for the CPU"
    ${CXX:-g++} -x c++ -std=c++17 -O2 -fPIC -shared -w -DROT_EMULATOR -DROT_EMULATOR_IMPLEMENTATION \
        -DTORCH_API_INCLUDE_EXTENSION_H -DTORCH_EXTENSION_NAME=$module -Itests/fake_cudnn \
        -isystem "${CUDA_HOME:-/usr/local/cuda}/include" $module.cu -o "$out/$module.so" \
        $flags -ltorch_python -ltorch -ltorch_cpu -lc10 -lpthread
done
cp compare_rot.py tests/stress_test.py "$out"
python3 "$out/compare_rot.py" --check --device cpu
python3 "$out/stress_test.py" "${1:-200}"
