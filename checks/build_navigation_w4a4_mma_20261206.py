"""Compile the project SM89 kernel offline, using NVRTC without a CUDA context."""
import ctypes
from pathlib import Path

from navigation_stage2_common import ROOT,digest
from run_navigation_w4a8_vision_baseline_20261204 import save


def main():
    src=Path(__file__).with_name('navigation_w4a4_mma_20261206.cu')
    dest=ROOT/'logs/navigation_w4a4_pilot_20261206/native_build/packed_sm89.cubin'
    lib=ctypes.CDLL('/usr/local/cuda/lib64/libnvrtc.so')
    prog=ctypes.c_void_p()
    assert lib.nvrtcCreateProgram(ctypes.byref(prog),src.read_bytes(),src.name.encode(),0,None,None)==0
    options=[b'--gpu-architecture=sm_89',b'--std=c++17',b'--fmad=true']
    array=(ctypes.c_char_p*len(options))(*options)
    code=lib.nvrtcCompileProgram(prog,len(options),array)
    sz=ctypes.c_size_t()
    assert lib.nvrtcGetProgramLogSize(prog,ctypes.byref(sz))==0
    log=ctypes.create_string_buffer(sz.value)
    assert lib.nvrtcGetProgramLog(prog,log)==0
    print(log.value.decode(),flush=True)
    if code:
        raise RuntimeError(f'NVRTC compilation error {code}')
    assert lib.nvrtcGetCUBINSize(prog,ctypes.byref(sz))==0
    cubin=ctypes.create_string_buffer(sz.value)
    assert lib.nvrtcGetCUBIN(prog,cubin)==0
    assert lib.nvrtcDestroyProgram(ctypes.byref(prog))==0
    dest.parent.mkdir(exist_ok=True,parents=True)
    with dest.open('xb') as f:
        f.write(cubin.raw)
    save(dest.with_suffix('.json'),dict(source=src.relative_to(ROOT).as_posix(),source_sha256=digest(src),
         cubin_sha256=digest(dest),compiler='/usr/local/cuda/lib64/libnvrtc.so',options=[o.decode() for o in options]))
    print(dest.name,sz.value,digest(dest))


if __name__=='__main__':
    main()
