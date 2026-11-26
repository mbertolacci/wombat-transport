"""Thin ctypes HIP + HIPRTC backend implementing the minimal CuPy surface."""

from __future__ import annotations

from collections import defaultdict
import ctypes
from dataclasses import dataclass
import glob
import math
import os
from pathlib import Path
from typing import Any

import numpy as np


_HIP_MEMCPY_HOST_TO_DEVICE = 1
_HIP_MEMCPY_DEVICE_TO_HOST = 2
_HIP_MEMCPY_DEVICE_TO_DEVICE = 3

_HIP_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 23
_HIP_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 61
_HIP_DEVICE_ATTRIBUTE_WARP_SIZE = 87

_HIP_PROP_R0600_SIZE = 1472
_HIP_PROP_R0600_GCN_ARCH_OFFSET = 1160
_HIP_PROP_GCN_ARCH_LEN = 256

_HIP_FUNC_ATTRIBUTES: tuple[tuple[str, int], ...] = (
    ("max_threads_per_block", 0),
    ("shared_size_bytes", 1),
    ("const_size_bytes", 2),
    ("local_size_bytes", 3),
    ("num_regs", 4),
    ("ptx_version", 5),
    ("binary_version", 6),
)

_MAX_STRIDED_NDIM = 8

_HELPER_KERNEL_SOURCE = """
struct WombatDimInfo {
    int ndim;
    long long shape[8];
    long long src_stride[8];
    long long dst_stride[8];
};

template <typename SrcT, typename DstT>
__global__ void wombat_strided_copy(
    const unsigned char* src_base,
    unsigned char* dst_base,
    WombatDimInfo info,
    long long total
) {
    const long long idx =
        static_cast<long long>(blockDim.x) * blockIdx.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    long long rem = idx;
    long long src_off = 0;
    long long dst_off = 0;
    for (int axis = info.ndim - 1; axis >= 0; --axis) {
        const long long dim = info.shape[axis];
        const long long coord = rem % dim;
        rem /= dim;
        src_off += coord * info.src_stride[axis];
        dst_off += coord * info.dst_stride[axis];
    }
    const SrcT value = *reinterpret_cast<const SrcT*>(src_base + src_off);
    *reinterpret_cast<DstT*>(dst_base + dst_off) = static_cast<DstT>(value);
}

template <typename DstT>
__global__ void wombat_strided_fill(
    unsigned char* dst_base,
    DstT value,
    WombatDimInfo info,
    long long total
) {
    const long long idx =
        static_cast<long long>(blockDim.x) * blockIdx.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    long long rem = idx;
    long long dst_off = 0;
    for (int axis = info.ndim - 1; axis >= 0; --axis) {
        const long long dim = info.shape[axis];
        const long long coord = rem % dim;
        rem /= dim;
        dst_off += coord * info.dst_stride[axis];
    }
    *reinterpret_cast<DstT*>(dst_base + dst_off) = value;
}

template <typename AccT, typename ValT>
__global__ void wombat_add_broadcast(
    const AccT* left,
    const ValT* right,
    AccT* out,
    long long inner_count,
    long long total
) {
    const long long idx =
        static_cast<long long>(blockDim.x) * blockIdx.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const long long right_idx = idx % inner_count;
    out[idx] = left[idx] + static_cast<AccT>(right[right_idx]);
}

template <typename DstT>
__global__ void wombat_divide_scalar(
    const double* src,
    double divisor,
    DstT* out,
    long long total
) {
    const long long idx =
        static_cast<long long>(blockDim.x) * blockIdx.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    out[idx] = static_cast<DstT>(src[idx] / divisor);
}
"""

_CTYPE_BY_DTYPE: dict[np.dtype[Any], type[ctypes._SimpleCData]] = {
    np.dtype(np.int8): ctypes.c_int8,
    np.dtype(np.int32): ctypes.c_int32,
    np.dtype(np.int64): ctypes.c_int64,
    np.dtype(np.uint32): ctypes.c_uint32,
    np.dtype(np.uint64): ctypes.c_uint64,
    np.dtype(np.float32): ctypes.c_float,
    np.dtype(np.float64): ctypes.c_double,
}

_CPP_TYPE_BY_DTYPE: dict[np.dtype[Any], str] = {
    np.dtype(np.int8): "signed char",
    np.dtype(np.int32): "int",
    np.dtype(np.int64): "long long",
    np.dtype(np.float32): "float",
    np.dtype(np.float64): "double",
}


class _WombatDimInfo(ctypes.Structure):
    _fields_ = [
        ("ndim", ctypes.c_int),
        ("shape", ctypes.c_longlong * _MAX_STRIDED_NDIM),
        ("src_stride", ctypes.c_longlong * _MAX_STRIDED_NDIM),
        ("dst_stride", ctypes.c_longlong * _MAX_STRIDED_NDIM),
    ]


class HipRuntimeError(RuntimeError):
    """Raised when a HIP or HIPRTC C API call fails."""


def _rocm_lib_candidates(sonames: tuple[str, ...]) -> list[str]:
    candidates: list[str] = []
    search_dirs: list[Path] = []
    for env_name in ("WOMBAT_ROCM_PATH", "ROCM_PATH", "ROCM_HOME"):
        value = os.environ.get(env_name)
        if value:
            search_dirs.append(Path(value) / "lib")
    search_dirs.append(Path("/opt/rocm/lib"))
    for path in sorted(glob.glob("/opt/rocm-*/lib"), reverse=True):
        search_dirs.append(Path(path))

    seen: set[str] = set()
    for directory in search_dirs:
        if not directory.is_dir():
            continue
        for soname in sonames:
            candidate = str(directory / soname)
            if os.path.exists(candidate) and candidate not in seen:
                seen.add(candidate)
                candidates.append(candidate)
    for soname in sonames:
        if soname not in seen:
            seen.add(soname)
            candidates.append(soname)
    return candidates


def _load_shared_library(sonames: tuple[str, ...]) -> ctypes.CDLL:
    last_error: OSError | None = None
    for candidate in _rocm_lib_candidates(sonames):
        try:
            return ctypes.CDLL(candidate, mode=ctypes.RTLD_GLOBAL)
        except OSError as exc:
            last_error = exc
    raise OSError(
        f"could not load any of {sonames}: {last_error}"
    ) from last_error


class _HipBindings:
    def __init__(self) -> None:
        self.hip = _load_shared_library(("libamdhip64.so.6", "libamdhip64.so"))
        self.hiprtc = _load_shared_library(("libhiprtc.so.6", "libhiprtc.so"))
        self._configure_signatures()

    def _configure_signatures(self) -> None:
        h = self.hip
        h.hipGetErrorString.argtypes = [ctypes.c_int]
        h.hipGetErrorString.restype = ctypes.c_char_p
        h.hipGetDeviceCount.argtypes = [ctypes.POINTER(ctypes.c_int)]
        h.hipGetDeviceCount.restype = ctypes.c_int
        h.hipSetDevice.argtypes = [ctypes.c_int]
        h.hipSetDevice.restype = ctypes.c_int
        h.hipGetDevice.argtypes = [ctypes.POINTER(ctypes.c_int)]
        h.hipGetDevice.restype = ctypes.c_int
        h.hipDeviceSynchronize.argtypes = []
        h.hipDeviceSynchronize.restype = ctypes.c_int
        h.hipDriverGetVersion.argtypes = [ctypes.POINTER(ctypes.c_int)]
        h.hipDriverGetVersion.restype = ctypes.c_int
        h.hipRuntimeGetVersion.argtypes = [ctypes.POINTER(ctypes.c_int)]
        h.hipRuntimeGetVersion.restype = ctypes.c_int
        h.hipDeviceGetName.argtypes = [
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_int,
        ]
        h.hipDeviceGetName.restype = ctypes.c_int
        h.hipDeviceGetAttribute.argtypes = [
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
            ctypes.c_int,
        ]
        h.hipDeviceGetAttribute.restype = ctypes.c_int
        if hasattr(h, "hipGetDevicePropertiesR0600"):
            h.hipGetDevicePropertiesR0600.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int,
            ]
            h.hipGetDevicePropertiesR0600.restype = ctypes.c_int
        h.hipMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        h.hipMalloc.restype = ctypes.c_int
        h.hipFree.argtypes = [ctypes.c_void_p]
        h.hipFree.restype = ctypes.c_int
        h.hipMemcpy.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
        ]
        h.hipMemcpy.restype = ctypes.c_int
        h.hipMemcpyAsync.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        h.hipMemcpyAsync.restype = ctypes.c_int
        h.hipMemsetAsync.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_size_t,
            ctypes.c_void_p,
        ]
        h.hipMemsetAsync.restype = ctypes.c_int
        h.hipEventCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        h.hipEventCreate.restype = ctypes.c_int
        h.hipEventDestroy.argtypes = [ctypes.c_void_p]
        h.hipEventDestroy.restype = ctypes.c_int
        h.hipEventRecord.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        h.hipEventRecord.restype = ctypes.c_int
        h.hipEventSynchronize.argtypes = [ctypes.c_void_p]
        h.hipEventSynchronize.restype = ctypes.c_int
        h.hipEventElapsedTime.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        h.hipEventElapsedTime.restype = ctypes.c_int
        h.hipModuleLoadData.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
        ]
        h.hipModuleLoadData.restype = ctypes.c_int
        h.hipModuleUnload.argtypes = [ctypes.c_void_p]
        h.hipModuleUnload.restype = ctypes.c_int
        h.hipModuleGetFunction.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            ctypes.c_char_p,
        ]
        h.hipModuleGetFunction.restype = ctypes.c_int
        h.hipModuleLaunchKernel.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        h.hipModuleLaunchKernel.restype = ctypes.c_int
        h.hipFuncGetAttribute.argtypes = [
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        h.hipFuncGetAttribute.restype = ctypes.c_int

        r = self.hiprtc
        r.hiprtcGetErrorString.argtypes = [ctypes.c_int]
        r.hiprtcGetErrorString.restype = ctypes.c_char_p
        r.hiprtcCreateProgram.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        r.hiprtcCreateProgram.restype = ctypes.c_int
        r.hiprtcAddNameExpression.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        r.hiprtcAddNameExpression.restype = ctypes.c_int
        r.hiprtcCompileProgram.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_char_p),
        ]
        r.hiprtcCompileProgram.restype = ctypes.c_int
        r.hiprtcGetProgramLogSize.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        r.hiprtcGetProgramLogSize.restype = ctypes.c_int
        r.hiprtcGetProgramLog.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        r.hiprtcGetProgramLog.restype = ctypes.c_int
        r.hiprtcGetCodeSize.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        r.hiprtcGetCodeSize.restype = ctypes.c_int
        r.hiprtcGetCode.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        r.hiprtcGetCode.restype = ctypes.c_int
        r.hiprtcGetLoweredName.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_char_p),
        ]
        r.hiprtcGetLoweredName.restype = ctypes.c_int
        r.hiprtcDestroyProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        r.hiprtcDestroyProgram.restype = ctypes.c_int

    def check_hip(self, status: int, action: str) -> None:
        if status != 0:
            raw = self.hip.hipGetErrorString(status)
            message = raw.decode("utf-8", errors="replace") if raw else str(status)
            raise HipRuntimeError(f"{action} failed: {message} ({status})")

    def check_hiprtc(self, status: int, action: str) -> None:
        if status != 0:
            raw = self.hiprtc.hiprtcGetErrorString(status)
            message = raw.decode("utf-8", errors="replace") if raw else str(status)
            raise HipRuntimeError(f"{action} failed: {message} ({status})")


class _HipMemoryPool:
    """Simple exact-size device free-list pool to avoid sync-heavy hipMalloc churn."""

    def __init__(self, bindings: _HipBindings) -> None:
        self._bindings = bindings
        self._free: defaultdict[tuple[int, int], list[int]] = defaultdict(list)
        self._used = 0
        self._total = 0

    def malloc(self, nbytes: int, device_id: int) -> int:
        if nbytes == 0:
            return 0
        key = (device_id, nbytes)
        bucket = self._free.get(key)
        if bucket:
            ptr = bucket.pop()
            self._used += nbytes
            return ptr
        raw_ptr = ctypes.c_void_p()
        self._bindings.check_hip(
            self._bindings.hip.hipMalloc(ctypes.byref(raw_ptr), nbytes),
            f"hipMalloc({nbytes})",
        )
        ptr = int(raw_ptr.value or 0)
        self._used += nbytes
        self._total += nbytes
        return ptr

    def release(self, ptr: int, nbytes: int, device_id: int) -> None:
        if ptr == 0 or nbytes == 0:
            return
        self._used = max(0, self._used - nbytes)
        self._free[(device_id, nbytes)].append(ptr)

    def free_all_blocks(self) -> None:
        hip_free = self._bindings.hip.hipFree
        for (_, nbytes), bucket in list(self._free.items()):
            while bucket:
                ptr = bucket.pop()
                hip_free(ctypes.c_void_p(ptr))
                self._total = max(0, self._total - nbytes)
        self._free.clear()

    def used_bytes(self) -> int:
        return self._used

    def total_bytes(self) -> int:
        return self._total


class _NullPinnedMemoryPool:
    def free_all_blocks(self) -> None:
        return None

    def n_free_blocks(self) -> int:
        return 0


class _HipAllocation:
    __slots__ = ("ptr", "nbytes", "device_id", "_pool")

    def __init__(self, pool: _HipMemoryPool, nbytes: int, device_id: int) -> None:
        self._pool = pool
        self.nbytes = nbytes
        self.device_id = device_id
        self.ptr = pool.malloc(nbytes, device_id)

    def __del__(self) -> None:
        ptr = getattr(self, "ptr", 0)
        if ptr:
            self.ptr = 0
            try:
                self._pool.release(ptr, self.nbytes, self.device_id)
            except Exception:
                pass


@dataclass(frozen=True)
class _HipDataPointer:
    ptr: int


@dataclass(frozen=True)
class _HipFlags:
    c_contiguous: bool


def _c_strides(shape: tuple[int, ...], itemsize: int) -> tuple[int, ...]:
    strides: list[int] = [0] * len(shape)
    stride = itemsize
    for axis in range(len(shape) - 1, -1, -1):
        strides[axis] = stride
        stride *= shape[axis]
    return tuple(strides)


def _is_c_contiguous(
    shape: tuple[int, ...],
    strides: tuple[int, ...],
    itemsize: int,
) -> bool:
    if any(dim == 0 for dim in shape):
        return True
    expected = itemsize
    for dim, stride in zip(reversed(shape), reversed(strides), strict=True):
        if dim == 1:
            continue
        if stride != expected:
            return False
        expected *= dim
    return True


def _normalize_shape(shape: int | tuple[int, ...]) -> tuple[int, ...]:
    if isinstance(shape, (int, np.integer)):
        return (int(shape),)
    return tuple(int(dim) for dim in shape)


def _normalize_index_tuple(
    key: Any,
    ndim: int,
) -> tuple[Any, ...]:
    items = key if isinstance(key, tuple) else (key,)
    ellipsis_count = sum(1 for item in items if item is Ellipsis)
    if ellipsis_count > 1:
        raise IndexError("an index can only have a single ellipsis ('...')")
    non_newaxis = sum(
        1 for item in items if item is not None and item is not Ellipsis
    )
    if non_newaxis > ndim:
        raise IndexError(
            f"too many indices for array: array is {ndim}-dimensional, "
            f"but {non_newaxis} were indexed"
        )
    expanded: list[Any] = []
    for item in items:
        if item is Ellipsis:
            expanded.extend([slice(None)] * (ndim - non_newaxis))
        else:
            expanded.append(item)
    if ellipsis_count == 0:
        expanded.extend([slice(None)] * (ndim - non_newaxis))
    return tuple(expanded)


class HipArray:
    """Minimal CuPy-compatible device array backed by HIP device memory."""

    def __init__(
        self,
        *,
        backend: HipBackendModule,
        allocation: _HipAllocation,
        shape: tuple[int, ...],
        strides: tuple[int, ...],
        dtype: np.dtype[Any],
        offset: int = 0,
    ) -> None:
        self._backend = backend
        self._allocation = allocation
        self._offset = offset
        self.shape = tuple(int(dim) for dim in shape)
        self.strides = tuple(int(step) for step in strides)
        self.dtype = np.dtype(dtype)

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def size(self) -> int:
        return math.prod(self.shape) if self.shape else 1

    @property
    def itemsize(self) -> int:
        return int(self.dtype.itemsize)

    @property
    def nbytes(self) -> int:
        return self.size * self.itemsize

    @property
    def data(self) -> _HipDataPointer:
        return _HipDataPointer(ptr=self._allocation.ptr + self._offset)

    @property
    def flags(self) -> _HipFlags:
        return _HipFlags(
            c_contiguous=_is_c_contiguous(self.shape, self.strides, self.itemsize)
        )

    @property
    def __cuda_array_interface__(self) -> dict[str, Any]:
        return {
            "shape": self.shape,
            "typestr": self.dtype.str,
            "data": (self.data.ptr, False),
            "strides": None if self.flags.c_contiguous else self.strides,
            "version": 3,
        }

    def reshape(self, *shape: Any) -> HipArray:
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            target = tuple(int(dim) for dim in shape[0])
        else:
            target = tuple(int(dim) for dim in shape)
        unknown = [index for index, dim in enumerate(target) if dim == -1]
        if len(unknown) > 1:
            raise ValueError("can only specify one unknown dimension")
        if unknown:
            known = math.prod(dim for dim in target if dim != -1)
            if known <= 0 or self.size % known != 0:
                raise ValueError(
                    f"cannot reshape array of size {self.size} into shape {target}"
                )
            resolved = list(target)
            resolved[unknown[0]] = self.size // known
            target = tuple(resolved)
        elif math.prod(target) != self.size:
            raise ValueError(
                f"cannot reshape array of size {self.size} into shape {target}"
            )
        source = self if self.flags.c_contiguous else self.copy()
        return HipArray(
            backend=self._backend,
            allocation=source._allocation,
            shape=target,
            strides=_c_strides(target, self.itemsize),
            dtype=self.dtype,
            offset=source._offset,
        )

    def __getitem__(self, key: Any) -> HipArray:
        indices = _normalize_index_tuple(key, self.ndim)
        new_shape: list[int] = []
        new_strides: list[int] = []
        offset = self._offset
        axis = 0
        for item in indices:
            if item is None:
                new_shape.append(1)
                new_strides.append(0)
                continue
            dim = self.shape[axis]
            stride = self.strides[axis]
            axis += 1
            if isinstance(item, (int, np.integer)):
                idx = int(item)
                if idx < 0:
                    idx += dim
                if idx < 0 or idx >= dim:
                    raise IndexError(
                        f"index {item} is out of bounds for axis {axis - 1} with size {dim}"
                    )
                offset += idx * stride
            elif isinstance(item, slice):
                start, stop, step = item.indices(dim)
                length = len(range(start, stop, step))
                if length > 0:
                    offset += start * stride
                new_shape.append(length)
                new_strides.append(stride * step)
            else:
                raise TypeError(f"unsupported HipArray index type {type(item).__name__}")
        return HipArray(
            backend=self._backend,
            allocation=self._allocation,
            shape=tuple(new_shape),
            strides=tuple(new_strides),
            dtype=self.dtype,
            offset=offset,
        )

    def __setitem__(self, key: Any, value: Any) -> None:
        target = self[key]
        if isinstance(value, HipArray):
            self._backend._copy_array(target, value)
            return
        if isinstance(value, np.ndarray):
            device_src = self._backend.asarray(np.asarray(value, dtype=target.dtype))
            self._backend._copy_array(target, device_src)
            return
        target.fill(value)

    def set(self, host: np.ndarray) -> None:
        array = np.asarray(host, dtype=self.dtype, order="C")
        if array.shape != self.shape:
            raise ValueError(
                f"destination shape {self.shape} does not match host shape {array.shape}"
            )
        if not self.flags.c_contiguous:
            raise ValueError("HipArray.set requires a C-contiguous destination")
        if self.nbytes == 0:
            return
        self._backend._bindings.check_hip(
            self._backend._bindings.hip.hipMemcpy(
                ctypes.c_void_p(self.data.ptr),
                ctypes.c_void_p(array.ctypes.data),
                self.nbytes,
                _HIP_MEMCPY_HOST_TO_DEVICE,
            ),
            "hipMemcpy(H2D)",
        )

    def get(self) -> np.ndarray:
        return self._backend.asnumpy(self)

    def copy(self) -> HipArray:
        result = self._backend.empty(self.shape, dtype=self.dtype)
        self._backend._copy_array(result, self)
        return result

    def fill(self, value: Any) -> None:
        if self.size == 0:
            return
        scalar = self.dtype.type(value)
        if self.flags.c_contiguous and float(scalar) == 0.0:
            self._backend._bindings.check_hip(
                self._backend._bindings.hip.hipMemsetAsync(
                    ctypes.c_void_p(self.data.ptr),
                    0,
                    self.nbytes,
                    None,
                ),
                "hipMemsetAsync(0)",
            )
            return
        self._backend._strided_fill(self, scalar)


class HipKernel:
    """Callable HIP device function compiled via HIPRTC."""

    def __init__(
        self,
        *,
        backend: HipBackendModule,
        module_owner: HipRawModule,
        func: ctypes.c_void_p,
        name: str,
    ) -> None:
        self._backend = backend
        self._module_owner = module_owner
        self._func = func
        self.name = name
        self._attributes: dict[str, int] | None = None

    @property
    def attributes(self) -> dict[str, int]:
        if self._attributes is None:
            attrs: dict[str, int] = {}
            hip_func_attr = self._backend._bindings.hip.hipFuncGetAttribute
            out = ctypes.c_int()
            for key, enum_value in _HIP_FUNC_ATTRIBUTES:
                status = hip_func_attr(ctypes.byref(out), enum_value, self._func)
                if status == 0:
                    attrs[key] = int(out.value)
            self._attributes = attrs
        return dict(self._attributes)

    def __call__(
        self,
        grid: tuple[int, ...],
        block: tuple[int, ...],
        args: tuple[Any, ...],
        *,
        shared_mem: int = 0,
    ) -> None:
        gx, gy, gz = _pad_dim3(grid)
        bx, by, bz = _pad_dim3(block)
        c_values = [_marshal_kernel_arg(arg) for arg in args]
        param_ptrs = (ctypes.c_void_p * len(c_values))(
            *(ctypes.addressof(val) for val in c_values)
        )
        self._backend._bindings.check_hip(
            self._backend._bindings.hip.hipModuleLaunchKernel(
                self._func,
                gx,
                gy,
                gz,
                bx,
                by,
                bz,
                int(shared_mem),
                None,
                param_ptrs,
                None,
            ),
            f"hipModuleLaunchKernel({self.name})",
        )


def _pad_dim3(dims: tuple[int, ...]) -> tuple[int, int, int]:
    if len(dims) == 1:
        return (int(dims[0]), 1, 1)
    if len(dims) == 2:
        return (int(dims[0]), int(dims[1]), 1)
    if len(dims) == 3:
        return (int(dims[0]), int(dims[1]), int(dims[2]))
    raise ValueError(f"expected 1-D to 3-D launch grid/block, got {dims}")


def _marshal_kernel_arg(arg: Any) -> Any:
    if isinstance(arg, HipArray):
        return ctypes.c_void_p(arg.data.ptr)
    if isinstance(arg, ctypes.Structure):
        return arg
    if isinstance(arg, np.generic):
        ctype = _CTYPE_BY_DTYPE.get(np.dtype(arg.dtype))
        if ctype is not None:
            return ctype(arg.item())
    if isinstance(arg, bool):
        return ctypes.c_int32(int(arg))
    if isinstance(arg, int):
        return ctypes.c_int64(arg)
    if isinstance(arg, float):
        return ctypes.c_double(arg)
    raise TypeError(f"unsupported HIP kernel argument type {type(arg).__name__}")


class HipRawModule:
    """HIPRTC-compiled module matching CuPy's RawModule interface."""

    def __init__(
        self,
        *,
        backend: HipBackendModule,
        code: str,
        options: tuple[str, ...] = (),
        name_expressions: tuple[str, ...] = (),
    ) -> None:
        self._backend = backend
        self._module: ctypes.c_void_p | None = None
        self._lowered_names: dict[str, bytes] = {}
        self._functions: dict[str, HipKernel] = {}

        device_id = backend.cuda.runtime.getDevice()
        arch = backend._device_arch(device_id)
        compile_options = list(options)
        if not any(opt.startswith("--offload-arch=") for opt in compile_options):
            compile_options.insert(0, f"--offload-arch={arch}")

        hiprtc = backend._bindings.hiprtc
        prog = ctypes.c_void_p()
        backend._bindings.check_hiprtc(
            hiprtc.hiprtcCreateProgram(
                ctypes.byref(prog),
                code.encode("utf-8"),
                b"wombat_hip_module.cu",
                0,
                None,
                None,
            ),
            "hiprtcCreateProgram",
        )
        try:
            for expr in name_expressions:
                backend._bindings.check_hiprtc(
                    hiprtc.hiprtcAddNameExpression(prog, expr.encode("utf-8")),
                    f"hiprtcAddNameExpression({expr})",
                )
            encoded_opts = [opt.encode("utf-8") for opt in compile_options]
            c_opts = (ctypes.c_char_p * len(encoded_opts))(*encoded_opts)
            status = hiprtc.hiprtcCompileProgram(prog, len(encoded_opts), c_opts)
            if status != 0:
                log_size = ctypes.c_size_t()
                hiprtc.hiprtcGetProgramLogSize(prog, ctypes.byref(log_size))
                log_buf = ctypes.create_string_buffer(max(int(log_size.value), 1))
                if log_size.value > 0:
                    hiprtc.hiprtcGetProgramLog(prog, log_buf)
                log_text = log_buf.value.decode("utf-8", errors="replace")
                raise HipRuntimeError(
                    f"hiprtcCompileProgram failed ({status}):\n{log_text}"
                )

            code_size = ctypes.c_size_t()
            backend._bindings.check_hiprtc(
                hiprtc.hiprtcGetCodeSize(prog, ctypes.byref(code_size)),
                "hiprtcGetCodeSize",
            )
            hsaco = ctypes.create_string_buffer(int(code_size.value))
            backend._bindings.check_hiprtc(
                hiprtc.hiprtcGetCode(prog, hsaco),
                "hiprtcGetCode",
            )
            for expr in name_expressions:
                lowered = ctypes.c_char_p()
                rc = hiprtc.hiprtcGetLoweredName(
                    prog,
                    expr.encode("utf-8"),
                    ctypes.byref(lowered),
                )
                if rc == 0 and lowered.value:
                    self._lowered_names[expr] = bytes(lowered.value)
                else:
                    self._lowered_names[expr] = expr.encode("utf-8")
        finally:
            hiprtc.hiprtcDestroyProgram(ctypes.byref(prog))

        mod = ctypes.c_void_p()
        backend._bindings.check_hip(
            backend._bindings.hip.hipModuleLoadData(
                ctypes.byref(mod),
                ctypes.cast(hsaco, ctypes.c_void_p),
            ),
            "hipModuleLoadData",
        )
        self._module = mod

    def get_function(self, name: str) -> HipKernel:
        existing = self._functions.get(name)
        if existing is not None:
            return existing
        if self._module is None:
            raise HipRuntimeError("HIP module is unloaded")
        symbol = self._lowered_names.get(name, name.encode("utf-8"))
        func = ctypes.c_void_p()
        self._backend._bindings.check_hip(
            self._backend._bindings.hip.hipModuleGetFunction(
                ctypes.byref(func),
                self._module,
                symbol,
            ),
            f"hipModuleGetFunction({name})",
        )
        kernel = HipKernel(
            backend=self._backend,
            module_owner=self,
            func=func,
            name=name,
        )
        self._functions[name] = kernel
        return kernel

    def __del__(self) -> None:
        mod = getattr(self, "_module", None)
        if mod is not None:
            self._module = None
            try:
                self._backend._bindings.hip.hipModuleUnload(mod)
            except Exception:
                pass


class _HipEvent:
    def __init__(self, bindings: _HipBindings) -> None:
        self._bindings = bindings
        event = ctypes.c_void_p()
        bindings.check_hip(
            bindings.hip.hipEventCreate(ctypes.byref(event)),
            "hipEventCreate",
        )
        self._event: ctypes.c_void_p | None = event

    def record(self) -> None:
        if self._event is None:
            raise HipRuntimeError("HIP event was destroyed")
        self._bindings.check_hip(
            self._bindings.hip.hipEventRecord(self._event, None),
            "hipEventRecord",
        )

    def synchronize(self) -> None:
        if self._event is None:
            raise HipRuntimeError("HIP event was destroyed")
        self._bindings.check_hip(
            self._bindings.hip.hipEventSynchronize(self._event),
            "hipEventSynchronize",
        )

    def __del__(self) -> None:
        event = getattr(self, "_event", None)
        if event is not None:
            self._event = None
            try:
                self._bindings.hip.hipEventDestroy(event)
            except Exception:
                pass


class _HipDevice:
    def __init__(self, backend: HipBackendModule, device_id: int = 0) -> None:
        self._backend = backend
        self.id = int(device_id)
        self._previous_device: int | None = None

    def use(self) -> _HipDevice:
        self._backend._bindings.check_hip(
            self._backend._bindings.hip.hipSetDevice(self.id),
            f"hipSetDevice({self.id})",
        )
        return self

    def synchronize(self) -> None:
        with self:
            self._backend._bindings.check_hip(
                self._backend._bindings.hip.hipDeviceSynchronize(),
                "hipDeviceSynchronize",
            )

    @property
    def compute_capability(self) -> str:
        return self._backend._device_arch(self.id)

    def __enter__(self) -> _HipDevice:
        self._previous_device = self._backend.cuda.runtime.getDevice()
        self.use()
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        if (
            self._previous_device is not None
            and self._previous_device != self.id
        ):
            self._backend._bindings.hip.hipSetDevice(self._previous_device)
        self._previous_device = None


class _HipRuntimeApi:
    def __init__(self, backend: HipBackendModule) -> None:
        self._backend = backend

    def getDeviceCount(self) -> int:
        count = ctypes.c_int()
        self._backend._bindings.check_hip(
            self._backend._bindings.hip.hipGetDeviceCount(ctypes.byref(count)),
            "hipGetDeviceCount",
        )
        return int(count.value)

    def getDevice(self) -> int:
        dev = ctypes.c_int()
        self._backend._bindings.check_hip(
            self._backend._bindings.hip.hipGetDevice(ctypes.byref(dev)),
            "hipGetDevice",
        )
        return int(dev.value)

    def driverGetVersion(self) -> int:
        version = ctypes.c_int()
        self._backend._bindings.check_hip(
            self._backend._bindings.hip.hipDriverGetVersion(ctypes.byref(version)),
            "hipDriverGetVersion",
        )
        return int(version.value)

    def runtimeGetVersion(self) -> int:
        version = ctypes.c_int()
        self._backend._bindings.check_hip(
            self._backend._bindings.hip.hipRuntimeGetVersion(ctypes.byref(version)),
            "hipRuntimeGetVersion",
        )
        return int(version.value)

    def getDeviceProperties(self, device_id: int) -> dict[str, Any]:
        h = self._backend._bindings.hip
        name_buf = ctypes.create_string_buffer(256)
        self._backend._bindings.check_hip(
            h.hipDeviceGetName(name_buf, 256, int(device_id)),
            f"hipDeviceGetName({device_id})",
        )
        warp_size = ctypes.c_int(64)
        h.hipDeviceGetAttribute(
            ctypes.byref(warp_size),
            _HIP_DEVICE_ATTRIBUTE_WARP_SIZE,
            int(device_id),
        )
        major = ctypes.c_int(0)
        minor = ctypes.c_int(0)
        h.hipDeviceGetAttribute(
            ctypes.byref(major),
            _HIP_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
            int(device_id),
        )
        h.hipDeviceGetAttribute(
            ctypes.byref(minor),
            _HIP_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
            int(device_id),
        )
        gcn_arch = self._backend._device_arch(int(device_id))
        return {
            "name": name_buf.value,
            "warpSize": int(warp_size.value),
            "major": int(major.value),
            "minor": int(minor.value),
            "gcnArchName": gcn_arch,
        }


class _HipCudaNamespace:
    def __init__(self, backend: HipBackendModule) -> None:
        self._backend = backend
        self.runtime = _HipRuntimeApi(backend)

    def Device(self, device_id: int = 0) -> _HipDevice:
        return _HipDevice(self._backend, device_id)

    def Event(self) -> _HipEvent:
        return _HipEvent(self._backend._bindings)

    def get_elapsed_time(self, start: _HipEvent, end: _HipEvent) -> float:
        ms = ctypes.c_float()
        self._backend._bindings.check_hip(
            self._backend._bindings.hip.hipEventElapsedTime(
                ctypes.byref(ms),
                start._event,
                end._event,
            ),
            "hipEventElapsedTime",
        )
        return float(ms.value)


class HipBackendModule:
    """CuPy-compatible facade over native ROCm HIP + HIPRTC."""

    _wombat_gpu_backend = "hip"
    ndarray = HipArray

    def __init__(self) -> None:
        self._bindings = _HipBindings()
        self._memory_pool = _HipMemoryPool(self._bindings)
        self._pinned_pool = _NullPinnedMemoryPool()
        self.cuda = _HipCudaNamespace(self)
        self._arch_cache: dict[int, str] = {}
        self._module_cache: dict[
            tuple[int, str, tuple[str, ...], tuple[str, ...]], HipRawModule
        ] = {}
        self._helper_module_by_device: dict[int, HipRawModule] = {}
        runtime_ver = self.cuda.runtime.runtimeGetVersion()
        self.__version__ = f"hip-ctypes-{runtime_ver}"

    def _device_arch(self, device_id: int) -> str:
        cached = self._arch_cache.get(device_id)
        if cached is not None:
            return cached
        h = self._bindings.hip
        arch = ""
        if hasattr(h, "hipGetDevicePropertiesR0600"):
            buf = ctypes.create_string_buffer(_HIP_PROP_R0600_SIZE)
            status = h.hipGetDevicePropertiesR0600(
                ctypes.cast(buf, ctypes.c_void_p),
                int(device_id),
            )
            if status == 0:
                raw = buf.raw[
                    _HIP_PROP_R0600_GCN_ARCH_OFFSET : _HIP_PROP_R0600_GCN_ARCH_OFFSET
                    + _HIP_PROP_GCN_ARCH_LEN
                ]
                arch = raw.split(b"\x00", 1)[0].decode("utf-8", errors="replace")
        if ":" in arch:
            arch = arch.split(":", 1)[0]
        if not arch:
            major = ctypes.c_int(0)
            minor = ctypes.c_int(0)
            h.hipDeviceGetAttribute(
                ctypes.byref(major),
                _HIP_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                int(device_id),
            )
            h.hipDeviceGetAttribute(
                ctypes.byref(minor),
                _HIP_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                int(device_id),
            )
            arch = f"gfx{major.value}{minor.value:x}"
        self._arch_cache[device_id] = arch
        return arch

    def _helper_module(self) -> HipRawModule:
        device_id = self.cuda.runtime.getDevice()
        existing = self._helper_module_by_device.get(device_id)
        if existing is not None:
            return existing
        expressions: list[str] = []
        for cpp_type in _CPP_TYPE_BY_DTYPE.values():
            expressions.append(f"wombat_strided_copy<{cpp_type}, {cpp_type}>")
            expressions.append(f"wombat_strided_fill<{cpp_type}>")
        expressions.extend(
            [
                "wombat_strided_copy<float, double>",
                "wombat_strided_copy<double, float>",
                "wombat_add_broadcast<float, float>",
                "wombat_add_broadcast<double, double>",
                "wombat_add_broadcast<double, float>",
                "wombat_divide_scalar<float>",
                "wombat_divide_scalar<double>",
            ]
        )
        module = self.RawModule(
            code=_HELPER_KERNEL_SOURCE,
            options=(
                "-std=c++11",
                "-ffp-contract=off",
                "-fhip-fp32-correctly-rounded-divide-sqrt",
            ),
            name_expressions=tuple(expressions),
        )
        self._helper_module_by_device[device_id] = module
        return module

    def RawModule(
        self,
        *,
        code: str,
        options: tuple[str, ...] = (),
        name_expressions: tuple[str, ...] = (),
    ) -> HipRawModule:
        device_id = self.cuda.runtime.getDevice()
        key = (device_id, code, tuple(options), tuple(name_expressions))
        cached = self._module_cache.get(key)
        if cached is not None:
            return cached
        module = HipRawModule(
            backend=self,
            code=code,
            options=tuple(options),
            name_expressions=tuple(name_expressions),
        )
        self._module_cache[key] = module
        return module

    def get_default_memory_pool(self) -> _HipMemoryPool:
        return self._memory_pool

    def get_default_pinned_memory_pool(self) -> _NullPinnedMemoryPool:
        return self._pinned_pool

    def empty(
        self,
        shape: int | tuple[int, ...],
        dtype: np.dtype[Any] | type[Any] | str = np.float64,
    ) -> HipArray:
        resolved_shape = _normalize_shape(shape)
        resolved_dtype = np.dtype(dtype)
        nbytes = (
            (math.prod(resolved_shape) if resolved_shape else 1)
            * int(resolved_dtype.itemsize)
        )
        device_id = self.cuda.runtime.getDevice()
        allocation = _HipAllocation(self._memory_pool, nbytes, device_id)
        return HipArray(
            backend=self,
            allocation=allocation,
            shape=resolved_shape,
            strides=_c_strides(resolved_shape, int(resolved_dtype.itemsize)),
            dtype=resolved_dtype,
        )

    def zeros(
        self,
        shape: int | tuple[int, ...],
        dtype: np.dtype[Any] | type[Any] | str = np.float64,
    ) -> HipArray:
        array = self.empty(shape, dtype=dtype)
        if array.nbytes > 0:
            self._bindings.check_hip(
                self._bindings.hip.hipMemsetAsync(
                    ctypes.c_void_p(array.data.ptr),
                    0,
                    array.nbytes,
                    None,
                ),
                "hipMemsetAsync(zeros)",
            )
        return array

    def asarray(
        self,
        values: Any,
        dtype: np.dtype[Any] | type[Any] | str | None = None,
    ) -> HipArray:
        if isinstance(values, HipArray):
            if dtype is None or values.dtype == np.dtype(dtype):
                return values
            target = self.empty(values.shape, dtype=dtype)
            self._copy_array(target, values)
            return target
        host = np.asarray(values, dtype=dtype, order="C")
        device = self.empty(host.shape, dtype=host.dtype)
        device.set(host)
        return device

    def asnumpy(self, values: HipArray) -> np.ndarray:
        if not isinstance(values, HipArray):
            raise TypeError("asnumpy expects a HipArray")
        contiguous = values if values.flags.c_contiguous else values.copy()
        host = np.empty(contiguous.shape, dtype=contiguous.dtype, order="C")
        if contiguous.nbytes > 0:
            self._bindings.check_hip(
                self._bindings.hip.hipMemcpy(
                    ctypes.c_void_p(host.ctypes.data),
                    ctypes.c_void_p(contiguous.data.ptr),
                    contiguous.nbytes,
                    _HIP_MEMCPY_DEVICE_TO_HOST,
                ),
                "hipMemcpy(D2H)",
            )
        return host

    def copyto(self, dst: HipArray, src: HipArray) -> None:
        if not isinstance(dst, HipArray) or not isinstance(src, HipArray):
            raise TypeError("copyto expects HipArray arguments")
        self._copy_array(dst, src)

    def _copy_array(self, dst: HipArray, src: HipArray) -> None:
        if dst.shape != src.shape:
            raise ValueError(
                f"cannot copy shape {src.shape} into destination shape {dst.shape}"
            )
        if dst.size == 0:
            return
        if (
            dst.dtype == src.dtype
            and dst.flags.c_contiguous
            and src.flags.c_contiguous
        ):
            self._bindings.check_hip(
                self._bindings.hip.hipMemcpyAsync(
                    ctypes.c_void_p(dst.data.ptr),
                    ctypes.c_void_p(src.data.ptr),
                    dst.nbytes,
                    _HIP_MEMCPY_DEVICE_TO_DEVICE,
                    None,
                ),
                "hipMemcpyAsync(D2D)",
            )
            return
        src_cpp = _CPP_TYPE_BY_DTYPE.get(src.dtype)
        dst_cpp = _CPP_TYPE_BY_DTYPE.get(dst.dtype)
        if src_cpp is None or dst_cpp is None:
            raise TypeError(
                f"unsupported strided copy dtypes {src.dtype} -> {dst.dtype}"
            )
        if dst.ndim > _MAX_STRIDED_NDIM:
            raise ValueError(f"strided copy supports up to {_MAX_STRIDED_NDIM} dims")
        info = _WombatDimInfo()
        info.ndim = max(dst.ndim, 1)
        if dst.ndim == 0:
            info.shape[0] = 1
            info.src_stride[0] = 0
            info.dst_stride[0] = 0
        else:
            for axis in range(dst.ndim):
                info.shape[axis] = dst.shape[axis]
                info.src_stride[axis] = src.strides[axis]
                info.dst_stride[axis] = dst.strides[axis]
        kernel = self._helper_module().get_function(
            f"wombat_strided_copy<{src_cpp}, {dst_cpp}>"
        )
        total = dst.size
        threads = 256
        blocks = (total + threads - 1) // threads
        kernel((blocks,), (threads,), (src, dst, info, np.int64(total)))

    def _strided_fill(self, dst: HipArray, scalar: np.generic) -> None:
        dst_cpp = _CPP_TYPE_BY_DTYPE.get(dst.dtype)
        if dst_cpp is None:
            raise TypeError(f"unsupported fill dtype {dst.dtype}")
        if dst.ndim > _MAX_STRIDED_NDIM:
            raise ValueError(f"strided fill supports up to {_MAX_STRIDED_NDIM} dims")
        info = _WombatDimInfo()
        info.ndim = max(dst.ndim, 1)
        if dst.ndim == 0:
            info.shape[0] = 1
            info.dst_stride[0] = 0
        else:
            for axis in range(dst.ndim):
                info.shape[axis] = dst.shape[axis]
                info.dst_stride[axis] = dst.strides[axis]
        kernel = self._helper_module().get_function(
            f"wombat_strided_fill<{dst_cpp}>"
        )
        total = dst.size
        threads = 256
        blocks = (total + threads - 1) // threads
        kernel((blocks,), (threads,), (dst, scalar, info, np.int64(total)))

    def add(
        self,
        left: HipArray,
        right: HipArray,
        *,
        out: HipArray | None = None,
    ) -> HipArray:
        if not isinstance(left, HipArray) or not isinstance(right, HipArray):
            raise TypeError("add expects HipArray operands")
        target = self.empty(left.shape, dtype=left.dtype) if out is None else out
        if not isinstance(target, HipArray):
            raise TypeError("add out must be a HipArray")
        if target.shape != left.shape or target.dtype != left.dtype:
            raise ValueError("add output must match left shape and dtype")
        if not left.flags.c_contiguous or not target.flags.c_contiguous:
            raise ValueError("add requires C-contiguous left and output arrays")
        if right.shape == left.shape:
            right_contig = right if right.flags.c_contiguous else right.copy()
            inner_count = left.size
        elif (
            right.ndim == left.ndim
            and right.shape[0] == 1
            and right.shape[1:] == left.shape[1:]
        ):
            right_contig = right if right.flags.c_contiguous else right.copy()
            inner_count = right_contig.size
        else:
            raise ValueError(
                f"unsupported add broadcast shapes {left.shape} and {right.shape}"
            )
        if left.size == 0:
            return target
        acc_cpp = _CPP_TYPE_BY_DTYPE.get(left.dtype)
        val_cpp = _CPP_TYPE_BY_DTYPE.get(right_contig.dtype)
        if (acc_cpp, val_cpp) not in {
            ("float", "float"),
            ("double", "double"),
            ("double", "float"),
        }:
            raise TypeError(
                f"unsupported add dtypes {left.dtype} and {right_contig.dtype}"
            )
        kernel = self._helper_module().get_function(
            f"wombat_add_broadcast<{acc_cpp}, {val_cpp}>"
        )
        total = left.size
        threads = 256
        blocks = (total + threads - 1) // threads
        kernel(
            (blocks,),
            (threads,),
            (left, right_contig, target, np.int64(inner_count), np.int64(total)),
        )
        return target

    def divide(
        self,
        numerator: HipArray,
        denominator: Any,
        *,
        out: HipArray | None = None,
        casting: str = "same_kind",
    ) -> HipArray:
        _ = casting
        if not isinstance(numerator, HipArray):
            raise TypeError("divide numerator must be a HipArray")
        if numerator.dtype != np.dtype(np.float64):
            raise TypeError("HIP divide supports float64 numerator")
        if not numerator.flags.c_contiguous:
            raise ValueError("HIP divide requires C-contiguous numerator")
        target = (
            self.empty(numerator.shape, dtype=numerator.dtype)
            if out is None
            else out
        )
        if not isinstance(target, HipArray) or target.shape != numerator.shape:
            raise ValueError("divide output must match numerator shape")
        if not target.flags.c_contiguous:
            raise ValueError("HIP divide requires C-contiguous output")
        dst_cpp = _CPP_TYPE_BY_DTYPE.get(target.dtype)
        if dst_cpp not in {"float", "double"}:
            raise TypeError("HIP divide output must be float32 or float64")
        if numerator.size == 0:
            return target
        kernel = self._helper_module().get_function(
            f"wombat_divide_scalar<{dst_cpp}>"
        )
        total = numerator.size
        threads = 256
        blocks = (total + threads - 1) // threads
        kernel(
            (blocks,),
            (threads,),
            (numerator, np.float64(denominator), target, np.int64(total)),
        )
        return target


_HIP_MODULE_SINGLETON: HipBackendModule | None = None


def get_hip_module() -> HipBackendModule:
    global _HIP_MODULE_SINGLETON
    if _HIP_MODULE_SINGLETON is None:
        _HIP_MODULE_SINGLETON = HipBackendModule()
    return _HIP_MODULE_SINGLETON
