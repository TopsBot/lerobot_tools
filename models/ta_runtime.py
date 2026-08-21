"""ctypes wrapper over the MES20-16A NPU runtime (libta_runtime.so).

The board ships only the C API (ta-runtime-api.h); there is no Python binding.
This module exposes a minimal, NumPy-friendly wrapper so an NBG (.nb) model can
be loaded and executed on the VIP9200 NPU from Python.

Usage:
    from ta_runtime import TaRuntime, TaModel
    with TaRuntime():                       # init/deinit the library once
        m = TaModel("model.nb")             # load onto core 0
        outs = m.run({"input": np_array})   # dict by name, or list by index
        m.close()

Design notes:
  * ta_runtime_context is a uint64 handle (opaque). We pass &ctx as needed.
  * Inputs are copied into runtime-owned buffers via set_input_cva.
  * Outputs are read from buffers we create + register via set_output.
  * The .nb records input/output dtype + shape; we honor them exactly and
    surface float32 views to the caller (converting fp16<->fp32 as needed).
"""
import sys

sys.dont_write_bytecode = True

import ctypes as C
import os
import numpy as np

_LIB_PATH = os.environ.get("TA_RUNTIME_LIB", "/usr/local/lib/libta_runtime.so")
MAX_DIM = 8
MAX_NAME = 256

# taconn_query_type_e
Q_DRIVER_VERSION = 0
Q_IN_OUT_NUM = 1
Q_INPUT_ATTR = 2
Q_OUTPUT_ATTR = 3
Q_LAYER_COUNT = 4
Q_NETWORK_NAME = 5
Q_PROFILING = 6

# taconn_data_format_e -> numpy dtype
_FMT_NP = {
    0: np.float32, 1: np.float16, 2: np.uint8, 3: np.int8,
    4: np.uint16, 5: np.int16, 8: np.int32, 9: np.uint32,
    10: np.int64, 11: np.uint64, 12: np.float64,
}
_FMT_NAME = {
    0: "fp32", 1: "fp16", 2: "uint8", 3: "int8", 4: "uint16",
    5: "int16", 6: "char", 7: "bfp16", 8: "int32", 9: "uint32",
    10: "int64", 11: "uint64", 12: "fp64",
}


class InOutNum(C.Structure):
    _fields_ = [("input_num", C.c_uint32), ("output_num", C.c_uint32)]


class _QuantDFP(C.Structure):
    _fields_ = [("fixed_point_pos", C.c_int)]


class _QuantAffine(C.Structure):
    _fields_ = [("tf_scale", C.c_float), ("tf_zero_point", C.c_int)]


class _QuantUnion(C.Union):
    _fields_ = [("dfp", _QuantDFP), ("affine", _QuantAffine)]


class InOutAttr(C.Structure):
    _fields_ = [
        ("index", C.c_uint),
        ("dim_count", C.c_uint),
        ("dim_size", C.c_ulong * MAX_DIM),
        ("data_format", C.c_uint),
        ("quant_format", C.c_uint),
        ("quant_data", _QuantUnion),
        ("name", C.c_char * MAX_NAME),
    ]


class TaInput(C.Structure):
    _fields_ = [("index", C.c_uint32), ("data", C.c_void_p), ("size", C.c_uint32)]


class TaBuffer(C.Structure):
    _fields_ = [("data", C.c_void_p), ("size", C.c_uint32)]


def _shape(attr):
    return tuple(int(attr.dim_size[i]) for i in range(attr.dim_count))


class TaRuntimeError(RuntimeError):
    pass


def _check(rc, what):
    if rc != 0:
        raise TaRuntimeError(f"{what} failed: 0x{rc & 0xffffffff:08X}")


_lib = None


def _load_lib():
    global _lib
    if _lib is not None:
        return _lib
    lib = C.CDLL(_LIB_PATH, mode=C.RTLD_GLOBAL)
    lib.ta_runtime_init.restype = C.c_int
    lib.ta_runtime_deinit.restype = C.c_int
    lib.ta_runtime_load_model_from_file.restype = C.c_int
    lib.ta_runtime_load_model_from_file.argtypes = [C.POINTER(C.c_uint64), C.c_char_p, C.c_uint32]
    lib.ta_runtime_query.restype = C.c_int
    lib.ta_runtime_query.argtypes = [C.POINTER(C.c_uint64), C.c_uint32, C.c_void_p]
    lib.ta_runtime_set_input_cva.restype = C.c_int
    lib.ta_runtime_set_input_cva.argtypes = [C.POINTER(C.c_uint64), C.c_uint32, C.POINTER(TaInput)]
    lib.ta_runtime_create_buffer.restype = C.c_int
    lib.ta_runtime_create_buffer.argtypes = [C.POINTER(C.c_uint64), C.c_uint32, C.POINTER(TaBuffer)]
    lib.ta_runtime_destroy_buffer.restype = C.c_int
    lib.ta_runtime_destroy_buffer.argtypes = [C.POINTER(C.c_uint64), C.POINTER(TaBuffer)]
    lib.ta_runtime_set_output.restype = C.c_int
    lib.ta_runtime_set_output.argtypes = [C.POINTER(C.c_uint64), C.c_uint32, C.POINTER(TaBuffer)]  # (count, array)
    lib.ta_runtime_run_network.restype = C.c_int
    lib.ta_runtime_run_network.argtypes = [C.POINTER(C.c_uint64)]
    lib.ta_runtime_destroy_context.restype = C.c_int
    lib.ta_runtime_destroy_context.argtypes = [C.POINTER(C.c_uint64)]
    if hasattr(lib, "ta_runtime_invalidate_buffer"):
        lib.ta_runtime_invalidate_buffer.restype = C.c_int
        lib.ta_runtime_invalidate_buffer.argtypes = [C.POINTER(C.c_uint64), C.POINTER(TaBuffer)]
    _lib = lib
    return lib


_libc = None
_INPUT_ALIGN = 256      # set_input_cva rejects unaligned host pointers


def _libc_lib():
    """libc for posix_memalign/free — inputs must be 256-byte-aligned host
    buffers (confirmed against the vendor qa_cases reference binary)."""
    global _libc
    if _libc is None:
        _libc = C.CDLL("libc.so.6")
        _libc.posix_memalign.argtypes = [C.POINTER(C.c_void_p), C.c_size_t, C.c_size_t]
        _libc.posix_memalign.restype = C.c_int
        _libc.free.argtypes = [C.c_void_p]
    return _libc


def _alloc_aligned(nbytes):
    lc = _libc_lib()
    ptr = C.c_void_p()
    rc = lc.posix_memalign(C.byref(ptr), _INPUT_ALIGN, nbytes)
    if rc != 0:
        raise TaRuntimeError(f"posix_memalign({nbytes}) failed: {rc}")
    return ptr


class TaRuntime:
    """Library-level init/deinit. Use as a context manager or call open()/close()."""

    def __init__(self):
        self.lib = _load_lib()
        self._open = False

    def open(self):
        if not self._open:
            _check(self.lib.ta_runtime_init(), "ta_runtime_init")
            self._open = True
        return self

    def close(self):
        if self._open:
            self.lib.ta_runtime_deinit()
            self._open = False

    def __enter__(self):
        return self.open()

    def __exit__(self, *a):
        self.close()


class TaModel:
    """A single NBG model loaded on the NPU."""

    def __init__(self, nb_path, core_index=0):
        self.lib = _load_lib()
        self.ctx = C.c_uint64(0)
        self._closed = True
        _check(self.lib.ta_runtime_load_model_from_file(
            C.byref(self.ctx), nb_path.encode(), core_index),
            f"load_model_from_file({nb_path})")
        num = InOutNum()
        _check(self.lib.ta_runtime_query(C.byref(self.ctx), Q_IN_OUT_NUM, C.byref(num)),
               "query IN_OUT_NUM")
        self.n_in, self.n_out = num.input_num, num.output_num
        self.in_attrs = [self._attr(Q_INPUT_ATTR, i) for i in range(self.n_in)]
        self.out_attrs = [self._attr(Q_OUTPUT_ATTR, i) for i in range(self.n_out)]
        # pre-allocate output buffers (sizes fixed by the model). set_output
        # takes the OUTPUT COUNT and an ARRAY of buffers (index-ordered), not a
        # per-index call.
        self._out_bufs = []
        out_arr = (TaBuffer * self.n_out)()
        for i, a in enumerate(self.out_attrs):
            if a.data_format not in _FMT_NP:
                raise TaRuntimeError(f"unsupported output data format: {a.data_format}")
            nbytes = int(np.prod(_shape(a))) * np.dtype(_FMT_NP[a.data_format]).itemsize
            buf = TaBuffer()
            _check(self.lib.ta_runtime_create_buffer(C.byref(self.ctx), nbytes, C.byref(buf)),
                   "create_buffer(out)")
            out_arr[i] = buf
            self._out_bufs.append((buf, nbytes))
        self._out_arr = out_arr
        self._closed = False

    def _attr(self, qtype, index):
        a = InOutAttr()
        a.index = index
        _check(self.lib.ta_runtime_query(C.byref(self.ctx), qtype, C.byref(a)),
               f"query attr {qtype}[{index}]")
        return a

    def describe(self):
        def fmt(a, tag):
            return (f"  {tag}[{a.index}] '{a.name.decode(errors='replace')}' "
                    f"shape={_shape(a)} fmt={_FMT_NAME.get(a.data_format, a.data_format)} "
                    f"qfmt={a.quant_format} scale={a.quant_data.affine.tf_scale:.6g} "
                    f"zp={a.quant_data.affine.tf_zero_point}")
        lines = [f"NBG: {self.n_in} inputs, {self.n_out} outputs"]
        lines += [fmt(a, "in") for a in self.in_attrs]
        lines += [fmt(a, "out") for a in self.out_attrs]
        return "\n".join(lines)

    def _quantize_input(self, attr, arr):
        """Convert a float32 array to the model's expected input dtype."""
        fmt = attr.data_format
        if fmt not in _FMT_NP:
            raise TaRuntimeError(f"unsupported input data format: {fmt}")
        np_dt = _FMT_NP[fmt]
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        if fmt == 0:            # fp32
            return arr
        if fmt == 1:            # fp16
            return arr.astype(np.float16)
        # affine (uint8/int8) quantization
        if attr.quant_format == 2:      # ASYMMETRIC
            scale = attr.quant_data.affine.tf_scale or 1.0
            zp = attr.quant_data.affine.tf_zero_point
            q = np.round(arr / scale + zp)
            info = np.iinfo(np_dt)
            return np.clip(q, info.min, info.max).astype(np_dt)
        if attr.quant_format == 1:      # DFP
            fl = attr.quant_data.dfp.fixed_point_pos
            q = np.round(arr * (2.0 ** fl))
            info = np.iinfo(np_dt)
            return np.clip(q, info.min, info.max).astype(np_dt)
        return arr.astype(np_dt)        # NONE / passthrough

    def _dequantize_output(self, attr, raw):
        fmt = attr.data_format
        a = raw.astype(np.float32)
        if fmt in (0, 1):       # fp32 / fp16 already real values
            return a
        if attr.quant_format == 2:
            scale = attr.quant_data.affine.tf_scale or 1.0
            zp = attr.quant_data.affine.tf_zero_point
            return (a - zp) * scale
        if attr.quant_format == 1:
            fl = attr.quant_data.dfp.fixed_point_pos
            return a / (2.0 ** fl)
        return a

    def run(self, inputs):
        """inputs: dict name->np.ndarray(float32) or list by index.
        Returns list of float32 outputs in index order.

        Inputs are quantized to the model dtype, copied into 256-byte-aligned
        host buffers (posix_memalign), and registered in ONE set_input_cva call
        (count + array), matching the vendor reference. Outputs were registered
        in __init__ and are read back after run_network."""
        # NBG tensor names are generic ("input/output[N]"), so a dict is matched
        # by name only when the names are meaningful; otherwise inputs must be a
        # list/tuple in index order (the reliable path).
        if self._closed:
            raise TaRuntimeError("cannot run a closed NPU model")
        if isinstance(inputs, dict):
            names = [a.name.decode(errors="replace") for a in self.in_attrs]
            if all(nm in inputs for nm in names) and len(set(names)) == len(names):
                arrs = [inputs[nm] for nm in names]
            else:
                # names not usable as keys — take values in index order
                vals = list(inputs.values())
                if len(vals) != self.n_in:
                    raise ValueError(f"expected {self.n_in} inputs, got {len(vals)}; "
                                     "pass a list in index order")
                arrs = vals
        else:
            arrs = list(inputs)
        if len(arrs) != self.n_in:
            raise ValueError(f"expected {self.n_in} inputs, got {len(arrs)}")
        in_arr = (TaInput * self.n_in)()
        self._in_ptrs = []      # keep aligned buffers alive across the run
        for i, (a, arr) in enumerate(zip(self.in_attrs, arrs)):
            q = np.ascontiguousarray(self._quantize_input(a, arr))
            expected_shape = _shape(a)
            expected_nbytes = int(np.prod(expected_shape)) * np.dtype(_FMT_NP[a.data_format]).itemsize
            if q.nbytes != expected_nbytes:
                raise ValueError(
                    f"input[{i}] has {q.nbytes} bytes, expected {expected_nbytes} for shape {expected_shape}"
                )
            ptr = _alloc_aligned(q.nbytes)
            C.memmove(ptr, q.ctypes.data, q.nbytes)
            self._in_ptrs.append(ptr)
            in_arr[i] = TaInput(index=a.index, data=ptr, size=q.nbytes)
        try:
            def bind_and_run():
                # The vendor API treats input/output bindings as part of one
                # run, so both sides are rebound for every invocation.
                _check(self.lib.ta_runtime_set_input_cva(
                    C.byref(self.ctx), self.n_in, in_arr
                ), "set_input_cva")
                _check(self.lib.ta_runtime_set_output(
                    C.byref(self.ctx), self.n_out, self._out_arr
                ), "set_output")
                _check(self.lib.ta_runtime_run_network(C.byref(self.ctx)), "run_network")

            bind_and_run()
            results = []
            for a, (buf, nbytes) in zip(self.out_attrs, self._out_bufs):
                if hasattr(self.lib, "ta_runtime_invalidate_buffer"):
                    _check(self.lib.ta_runtime_invalidate_buffer(
                        C.byref(self.ctx), C.byref(buf)
                    ), "invalidate_buffer")
                np_dt = np.dtype(_FMT_NP[a.data_format])
                shape = _shape(a)
                # read raw bytes (frombuffer handles fp16, which ctypes cannot)
                nbytes_real = int(np.prod(shape)) * np_dt.itemsize
                blob = C.string_at(buf.data, nbytes_real)
                raw = np.frombuffer(blob, dtype=np_dt).reshape(shape).copy()
                results.append(self._dequantize_output(a, raw))
            return results
        finally:
            for ptr in self._in_ptrs:
                _libc_lib().free(ptr)
            self._in_ptrs = []

    def close(self):
        if getattr(self, "_closed", True):
            return
        for buf, _ in self._out_bufs:
            self.lib.ta_runtime_destroy_buffer(C.byref(self.ctx), C.byref(buf))
        self.lib.ta_runtime_destroy_context(C.byref(self.ctx))
        self._closed = True

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


if __name__ == "__main__":
    import sys
    with TaRuntime():
        for path in sys.argv[1:]:
            m = TaModel(path)
            print(f"== {path} ==")
            print(m.describe())
            m.close()
