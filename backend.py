"""Shared array backend: array module, float type, tensor initializers, and the
inference_mode / empty_weights construction contexts.

Select XP_RUNTIME=CPU or XP_PRECISION=bfloat16 before importing the library."""
import os
import numpy as np
import ml_dtypes


# Array backend selection and CUDA setup.

runtime = os.environ.get('XP_RUNTIME', 'CUDA')

assert runtime == "CUDA" or runtime == "CPU"

if runtime == "CUDA":

    os.environ.setdefault('CUPY_TF32', "1")
    os.environ['CUPY_ACCELERATORS'] = "cub,cutensor"

    import cupy
    from cupy.cuda import cublas

    cublas_handle = cupy.cuda.Device().cublas_handle
    cublas.setMathMode(cublas_handle, cublas.CUBLAS_TENSOR_OP_MATH)

    xp = cupy
else:
    xp = np


# Precision types and backend compatibility.

precision = os.environ.get('XP_PRECISION', 'float32')

FLOAT_TYPE = xp.float32         # FP32 computation, training state, RNG, and positions.
HALF_TYPE  = ml_dtypes.bfloat16 # Low-precision weight/activation storage.

MODEL_DTYPE = HALF_TYPE if precision == 'bfloat16' else FLOAT_TYPE

if precision not in ('float32', 'bfloat16'):
    raise ValueError('XP_PRECISION must be float32 or bfloat16')

if precision == 'bfloat16':
    if xp is np:
        raise ValueError('BF16 execution requires the patched CuPy CUDA backend')
    if int(xp.cuda.Device().compute_capability) < 80:
        raise ValueError('BF16 execution requires CUDA compute capability >= 8.0')

    try:
        xp.empty(0, dtype=HALF_TYPE)
    except (TypeError, ValueError) as error:
        raise RuntimeError('Install the BF16-enabled CuPy build') from error

# Model construction contexts: training state and checkpoint allocation.

INFERENCE_MODE = False
EMPTY_WEIGHTS = False


class inference_mode:

    """Build and run a model without any of the state that only backward needs.

    Layers constructed inside this context allocate no gradient, moment or variance
    buffers - three extra full size copies of every parameter - and Network._forward
    drops each layer's cached activations as soon as the next layer has consumed them.
    For a Gemma 4 31B configuration that is the difference between ~474 GiB and
    ~115 GiB.

    Construction has to happen inside the context, because the buffers are allocated
    in each layer's __init__:

        with inference_mode():
            model = gemma_gpt(**config)

        model.predict(tokens)          # fine, inside or outside the context

    Layers remember how they were built, so prediction behaves correctly either way.
    Calling backward() on such a model raises, which is the intent - there is nowhere
    for a gradient to accumulate.
    """

    def __init__(self, enabled = True):
        self.enabled = enabled

    def __enter__(self):
        global INFERENCE_MODE
        self.previous  = INFERENCE_MODE
        INFERENCE_MODE = self.enabled
        return self

    def __exit__(self, *exception):
        global INFERENCE_MODE
        INFERENCE_MODE = self.previous
        return False


class empty_weights:
    """Allocate checkpoint destinations without initializing their values."""

    def __enter__(self):
        global EMPTY_WEIGHTS
        if not INFERENCE_MODE:
            raise RuntimeError("empty_weights requires inference_mode")
        self.previous = EMPTY_WEIGHTS
        EMPTY_WEIGHTS = True
        return self

    def __exit__(self, *exception):
        global EMPTY_WEIGHTS
        EMPTY_WEIGHTS = self.previous


# Tensor helpers: initialization and host conversion.

def init_tensor(shape, *, mode="normal", scale=1.0, dtype=None, empty=None):
    """Initialize compute storage; empty=True skips filling checkpoint destinations.

    Omitted empty follows empty_weights(); explicit True/False overrides it.
    Normal samples are generated and scaled in FP32 before conversion to dtype.
    """
    dtype = MODEL_DTYPE if dtype is None else dtype
    
    if mode not in ("normal", "zeros", "ones"):
        raise ValueError("mode must be 'normal', 'zeros', or 'ones'")
    
    if empty is None:
        empty = EMPTY_WEIGHTS
        
    if empty:
        return xp.empty(shape, dtype=dtype)
    
    if mode == "zeros" or scale == 0:
        return xp.zeros(shape, dtype=dtype)
    
    if mode == "ones":
        return xp.full(shape, scale, dtype=dtype)
    
    else:
        values = xp.random.default_rng().standard_normal(shape, dtype=FLOAT_TYPE)
        values *= FLOAT_TYPE(scale)
        
        return values.astype(dtype, copy=False)


def to_numpy(array):
    """Return a host array from either backend."""
    return np.asarray(array) if xp is np else xp.asnumpy(array)
