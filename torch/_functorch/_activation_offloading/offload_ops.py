"""Custom ops for async activation offloading between GPU and CPU.

These ops encapsulate stream management internally, producing a clean 2-node
IR pattern (offload/reload + wait_tensor) similar to c10d functional collectives.

A single dedicated transfer stream handles all D2H/H2D copies.
Completion events are keyed by output tensor device and data_ptr(), then stored
in a module-level registry, so ``ao.wait_tensor`` takes only the tensor itself
(plus optional ``keepalive`` and ``last_use_of_storage`` args).

Offload pattern:
    cpu_tensor = ao.offload(gpu_tensor)
    cpu_tensor = ao.wait_tensor(cpu_tensor, last_use_of_storage=gpu_tensor)
        The explicit last_use_of_storage edge keeps the GPU storage live until
        the sunk wait completes. This prevents compiler-planned buffer reuse
        from overwriting storage still being read by the async D2H copy.

Reload pattern:
    gpu_tensor = ao.reload(cpu_tensor, device)
    gpu_tensor = ao.wait_tensor(gpu_tensor, keepalive=cpu_tensor)
        keepalive keeps the CPU tensor live until the H2D copy completes.

The optional ``last_use_of_storage`` arg creates a dependency on a tensor whose
storage must outlive the async transfer but is not otherwise connected by a
data-flow edge in the graph.
"""

import torch
from torch._library.custom_ops import custom_op
from torch.fx import has_side_effect


# --- Global transfer stream (one per device, lazily created) ---
_transfer_streams: dict[torch.device, torch.cuda.Stream] = {}


def _get_or_create_transfer_stream(device: torch.device) -> torch.cuda.Stream:
    if device not in _transfer_streams:
        _transfer_streams[device] = torch.cuda.Stream(device=device)
    return _transfer_streams[device]


# --- Pinned memory pool (avoids per-offload cudaHostAlloc overhead) ---
# Keyed by (numel, dtype) to prevent cross-dtype reuse.
# Not keyed by device: pinned CPU memory is host-side and accessible from
# any GPU. Cross-device reuse is safe because wait_tensor synchronizes the
# transfer (via wait_event) before _pool_free returns the buffer — the
# buffer is never in-flight when reused.
_pinned_pool: dict[tuple[int, torch.dtype], list[torch.Tensor]] = {}
_pool_enabled: bool = False
_pool_managed_ptrs: set[int] = set()


def _maybe_pool_alloc(numel: int, dtype: torch.dtype) -> torch.Tensor:
    """Get a pinned CPU buffer from the pool (if enabled), or allocate fresh."""
    if _pool_enabled:
        key = (numel, dtype)
        bucket = _pinned_pool.get(key)
        if bucket:
            buf = bucket.pop()
            _pool_managed_ptrs.add(buf.data_ptr())
            return buf
        buf = torch.empty(numel, dtype=dtype, device="cpu", pin_memory=True)
        _pool_managed_ptrs.add(buf.data_ptr())
        return buf
    return torch.empty(numel, dtype=dtype, device="cpu", pin_memory=True)


def _pool_free(buf: torch.Tensor) -> None:
    """Return a pinned buffer to the pool, or free its storage if pool disabled."""
    ptr = buf.data_ptr()
    if ptr in _pool_managed_ptrs:
        key = (buf.nelement(), buf.dtype)
        _pinned_pool.setdefault(key, []).append(buf)
    else:
        storage = buf.untyped_storage()
        if storage.size() > 0:
            storage.resize_(0)


def _pool_clear() -> None:
    """Free all cached pinned buffers."""
    _pinned_pool.clear()
    _pool_managed_ptrs.clear()


import contextlib


@contextlib.contextmanager
def pinned_memory_pool(enabled: bool = True):
    """Context manager that controls pinned memory pooling for offload ops.

    Without this context manager, ``ao.offload`` allocates a fresh pinned
    buffer every call and ``ao.wait_tensor`` does not cache freed buffers.
    Inside the context with ``enabled=True``, buffers are reused across
    calls, avoiding the ~3 ms per-tensor ``cudaHostAlloc`` overhead::

        with pinned_memory_pool():
            for step in range(num_steps):
                train_step()  # ao.offload/reload reuse pooled buffers
        # pinned buffers freed here

    Nestable: inner contexts save and restore the outer state.
    Pass ``enabled=False`` to temporarily disable pooling.
    """
    global _pool_enabled
    saved = _pool_enabled
    _pool_enabled = enabled
    try:
        yield
    finally:
        if not saved:
            _pool_clear()
        _pool_enabled = saved


# --- Wait registry: maps (device, data_ptr()) -> (completion_event, device) ---
# Created by ao.offload / ao.reload, consumed (popped) by ao.wait_tensor.
# Not thread-safe: graph execution is single-threaded Python.
_WaitKey = tuple[str, int, int]
_wait_registry: dict[_WaitKey, tuple[torch.Event, torch.device]] = {}


def _wait_key(tensor: torch.Tensor) -> _WaitKey:
    device_index = -1 if tensor.device.index is None else tensor.device.index
    return (tensor.device.type, device_index, tensor.data_ptr())


def _register_wait(tensor: torch.Tensor, device: torch.device) -> torch.Event:
    """Create an event for an async transfer and register it for wait_tensor."""
    key = _wait_key(tensor)
    if key in _wait_registry:
        raise RuntimeError(
            f"ao.wait_tensor: pending transfer already registered for "
            f"tensor key={key}. Every ao.offload/ao.reload result must be "
            "waited exactly once before its storage is reused."
        )
    event = torch.Event()
    _wait_registry[key] = (event, device)
    return event


def _pop_wait(tensor: torch.Tensor) -> tuple[torch.Event, torch.device]:
    key = _wait_key(tensor)
    try:
        return _wait_registry.pop(key)
    except KeyError:
        raise RuntimeError(
            f"ao.wait_tensor: no pending transfer for tensor key={key}. "
            "Every ao.wait_tensor must be paired with a preceding ao.offload or ao.reload."
        ) from None


def _clear_wait_registry() -> None:
    _wait_registry.clear()


# Treat the source as logically mutated: the async D2H copy is an outstanding
# read of its storage, so later compiler-generated in-place writes must not
# reuse that storage until the copy is sequenced.
@custom_op("ao::offload", mutates_args={"tensor"})
def offload(tensor: torch.Tensor) -> torch.Tensor:
    """Async offload a GPU tensor to CPU on the dedicated transfer stream.

    Explicitly records the source GPU tensor on the transfer stream. This is
    intentional: without keepalive, the compiler frees the GPU buffer right
    after this op (the AC free point). record_stream prevents the allocator from
    reusing the block while the D2H is still reading it on the transfer stream,
    without stalling compute.
    """
    device = tensor.device
    transfer_stream = _get_or_create_transfer_stream(device)
    current_stream = torch.accelerator.current_stream(device)

    transfer_stream.wait_stream(current_stream)
    tensor.record_stream(transfer_stream)

    torch.accelerator.set_stream(transfer_stream)
    result = _maybe_pool_alloc(tensor.nelement(), tensor.dtype).view(tensor.shape)
    completion_event = _register_wait(result, device)
    result.copy_(tensor, non_blocking=True)
    transfer_stream.record_event(completion_event)
    torch.accelerator.set_stream(current_stream)

    return result


@offload.register_fake
def _(tensor: torch.Tensor) -> torch.Tensor:
    return torch.empty(tensor.shape, dtype=tensor.dtype, device="cpu")


@custom_op("ao::reload", mutates_args=())
def reload(
    tensor: torch.Tensor,
    device: torch.device,
    original_size: list[int] | None = None,
    original_stride: list[int] | None = None,
    prefetch_dependency: torch.Tensor | None = None,
) -> torch.Tensor:
    """Async reload a CPU tensor to GPU on the dedicated transfer stream.

    The GPU tensor is allocated on the compute stream, then populated on the
    transfer stream. The compute stream waits on the recorded event before first
    use.

    ``original_size`` and ``original_stride`` restore the GPU tensor's
    original layout (which may be non-contiguous, e.g. from transpose).
    When None, the tensor's own size/stride are used.

    ``prefetch_dependency`` exists to stagger this reload behind a specific
    point in the graph instead of racing ahead of it on the shared transfer
    stream.
    """
    size = original_size if original_size is not None else list(tensor.shape)
    stride = original_stride if original_stride is not None else list(tensor.stride())
    transfer_stream = _get_or_create_transfer_stream(device)
    current_stream = torch.accelerator.current_stream(device)

    result = torch.empty_strided(size, stride, dtype=tensor.dtype, device=device)
    result.record_stream(transfer_stream)
    # The destination allocation is owned by the current stream. Make the copy
    # stream wait for that stream before writing into the destination storage.
    # REBASE NOTE: this wait was unconditional in the PR's final commit (a
    # cross-stream allocator-safety fix) but conditional on prefetch_dependency
    # in an earlier commit ("fix bwd staggering"), which meant to skip it when
    # no staggering is needed to preserve full async overlap. Kept unconditional
    # here since it looks like a correctness fix, but this tension is unresolved
    # and needs real review against the PR author's intent -- not verified.
    transfer_stream.wait_stream(current_stream)
    torch.accelerator.set_stream(transfer_stream)
    completion_event = _register_wait(result, device)
    result.copy_(tensor, non_blocking=True)
    transfer_stream.record_event(completion_event)
    torch.accelerator.set_stream(current_stream)

    return result


@reload.register_fake
def _(
    tensor: torch.Tensor,
    device: torch.device,
    original_size: list[int] | None = None,
    original_stride: list[int] | None = None,
    prefetch_dependency: torch.Tensor | None = None,
) -> torch.Tensor:
    size = original_size if original_size is not None else list(tensor.shape)
    stride = original_stride if original_stride is not None else list(tensor.stride())
    return torch.empty_strided(size, stride, dtype=tensor.dtype, device=device)


# ao::wait_tensor is defined via torch.library rather than custom_op because it needs a
# hand-written schema.
#
# The schema is deliberately NON-aliasing, matching _c10d_functional::wait_tensor
# ("wait_tensor(Tensor tensor) -> Tensor", Functional.cpp:753), which this op is modelled
# on and which likewise just returns its input. An earlier version annotated it as
# "Tensor(a) tensor ... -> Tensor(a)". That is rejected outright by functionalization the
# moment anything re-traces a graph containing it:
#
#   RuntimeError: Found a custom (non-ATen) operator whose output has alias annotations:
#   ao::wait_tensor(Tensor(a) tensor, ...) -> Tensor(a). We only support functionalizing
#   operators whose outputs do not have alias annotations
#
# which is what blocks compiled autograd, and therefore blocks
# optimize_ddp="python_reducer" -- the only DDP mode that does not split the forward into
# per-bucket subgraphs. Inductor already knows this op returns its input (see the
# wait_tensor handling in _inductor/lowering.py) and has_side_effect below keeps it from
# being DCE'd, so the annotation was not what kept the aliasing correct.
#
# Uses CompositeExplicitAutograd (single impl for all devices) because the
# offload case has mixed-device args: ``tensor`` is CPU (the offload result)
# while ``keepalive`` is CUDA (the source GPU tensor). A single impl avoids
# relying on device-priority dispatch ordering.
#
# Synchronization details (completion event, device) are looked up from
# ``_wait_registry`` keyed on ``tensor.data_ptr()``.
#
# ``keepalive`` is the source tensor of the async transfer. It creates a
# graph dependency that extends the source tensor's lifetime until the
# compute stream has waited on the transfer completion event:
#   - Offload (D2H): keepalive is the GPU tensor.
#   - Reload (H2D): keepalive is the CPU tensor.
#
# ``last_use_of_storage`` is an optional tensor whose storage is shared with
# other live tensors (views/aliases). Passing it here tells the scheduler
# that this wait_tensor call is the last consumer of that storage, creating
# a data dependency edge that prevents the storage from being freed or
# reused before the async transfer completes. This is needed when the
# storage is not otherwise kept alive by a direct data-flow edge in the
# graph -- without it, a compiler pass could schedule a storage-freeing op
# before the transfer finishes.
_lib = torch.library.Library("ao", "DEF")
_lib.define(
    "wait_tensor(Tensor tensor, Tensor? keepalive=None, Tensor? last_use_of_storage=None) -> Tensor"
)


@torch.library.impl("ao::wait_tensor", "CompositeExplicitAutograd")
def _ao_wait_tensor(
    tensor: torch.Tensor,
    keepalive: torch.Tensor | None = None,
    last_use_of_storage: torch.Tensor | None = None,
) -> torch.Tensor:
    completion_event, device = _pop_wait(tensor)
    current_stream = torch.accelerator.current_stream(device)

    current_stream.wait_event(completion_event)
    if keepalive is not None:
        if keepalive.is_pinned():
            # Return CPU pinned buffer to pool for reuse
            _pool_free(keepalive.view(-1))
        else:
            storage = keepalive.untyped_storage()
            if storage.size() > 0:
                storage.resize_(0)
    return tensor


@torch.library.register_fake("ao::wait_tensor")
def _ao_wait_tensor_fake(
    tensor: torch.Tensor,
    keepalive: torch.Tensor | None = None,
    last_use_of_storage: torch.Tensor | None = None,
) -> torch.Tensor:
    return tensor


has_side_effect(torch.ops.ao.offload.default)
has_side_effect(torch.ops.ao.reload.default)
has_side_effect(torch.ops.ao.wait_tensor.default)


def wait_tensor(
    tensor: torch.Tensor,
    keepalive: torch.Tensor | None = None,
    last_use_of_storage: torch.Tensor | None = None,
) -> torch.Tensor:
    """Callable wrapper so ``wait_tensor`` can be imported by name for op registration."""
    return torch.ops.ao.wait_tensor.default(tensor, keepalive, last_use_of_storage)
