"""Activation offloading for memory optimization during compilation.

This module provides functionality to offload activations to CPU during the forward
pass and reload them during the backward pass, reducing GPU memory usage. It can be
applied to graphs produced by both AOT Autograd partitioners and make_fx-based tracing.
"""

import logging
import operator

import torch
import torch.fx as fx
from torch._functorch._activation_offloading.offload_ops import (  # noqa: F401 -- registers ao::offload, ao::reload, ao::wait_tensor ops
    offload,
    reload,
    wait_tensor,
)
from torch._inductor.fx_passes.control_dependencies import (
    add_order_only_dependency,
    apply_order_only_dependencies,
)
from torch._subclasses.fake_tensor import extract_tensor_metadata
from torch.utils._ordered_set import OrderedSet
from torch.utils.checkpoint import CheckpointPolicy

from .. import config
from ..partitioners import get_default_op_list, OpTypes


log: logging.Logger = logging.getLogger(__name__)


# Node name prefixes for offload/reload operations
# NOTE: right now we are using these prefixes as identifiers for offload/reload
CPU_OFFLOAD_PREFIX = "cpu_offload_"
GPU_RELOAD_PREFIX = "gpu_reload_"
FORWARD_OFFLOAD_WAIT_DISTANCE = 4


_LIFETIME_TRANSPARENT_TARGETS = (
    torch.ops.aten._unsafe_view.default,
    torch.ops.aten.unbind.int,
    torch.ops.aten.split.Tensor,
    torch.ops.aten.split_with_sizes.default,
    operator.getitem,
)


def _find_all_effective_users(node: fx.Node, op_types: OpTypes) -> OrderedSet[fx.Node]:
    """Find all effective users of a node, where view-like ops extend the lifetime
    of the original node. Views and multi-output split-like ops (unbind/split) are
    transparent: we recurse through them so the "last user" we pick is always a
    real consumer that produces a single Tensor, never a list-producing node."""
    effective_users: OrderedSet[fx.Node] = OrderedSet()
    for user in node.users:
        if user.op == "output":
            continue
        is_transparent = (
            op_types.is_view(user) or user.target in _LIFETIME_TRANSPARENT_TARGETS
        )
        if not is_transparent:
            effective_users.add(user)
        else:
            effective_users.update(_find_all_effective_users(user, op_types))
    return effective_users


def offload_activation_fw(graph: fx.Graph) -> None:
    """
    Insert CPU offload operations in the forward pass graph.

    Offload operations are placed after the last effective use of each tensor marked
    for offloading. This ensures the tensor is no longer needed on the GPU before
    transferring it to CPU memory.

    NOTE: An alternative approach would offload tensors immediately after generation
    to maximize compute-communication overlap. However, this requires additional
    synchronization to ensure tensor deletion (which occurs on the default stream)
    waits for the asynchronous offload operation to complete. This would necessitate
    more complex tracking to separate operation scheduling from memory cleanup.

    Args:
        graph: The forward graph to modify
    """

    op_types: OpTypes = get_default_op_list()

    output_node: fx.Node = graph.find_nodes(op="output")[0]
    # pyrefly: ignore [bad-assignment]
    fwd_outputs: tuple[fx.Node, ...] = output_node.args[
        0
    ]  # pyrefly: ignore [bad-assignment]
    node_to_offload: dict[fx.Node, fx.Node] = dict()
    node_to_index: dict[fx.Node, int] = {
        node: idx for idx, node in enumerate(graph.nodes)
    }

    for node in fwd_outputs:
        if node.meta.get("saved_for_offloading", False) is False:
            continue

        # Find insertion point, which is the last use
        if all_effective_users := _find_all_effective_users(node, op_types):
            last_user = max(all_effective_users, key=lambda n: node_to_index[n])
        else:
            last_user: fx.Node = node

        # Insert the CPU offload operation after the last user
        with graph.inserting_after(last_user):
            cpu_node: fx.Node = graph.call_function(
                torch.ops.prims.device_put.default,
                args=(node, torch.device("cpu")),
                kwargs={"non_blocking": True},
                name=CPU_OFFLOAD_PREFIX + str(node.name),
            )
            cpu_node.meta["val"] = node.meta["val"].to(torch.device("cpu"))
            cpu_node.meta["tensor_meta"] = extract_tensor_metadata(cpu_node.meta["val"])

        node_to_offload[node] = cpu_node

    # Update the return node args
    output_node.update_arg(
        0, tuple(node_to_offload.get(node, node) for node in fwd_outputs)
    )


def reload_activation_bw(graph: fx.Graph) -> None:
    """
    Insert GPU reload operations in the backward pass graph.

    Reload operations are placed before the first use of each offloaded tensor,
    transferring it from CPU back to GPU memory before it's needed for computation.

    Args:
        graph: The backward graph to modify
    """

    node_to_index: dict[fx.Node, int] = {
        node: idx for idx, node in enumerate(graph.nodes)
    }
    output_node: fx.Node = graph.find_nodes(op="output")[0]

    for node in graph.find_nodes(op="placeholder"):
        if node.meta.get("saved_for_offloading", False) is False:
            continue

        # Find insertion point, which is the first use or output node if no users
        # The later should not happen, but inserting before output node is safe
        insert_point: fx.Node = (
            min(node.users.keys(), key=lambda n: node_to_index[n])
            if node.users
            else output_node
        )

        # Insert the GPU reload operation before the first user
        original_device: torch.Device = node.meta["original_device"]
        with graph.inserting_before(insert_point):
            gpu_node: fx.Node = graph.call_function(
                torch.ops.prims.device_put.default,
                args=(node, original_device),
                kwargs={"non_blocking": True},
                name=str(node.name).replace(CPU_OFFLOAD_PREFIX, GPU_RELOAD_PREFIX),
            )
            gpu_node.meta["val"] = node.meta["val"].to(original_device)
            gpu_node.meta["tensor_meta"] = extract_tensor_metadata(gpu_node.meta["val"])

        # Replace all uses of the CPU tensor with the GPU tensor
        for user in list(node.users.keys()):
            if user != gpu_node:
                user.replace_input_with(node, gpu_node)


def offload_activation_fw_async(graph: fx.Graph) -> None:
    """Insert async CPU offload operations in the forward pass graph.

    Places the offload (D2H copy) after the last effective consumer of the
    activation so the transfer overlaps with subsequent compute. The wait_tensor
    is later sunk to the end of the graph by activation_offload_sink_wait_async.

    Uses ao.offload + ao.wait_tensor ops which encapsulate stream management
    internally, producing a clean 2-node IR per offloaded tensor.
    """

    op_types: OpTypes = get_default_op_list()

    output_node: fx.Node = graph.find_nodes(op="output")[0]
    # pyrefly: ignore [bad-assignment]
    fwd_outputs: tuple[fx.Node, ...] = output_node.args[
        0
    ]  # pyrefly: ignore [bad-assignment]
    node_to_offload: dict[fx.Node, fx.Node] = dict()
    node_to_index: dict[fx.Node, int] = {
        node: idx for idx, node in enumerate(graph.nodes)
    }

    if not any(n.meta.get("saved_for_offloading", False) for n in fwd_outputs):
        return

    for node in fwd_outputs:
        if node.meta.get("saved_for_offloading", False) is False:
            continue

        if all_effective_users := _find_all_effective_users(node, op_types):
            last_user = max(all_effective_users, key=lambda n: node_to_index[n])
        else:
            last_user: fx.Node = node

        # Where the *wait* may first be placed: one hop past the last consumer, so
        # `last_use_of_storage=last_user` below is a backward-looking edge and the
        # graph stays topologically valid. activation_offload_sink_wait_async sinks
        # it further from here.
        if downstream := _find_all_effective_users(last_user, op_types):
            wait_after = max(downstream, key=lambda n: node_to_index[n])
        else:
            wait_after = last_user

        # Submit the D2H immediately after the producer, NOT after the last consumer.
        # `ao.offload` opens with transfer_stream.wait_stream(current_stream), which on
        # an in-order compute stream waits for whatever is at the stream's tail when the
        # op runs -- so the op's graph position *is* the copy's start time. Placed past
        # the last consumer, the copy could not begin until all of the tensor's readers
        # had finished; placed at the producer it begins as soon as the value exists and
        # overlaps every one of those readers. That window is free: the tensor is
        # resident for its whole live range regardless, so copying inside it costs no
        # extra memory and does not consume the residency budget the wait is charged to.
        # Measured on a 12-block model at seq 131072: the 576 MiB QKV activation is
        # produced ~2.5-3.6 ms before its last reader (mostly flash attention), against a
        # 3.61 ms D2H -- i.e. most of the copy fits in the free window, where previously
        # none of it did and 2.75 ms of every one was an exposed stall.
        #
        # The old placement was justified by allocator reuse: pushing past the last
        # consumer meant the next op's output allocation would not have to sync on the
        # D2H stream. That still holds -- record_stream marks the source block for the
        # transfer stream either way, and the compiler still frees it after the last
        # consumer -- except the copy now finishes earlier, so any such deferral is
        # shorter, not longer.
        with graph.inserting_after(node):
            offload_node: fx.Node = graph.call_function(
                torch.ops.ao.offload.default,
                args=(node,),
                name=f"async_{CPU_OFFLOAD_PREFIX}{node.name}",
            )
            offload_node.meta["val"] = node.meta["val"].to(torch.device("cpu"))
            offload_node.meta["tensor_meta"] = extract_tensor_metadata(
                offload_node.meta["val"]
            )
        # Keep the source storage live until the sunk wait runs. record_stream
        # protects allocator reuse, but Inductor can also reuse planned buffers
        # within the compiled graph; this edge prevents an async D2H from
        # reading a buffer after later forward compute has overwritten it.
        with graph.inserting_after(wait_after):
            # last_use_of_storage=last_user, the real last effective consumer already
            # computed above to pick the insertion point -- not `node` itself, which is
            # already an implicit dependency via offload_node and so imposed no ordering
            # constraint at all, leaving the scheduler free to hoist this wait (and its
            # storage-freeing side effect) above node's actual last reader.
            wait_node: fx.Node = graph.call_function(
                torch.ops.ao.wait_tensor.default,
                args=(offload_node, None, last_user),
                name=CPU_OFFLOAD_PREFIX + str(node.name),
            )
            wait_node.meta["val"] = offload_node.meta["val"]
            wait_node.meta["tensor_meta"] = offload_node.meta["tensor_meta"]

        node_to_offload[node] = wait_node

    output_node.update_arg(
        0, tuple(node_to_offload.get(node, node) for node in fwd_outputs)
    )


def reload_activation_bw_async(graph: fx.Graph) -> None:
    """Insert async GPU reload operations in the backward pass graph.

    Uses ao.reload + ao.wait_tensor ops which encapsulate stream management internally,
    producing a clean 2-node IR per reloaded tensor.
    """

    node_to_index: dict[fx.Node, int] = {
        node: idx for idx, node in enumerate(graph.nodes)
    }

    nodes_to_reload = [
        n
        for n in graph.find_nodes(op="placeholder")
        if n.meta.get("saved_for_offloading", False)
    ]
    if not nodes_to_reload:
        return

    for node in nodes_to_reload:
        if not node.users:
            raise RuntimeError(
                f"Offloaded tensor {node.name} has no users in the backward graph"
            )
        insert_point: fx.Node = min(node.users.keys(), key=lambda n: node_to_index[n])

        original_device: torch.device = node.meta["original_device"]
        original_size: tuple[int, ...] = node.meta["original_size"]
        original_stride: tuple[int, ...] = node.meta["original_stride"]
        with graph.inserting_before(insert_point):
            reload_node: fx.Node = graph.call_function(
                torch.ops.ao.reload.default,
                args=(
                    node,
                    original_device,
                    list(original_size),
                    list(original_stride),
                ),
                name=f"async_{str(node.name).replace(CPU_OFFLOAD_PREFIX, GPU_RELOAD_PREFIX)}",
            )
            reload_node.meta["val"] = torch.empty_strided(
                original_size,
                original_stride,
                dtype=node.meta["val"].dtype,
                device=original_device,
            )
            reload_node.meta["tensor_meta"] = extract_tensor_metadata(
                reload_node.meta["val"]
            )
            wait_node: fx.Node = graph.call_function(
                torch.ops.ao.wait_tensor.default,
                args=(reload_node, node),
                name=str(node.name).replace(CPU_OFFLOAD_PREFIX, GPU_RELOAD_PREFIX),
            )
            wait_node.meta["val"] = reload_node.meta["val"]
            wait_node.meta["tensor_meta"] = reload_node.meta["tensor_meta"]

        for user in list(node.users.keys()):
            if user != reload_node and user != wait_node:
                user.replace_input_with(node, wait_node)


def can_offload(
    node: fx.Node,
    fwd_outputs: OrderedSet[fx.Node],
    model_outputs: OrderedSet[fx.Node],
    static_lifetime_input_nodes: OrderedSet[fx.Node],
) -> tuple[bool, str | None]:
    """
    Determine if a node can be offloaded to CPU.

    Args:
        node: The node to check
        fwd_outputs: Forward module outputs, including model outputs and activations
        model_outputs: Model outputs

    NOTE: Additional context for the logic behind these offloading checks:

    * fwd_outputs: Only saved intermediate tensors should be offloaded.

    * model_outputs / static_lifetime_input_nodes: Tensors that may be accessed outside
      the compiled region (e.g., model outputs, static inputs) cannot be offloaded as
      they must remain accessible beyond the scope of the compiled graph.

    * views / getitems: Offloading such nodes can lead to segmentation faults.

    * contiguous: Offloading non-contiguous tensors causes CPU-side stride changes
      during both forward and backward passes when using the Inductor backend. While
      these stride changes cancel each other out, they introduce significant compute
      overhead. This is due to the contiguity check in ir.py (see link below).
      TODO: This restriction could potentially be bypassed in the future.
      Reference: https://github.com/pytorch/pytorch/blob/44ac69388a4a5eb463dbd2a13f00d1e3b924566c/torch/_inductor/ir.py#L3214

    Additional criteria to consider for offloading optimization:

    * Tensor size: Small tensors may not fully utilize available bandwidth, reducing the
      efficiency gains from offloading.

    * Position in forward/backward graph: Activations generated near the end of the forward
      pass are typically consumed near the beginning of the backward pass. Offloading such
      tensors may be counterproductive since they are quickly reloaded, not having sufficient
      time to overlap the transfer with computation.
    """

    log.debug(f"Checking node {node.name} for offloading...")  # noqa: G004

    op_types: OpTypes = get_default_op_list()

    if node not in fwd_outputs:
        reason = "can only offload nodes in forward module outputs"
        log.debug("\tSkipped! %s", reason)
        return False, reason
    if node in model_outputs:
        reason = "cannot offload model outputs"
        log.debug("\tSkipped! %s", reason)
        return False, reason
    if node in static_lifetime_input_nodes:
        reason = "cannot offload static input nodes"
        log.debug("\tSkipped! %s", reason)
        return False, reason
    if op_types.is_view(node) and not node.meta.get(
        "allow_activation_offload_view", False
    ):
        reason = "cannot offload views"
        log.debug("\tSkipped! %s", reason)
        return False, reason
    if node.target == operator.getitem:
        # A getitem unpacking a multi-output op is not inherently a storage-aliasing view.
        # torch.library.custom_op cannot express aliasing by construction, so such an op's
        # outputs are independently allocated tensors, unlike getitem on aten.split/unbind
        # whose outputs really do alias the input. Use the parent's schema rather than
        # hardcoding op knowledge: returns[i].alias_info is None iff output i is alias-free.
        parent, index = node.args[0], node.args[1]
        schema = getattr(getattr(parent, "target", None), "_schema", None)
        alias_info = None
        if schema is not None and isinstance(index, int) and index < len(schema.returns):
            alias_info = schema.returns[index].alias_info
        if schema is None or alias_info is not None:
            reason = "cannot offload getitems"
            log.debug("\tSkipped! %s", reason)
            return False, reason
    if hasattr(node, "meta") and "val" in node.meta:
        val = node.meta["val"]
        if not isinstance(val, torch.Tensor):
            reason = "cannot offload non-Tensor values"
            log.debug("\tSkipped! %s", reason)
            return False, reason
        if not val.is_contiguous():
            reason = "cannot offload non-contiguous tensors"
            log.debug("\tSkipped! %s", reason)
            return False, reason

    log.debug("\tGood!")
    return True, None


def choose_offload_sets(
    fwd_module: fx.GraphModule,
    num_fwd_outputs: int,
    static_lifetime_input_nodes: OrderedSet[fx.Node],
) -> bool:
    """
    Decide which nodes will be offloaded based on the marked nodes and feasibility.
    Marks nodes with "saved_for_offloading" if they should and can be offloaded.

    Args:
        fwd_module: Forward graph module
        bwd_module: Backward graph module
        num_fwd_outputs: Number of forward outputs

    Returns:
        bool: Whether activation offloading should be performed
    """

    fwd_outputs: OrderedSet[fx.Node] = OrderedSet(
        fwd_module.graph.find_nodes(op="output")[0].args[0]
    )
    model_outputs: OrderedSet[fx.Node] = OrderedSet(
        fwd_module.graph.find_nodes(op="output")[0].args[0][:num_fwd_outputs]
    )

    should_perform_offloading = False
    for node in fwd_module.graph.nodes:
        if not node.meta.get("should_offload", False):
            continue
        offloadable, reason = can_offload(
            node, fwd_outputs, model_outputs, static_lifetime_input_nodes
        )
        if offloadable:
            node.meta["saved_for_offloading"] = True
            should_perform_offloading = True
        elif node.meta.get("recompute") == CheckpointPolicy.MUST_CPU_OFFLOAD:
            raise RuntimeError(
                f"CheckpointPolicy.MUST_CPU_OFFLOAD cannot be honored for "
                f"{node.name}: {reason}."
            )

    return should_perform_offloading


def offload_chosen_sets(
    fwd_module: fx.GraphModule,
    bwd_module: fx.GraphModule,
) -> None:
    """
    Add offload and reload nodes to the forward and backward graphs.
    This function adds device_put operations without any stream handling.

    Args:
        fwd_module: Forward module graph
        bwd_module: Backward module graph
    """

    # Add offload nodes in forward graph
    offload_activation_fw(fwd_module.graph)

    # Update backward graph inputs to be offloaded tensors
    bwd_inputs: dict[str, fx.Node] = {
        node.name: node for node in bwd_module.graph.find_nodes(op="placeholder")
    }
    for fwd_node in fwd_module.graph.find_nodes(op="output")[0].args[0]:
        if CPU_OFFLOAD_PREFIX not in fwd_node.name:
            continue

        bwd_node: fx.Node = bwd_inputs[fwd_node.name.replace(CPU_OFFLOAD_PREFIX, "")]
        with bwd_module.graph.inserting_after(bwd_node):
            bwd_offload_node: fx.Node = bwd_module.graph.placeholder(name=fwd_node.name)

        bwd_offload_node.meta.update(fwd_node.meta)
        bwd_offload_node.meta["saved_for_offloading"] = True
        bwd_offload_node.meta["original_device"] = bwd_node.meta["val"].device
        bwd_offload_node.meta["original_size"] = tuple(bwd_node.meta["val"].size())
        bwd_offload_node.meta["original_stride"] = tuple(bwd_node.meta["val"].stride())
        bwd_node.replace_all_uses_with(bwd_offload_node)
        bwd_module.graph.erase_node(bwd_node)

    # Add reload nodes in backward graph
    reload_activation_bw(bwd_module.graph)


def offload_chosen_sets_async(
    fwd_module: fx.GraphModule,
    bwd_module: fx.GraphModule,
) -> None:
    """
    Add async offload and reload nodes using ao ops.

    Uses ao.offload/ao.reload + ao.wait_tensor which encapsulate stream management,
    instead of device_put + explicit stream operations. Can be applied to
    partitioned forward/backward graphs or to a joint graph produced by make_fx.
    """

    offload_activation_fw_async(fwd_module.graph)

    # Replace backward graph placeholders with their offloaded (CPU) counterparts.
    # For each offloaded forward output, find the matching backward input and swap
    # it with a new placeholder carrying the CPU tensor's metadata, then mark it
    # for reloading.
    bwd_inputs: dict[str, fx.Node] = {
        node.name: node for node in bwd_module.graph.find_nodes(op="placeholder")
    }
    for fwd_node in fwd_module.graph.find_nodes(op="output")[0].args[0]:
        if CPU_OFFLOAD_PREFIX not in fwd_node.name:
            continue

        bwd_node: fx.Node = bwd_inputs[fwd_node.name.replace(CPU_OFFLOAD_PREFIX, "")]
        with bwd_module.graph.inserting_after(bwd_node):
            bwd_offload_node: fx.Node = bwd_module.graph.placeholder(name=fwd_node.name)

        bwd_offload_node.meta.update(fwd_node.meta)
        bwd_offload_node.meta["saved_for_offloading"] = True
        bwd_offload_node.meta["original_device"] = bwd_node.meta["val"].device
        bwd_offload_node.meta["original_size"] = tuple(bwd_node.meta["val"].size())
        bwd_offload_node.meta["original_stride"] = tuple(bwd_node.meta["val"].stride())
        bwd_node.replace_all_uses_with(bwd_offload_node)
        bwd_module.graph.erase_node(bwd_node)

    reload_activation_bw_async(bwd_module.graph)


def find_last_compute_node(graph: fx.Graph) -> fx.Node | None:
    """Walk backward through graph nodes to find the last compute node producing a Tensor."""
    for node in reversed(graph.nodes):
        if node.op in ("placeholder", "output"):
            continue
        if node.op == "call_function" and node.target in (
            torch.ops.ao.offload.default,
            torch.ops.ao.reload.default,
            torch.ops.ao.wait_tensor.default,
        ):
            continue
        val = node.meta.get("val")
        if val is not None:
            if isinstance(val, torch.Tensor):
                return node
            if isinstance(val, (list, tuple)) and any(
                isinstance(x, torch.Tensor) for x in val
            ):
                return node
    return None


def _place_wait(
    graph: fx.Graph,
    wait_node: fx.Node,
    anchor: fx.Node | None,
    output_node: fx.Node,
) -> fx.Node:
    """Move ``wait_node`` to just after ``anchor``, clamped to its own latest input.

    Returns the node the wait now follows, so a caller retiring several waits against the same
    anchor can chain them and keep their relative order.

    Positions are read from the live graph on every call rather than from a map built once.
    Each placement moves a node, so a cached index map goes stale immediately -- and a stale
    comparison here does not fail loudly, it silently emits a wait above its own
    ``last_use_of_storage`` and the graph only blows up later in _validate_topological_order.
    The map is a few thousand entries and this runs once per offloaded tensor.
    """
    idx = {n: i for i, n in enumerate(graph.nodes)}
    latest_dep = max(wait_node.all_input_nodes, key=lambda n: idx[n])
    if anchor is None or anchor not in idx or idx[anchor] < idx[latest_dep]:
        anchor = latest_dep
    add_order_only_dependency(wait_node, anchor)
    anchor.append(wait_node)
    return wait_node


def _sink_waits_by_byte_budget(
    graph: fx.Graph,
    wait_nodes: list[fx.Node],
    last_compute: fx.Node | None,
    output_node: fx.Node,
) -> None:
    """Sink each forward wait as far as ``activation_offload_resident_bytes`` allows.

    Walks the offloads in graph order keeping a FIFO of in-flight ones. Before admitting
    offload *i*, waits are emitted for the oldest in-flight offloads until ``i`` fits in the
    budget; each retired wait is anchored on ``i``, i.e. "retire the oldest as the newest is
    submitted". Whatever is still in flight at the end sinks to the last compute node.

    FIFO is not a choice so much as a consequence: every transfer shares one stream, so
    completions arrive in issue order and there is nothing to gain from retiring out of order.

    The budget is a target, not a guarantee. A wait can never precede its own
    ``last_use_of_storage``, so a single tensor larger than the budget, or a burst of offloads
    whose consumers all sit past the eviction point, will exceed it; ``_place_wait`` clamps and
    the budget is momentarily overshot rather than the graph being made invalid.
    """
    from ..partitioners import _size_of

    budget = config.activation_offload_resident_bytes
    offload_to_wait: dict[fx.Node, fx.Node] = {}
    for wait_node in wait_nodes:
        offload_node = wait_node.args[0]
        if not isinstance(offload_node, fx.Node):
            raise RuntimeError(
                f"Expected ao.wait_tensor input to be an FX node, got {offload_node!r}"
            )
        offload_to_wait[offload_node] = wait_node

    pending: list[tuple[fx.Node, int]] = []  # (wait_node, bytes), oldest first
    resident = 0
    for node in list(graph.nodes):
        wait_node = offload_to_wait.get(node)
        if wait_node is None:
            continue
        nbytes = _size_of(node)
        cursor: fx.Node | None = node
        while pending and resident + nbytes > budget:
            retired, retired_bytes = pending.pop(0)
            cursor = _place_wait(graph, retired, cursor, output_node)
            resident -= retired_bytes
        pending.append((wait_node, nbytes))
        resident += nbytes

    cursor = last_compute
    for retired, _ in pending:
        cursor = _place_wait(graph, retired, cursor, output_node)


def activation_offload_sink_wait_async(fwd_module: fx.GraphModule) -> None:
    """Pipeline ao.wait_tensor operations for offload completion.

    Each wait is moved after a few later offloads have been submitted, giving
    the D2H copy overlap while keeping the source storage live only until its
    transfer completion is observed. The final waits fall back to the last
    forward compute node.
    """
    graph: fx.Graph = fwd_module.graph
    output_node: fx.Node = graph.find_nodes(op="output")[0]

    wait_nodes_to_sink: list[fx.Node] = [
        node
        for node in graph.nodes
        if node.op == "call_function"
        and node.target == torch.ops.ao.wait_tensor.default
        and isinstance(node.args[0], fx.Node)
        and node.args[0].op == "call_function"
        and node.args[0].target == torch.ops.ao.offload.default
    ]

    last_compute = find_last_compute_node(graph)
    node_to_idx = {node: idx for idx, node in enumerate(graph.nodes)}

    if config.activation_offload_resident_bytes > 0:
        _sink_waits_by_byte_budget(graph, wait_nodes_to_sink, last_compute, output_node)
        apply_order_only_dependencies(graph)
        return

    for i, wait_node in enumerate(wait_nodes_to_sink):
        offload_node = wait_node.args[0]
        if not isinstance(offload_node, fx.Node):
            raise RuntimeError(
                f"Expected ao.wait_tensor input to be an FX node, got {offload_node!r}"
            )
        target_idx = i + FORWARD_OFFLOAD_WAIT_DISTANCE
        if target_idx < len(wait_nodes_to_sink):
            anchor_offload_node = wait_nodes_to_sink[target_idx].args[0]
            if not isinstance(anchor_offload_node, fx.Node):
                raise RuntimeError(
                    "Expected pipelined ao.wait_tensor input to be an FX node, "
                    f"got {anchor_offload_node!r}"
                )
            wait_anchor = anchor_offload_node
        else:
            wait_anchor = last_compute
        # The anchor must not sit before any of the wait's own inputs. Its inputs are
        # the offload node and `last_use_of_storage` (the tensor's last real consumer),
        # and since ao.offload now sits at the producer rather than past that consumer,
        # offload_{i+DISTANCE} can easily land *before* wait_i's last_use_of_storage --
        # appending the wait there would place it above one of its own arguments and
        # produce a non-topological graph. Clamp to the latest input instead. Indices
        # stay valid because only wait nodes move, and no wait is ever an anchor.
        latest_dep = max(wait_node.all_input_nodes, key=lambda n: node_to_idx[n])
        if wait_anchor is None or node_to_idx[wait_anchor] < node_to_idx[latest_dep]:
            wait_anchor = latest_dep

        if wait_anchor is not None:
            add_order_only_dependency(wait_node, wait_anchor)
            wait_anchor.append(wait_node)
        else:
            output_node.prepend(wait_node)

    apply_order_only_dependencies(graph)


def _is_view_like(node: fx.Node) -> bool:
    return node.target in _LIFETIME_TRANSPARENT_TARGETS or any(
        s in str(node.target) for s in ("view", "reshape", "permute", "transpose")
    )


def _find_first_compute_user(wait_node: fx.Node) -> fx.Node:
    """First non-view call_function downstream of ``wait_node`` (breadth-first)."""
    queue = [wait_node]
    visited: set[fx.Node] = set()
    while queue:
        curr = queue.pop(0)
        if curr in visited:
            continue
        visited.add(curr)
        if (
            curr is not wait_node
            and curr.op == "call_function"
            and not _is_view_like(curr)
        ):
            return curr
        queue.extend(curr.users)
    return wait_node


def _is_real_compute_node(node: fx.Node) -> bool:
    if node.op != "call_function":
        return False
    if node.target in (
        torch.ops.ao.offload.default,
        torch.ops.ao.reload.default,
        torch.ops.ao.wait_tensor.default,
    ):
        return False
    return not _is_view_like(node)


def _find_compute_before(
    node: fx.Node, nodes_list: list[fx.Node], node_to_idx: dict[fx.Node, int]
) -> fx.Node | None:
    node_idx = node_to_idx.get(node)
    if node_idx is None:
        return None
    for idx in range(node_idx - 1, -1, -1):
        prev = nodes_list[idx]
        if _is_real_compute_node(prev):
            return prev
    return None


def activation_reload_prefetch_async(bwd_module: fx.GraphModule) -> None:
    """
    Prefetch backward reload operations using a fixed one-step pipeline.
    Each reload is submitted after the previous offloaded activation reaches
    its wait point, which staggers H2D copies through backward compute.
    """
    graph: fx.Graph = bwd_module.graph
    nodes_list: list[fx.Node] = list(graph.nodes)
    node_to_idx = {node: idx for idx, node in enumerate(nodes_list)}

    # Identify reload + wait pairs
    pairs: list[tuple[fx.Node, fx.Node]] = []
    for node in graph.nodes:
        if not (
            node.op == "call_function" and node.target == torch.ops.ao.reload.default
        ):
            continue
        wait_node = next(
            (u for u in node.users if u.target == torch.ops.ao.wait_tensor.default),
            None,
        )
        if wait_node is None:
            continue
        pairs.append((node, wait_node))

    if not pairs:
        return

    # Sort pairs chronologically based on their wait_node's index in the graph
    pairs.sort(key=lambda p: node_to_idx[p[1]])

    # How far ahead of its consumer each reload is submitted.
    #
    # With activation_offload_resident_bytes set, the lookahead is per-reload: reload *i* is
    # hoisted to just after wait *i-k*, where k is the largest lookahead whose reloaded-but-not-
    # yet-consumed bytes still fit the budget. That makes the depth follow tensor size -- a
    # 576 MiB reload gets a shallower lookahead than a handful of 1.5 MiB ones -- instead of
    # being a fixed count that ignores it.
    #
    # Otherwise: one pair ahead. Note this is one *pair*, not one layer as the original comment
    # claimed: a block here emits ~13 reload/wait pairs, so W=1 is about 8% of a layer, which is
    # why the 576 MiB H2D only got ~0.48 ms of cover against a 1.44 ms copy.
    from ..partitioners import _size_of

    budget = config.activation_offload_resident_bytes
    W = 1

    def lookahead_for(i: int) -> int:
        """Largest k <= i such that reloads i-k+1..i fit in the residency budget."""
        if budget <= 0:
            return W
        total = 0
        k = 0
        for j in range(i, -1, -1):
            total += _size_of(pairs[j][0])
            if total > budget:
                break
            k = i - j + 1
        return max(1, min(k, i))

    # Place the reload nodes
    placeholders = [n for n in graph.nodes if n.op == "placeholder"]
    if not placeholders:
        return
    start_node = placeholders[-1]

    for i, (reload_node, wait_node) in enumerate(pairs):
        if i < W:
            # Place reload node right after the last placeholder (start of backward)
            start_node.append(reload_node)
            start_node = reload_node
        else:
            # Submit each reload right after the previous reload is consumed.
            # ao.reload then waits for the compute stream up to this point only,
            # so the H2D copy can overlap the next layer's backward compute.
            _, target_wait_node = pairs[i - lookahead_for(i)]
            target_wait_node.append(reload_node)

            # Order-only edges that keep a wait from being scheduled ahead of the compute it
            # is meant to hide behind. They only stagger H2D submissions for overlap and
            # never affect correctness, so any edge that cannot be expressed in a linear
            # graph is skipped rather than forced.
            #
            # Skipped entirely when compiled autograd is active. add_order_only_dependency
            # materializes a `control_deps` higher-order operator
            # (torch/_inductor/fx_passes/control_dependencies.py) and Dynamo cannot trace
            # that HOP:
            #
            #   Graph break ... unsupported HigherOrderOperator
            #   Explanation: Unable to create higher order operator variable for control_deps.
            #   Hint: This is likely to be a Dynamo bug. (gb0306)
            #
            # Nothing re-traces the forward, so the equivalent edges in
            # activation_offload_sink_wait_async are safe where they are. Compiled autograd
            # *does* re-trace the backward, and each control_deps node there splits the graph:
            # measured on a 12-block model at offload_layers=4 the backward fragmented into
            # ~10 graphs, the largest holding 150 of the 224 per-parameter allreduces (fused
            # to 7) and the other 74 scattered one per graph where DDP comm bucketing cannot
            # reach them; offload_layers=0 on the same run gave one graph, 224 allreduces,
            # 10 buckets.
            #
            # Deferring them to an Inductor post-grad pass also removes the graph breaks --
            # verified, and the HOP still reaches the scheduler -- but measured *worse* than
            # not adding them at all on the DDPOptimizer path (median 317.1k vs 336.4k
            # tok/s), while being neutral under compiled autograd (322.4k vs 324.9k). So the
            # edges are kept here, where they are worth about +1.6%, and simply skipped when
            # they would fragment the graph. The real fix is Dynamo support for control_deps.
            if config.activation_offload_backward_order_deps:
                cur_idx = {n: i for i, n in enumerate(graph.nodes)}

                def precedes(dep: fx.Node, of: fx.Node) -> bool:
                    # find_first_compute_user walks users breadth-first, so it can return a
                    # node positioned *after* wait_node (seen with offloaded getitems: a wait
                    # at index 3605 given a dependency on an aten.select.int at 3657).
                    di, oi = cur_idx.get(dep), cur_idx.get(of)
                    return di is not None and oi is not None and di < oi

                target_compute_node = _find_first_compute_user(target_wait_node)
                pre_consumer_compute_node = _find_compute_before(
                    _find_first_compute_user(wait_node), nodes_list, node_to_idx
                )
                if precedes(target_compute_node, wait_node):
                    add_order_only_dependency(wait_node, target_compute_node)
                if pre_consumer_compute_node is not None and precedes(
                    pre_consumer_compute_node, wait_node
                ):
                    add_order_only_dependency(wait_node, pre_consumer_compute_node)

            # Stagger transfer-stream submissions: ao.reload reads
            # prefetch_dependency only to wait for the current stream at this
            # graph point. Must be a single Tensor.
            #
            # ao.reload's schema is (tensor, device, original_size, original_stride,
            # prefetch_dependency) -- prefetch_dependency is the 5th positional arg
            # (index 4), not the 3rd. reload_node.args already holds 4 elements from
            # reload_activation_bw_async, so index 2 is original_size, not a free slot.
            args = list(reload_node.args)
            while len(args) < 5:
                args.append(None)
            args[4] = target_wait_node
            reload_node.args = tuple(args)

    apply_order_only_dependencies(graph)


def _validate_topological_order(graph: fx.Graph) -> None:
    seen: set[fx.Node] = set()
    for node in graph.nodes:
        missing = [dep for dep in node.all_input_nodes if dep not in seen]
        if missing:
            pos = {n: i for i, n in enumerate(graph.nodes)}
            detail = ", ".join(f"{d.name}@{pos.get(d)}({d.target})" for d in missing)
            raise RuntimeError(
                f"Activation offload rewrite produced non-topological node "
                f"{node.name}@{pos.get(node)}({node.target}); missing dependencies: "
                f"[{detail}]"
            )
        seen.add(node)


def _validate_transfer_wait_pairs(
    graph: fx.Graph,
    transfer_op,
    label: str,
) -> None:
    for node in graph.nodes:
        if node.op != "call_function" or node.target != transfer_op:
            continue
        waits = [
            user
            for user in node.users
            if user.op == "call_function"
            and user.target == torch.ops.ao.wait_tensor.default
            and user.args
            and user.args[0] is node
        ]
        if len(waits) != 1:
            raise RuntimeError(
                f"Expected exactly one ao.wait_tensor for ao.{label} "
                f"{node.name}, found {len(waits)}"
            )


def _validate_async_ao_graph(
    fwd_module: fx.GraphModule,
    bwd_module: fx.GraphModule,
) -> None:
    _validate_topological_order(fwd_module.graph)
    _validate_topological_order(bwd_module.graph)


def enable_activation_offloading(
    fwd_module: fx.GraphModule,
    bwd_module: fx.GraphModule,
    num_fwd_outputs: int,
    static_lifetime_input_nodes: OrderedSet[fx.Node],
    *,
    force_async: bool = False,
) -> None:
    """
    Main entry point for activation offloading.

    Args:
        fwd_module: Forward module graph
        bwd_module: Backward module graph
        num_fwd_outputs: Number of forward outputs
    """

    # Step 1: Decide which nodes to offload and mark them
    should_perform_offloading: bool = choose_offload_sets(
        fwd_module,
        num_fwd_outputs,
        static_lifetime_input_nodes,
    )
    if not should_perform_offloading:
        return

    # Step 2: Add offload and reload nodes to the graphs
    use_async = force_async or config.activation_offload_separate_stream
    sink_forward_waits = force_async or config.activation_offload_sink_wait

    if use_async:
        # Use async ao ops (2 nodes each: offload/reload + wait_tensor)
        offload_chosen_sets_async(fwd_module, bwd_module)
        _validate_transfer_wait_pairs(
            fwd_module.graph,
            torch.ops.ao.offload.default,
            "offload",
        )
        _validate_transfer_wait_pairs(
            bwd_module.graph,
            torch.ops.ao.reload.default,
            "reload",
        )
        if sink_forward_waits:
            activation_offload_sink_wait_async(fwd_module)
        # Bwd reload prefetch is mandatory under separate-stream offload.
        # Without it, the natural reload placement under sink_wait produces
        # wrong gradients (the reload-result lifetimes are too short, and
        # the wait registry can't sequence the H2D pile correctly).
        activation_reload_prefetch_async(bwd_module)
        _validate_async_ao_graph(fwd_module, bwd_module)
    else:
        # Use synchronous device_put (1 node each)
        offload_chosen_sets(fwd_module, bwd_module)

    fwd_module.graph.lint()
    bwd_module.graph.lint()
