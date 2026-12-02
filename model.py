"""HCGL-Mamba model.

Normal nodes use the Trend-Enhanced Road Graph, Intra-Cluster Functional Graph,
and Inter-Cluster Semantic Graph. Behavior-deviating nodes replace the functional
branch with the Steiner Subgraph. The complete road topology is preserved.
"""

from __future__ import annotations

import hashlib
import math
from typing import Dict, Mapping, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

try:
    from mamba_ssm import Mamba
except ImportError:
    from mamba_ssm.modules.mamba_simple import Mamba


def graph_matmul(adjacency: Tensor, x: Tensor) -> Tensor:
    """Apply one shared graph to all B*T feature matrices without node loops.

    The FP32 sparse path works with the original PyTorch 2.1 CUDA environment;
    it does not rely on half-precision sparse kernels being available.
    """
    if adjacency.layout == torch.strided:
        return torch.matmul(adjacency, x)
    b, t, n, d = x.shape
    with torch.autocast(device_type=x.device.type, enabled=False):
        flat = x.float().permute(2, 0, 1, 3).reshape(n, b * t * d)
        result = torch.sparse.mm(adjacency, flat)
        result = result.reshape(n, b, t, d).permute(1, 2, 0, 3)
    return result.to(dtype=x.dtype)


def _connected_components(adjacency: Tensor):
    """CPU-only graph inspection, called once during graph preparation."""
    neighbors = [row.nonzero(as_tuple=False).flatten().tolist() for row in adjacency > 0]
    seen, components = set(), []
    for start in range(adjacency.shape[0]):
        if start in seen:
            continue
        seen.add(start)
        component, stack = [], [start]
        while stack:
            node = stack.pop()
            component.append(node)
            for neighbor in neighbors[node]:
                if neighbor not in seen:
                    seen.add(neighbor)
                    stack.append(neighbor)
        components.append(sorted(component))
    return components


def _check_affinity(adjacency: Tensor, name: str, symmetric: bool = True) -> None:
    if adjacency.ndim != 2 or adjacency.shape[0] != adjacency.shape[1]:
        raise ValueError(f"{name} must be square")
    if not torch.isfinite(adjacency).all() or (adjacency < 0).any():
        raise ValueError(f"{name} must contain finite nonnegative raw affinities")
    if symmetric and not torch.allclose(adjacency, adjacency.T, atol=1e-7, rtol=1e-6):
        raise ValueError(f"{name} must be undirected/symmetric for the SPD propagation kernel")


def _resolvent(adjacency: Tensor, tau: float, eps: float,
               queries: Tensor = None, degree_scale: float = None) -> Tensor:
    """CPU FP64 SPD solve; queries select rows, not a separately reduced graph."""
    n = adjacency.shape[0]
    if n == 0:
        return adjacency.new_empty((0, 0))
    degree = adjacency.sum(dim=1)
    scale = float(degree.mean()) if degree_scale is None else degree_scale
    laplacian = (torch.diag(degree) - adjacency) / (scale + eps)
    system = torch.eye(n, dtype=torch.float64) + tau * laplacian
    factor = torch.linalg.cholesky(system)
    if queries is None:
        rhs = torch.eye(n, dtype=torch.float64)
    else:
        rhs = torch.zeros(n, queries.numel(), dtype=torch.float64)
        rhs[queries, torch.arange(queries.numel())] = 1.0
    # Nonnegative up to floating-point roundoff for I + tau * combinatorial L.
    return torch.cholesky_solve(rhs, factor).T.contiguous().clamp_min_(0.0)


class FunctionalKernelBucket(nn.Module):
    """Several similarly sized clusters, evaluated by one GPU batched product.

    Small clusters use powers of two; larger clusters use multiples of 16 to
    avoid near-2x padding at power-of-two boundaries. Preparation loops over
    clusters once; forward loops only over size buckets, never individual nodes.
    """

    def __init__(self, kernels, positions, padded_size: int) -> None:
        super().__init__()
        count = len(kernels)
        matrices = torch.zeros(count, padded_size, padded_size, dtype=torch.float32)
        gather = torch.zeros(count, padded_size, dtype=torch.long)
        valid, outputs = [], []
        for group, (kernel, indices) in enumerate(zip(kernels, positions)):
            size = indices.numel()
            matrices[group, :size, :size] = kernel.float()
            gather[group, :size] = indices
            valid.extend(range(group * padded_size, group * padded_size + size))
            outputs.extend(indices.tolist())
        self.register_buffer("kernel", matrices, persistent=False)
        self.register_buffer("gather_indices", gather.flatten(), persistent=False)
        self.register_buffer("valid_positions", torch.tensor(valid, dtype=torch.long), persistent=False)
        self.register_buffer("output_positions", torch.tensor(outputs, dtype=torch.long), persistent=False)
        self.group_count, self.padded_size = count, padded_size

    def forward(self, delta_normal: Tensor) -> Tensor:
        b, t, _, d = delta_normal.shape
        values = delta_normal.index_select(2, self.gather_indices)
        values = values.reshape(b, t, self.group_count, self.padded_size, d)
        values = values.permute(2, 3, 0, 1, 4).reshape(self.group_count, self.padded_size, b * t * d)
        output = torch.bmm(self.kernel, values)
        output = output.reshape(self.group_count, self.padded_size, b, t, d)
        output = output.permute(2, 3, 0, 1, 4).reshape(b, t, -1, d)
        return output.index_select(2, self.valid_positions)


class ResidualGraphLayer(nn.Module):
    def __init__(self, d_model: int, dropout: float) -> None:
        super().__init__()
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.bias = nn.Parameter(torch.zeros(d_model))
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: Tensor, adjacency: Tensor) -> Tensor:
        if x.ndim != 4 or adjacency.ndim != 2 or adjacency.shape[0] != x.shape[2]:
            raise ValueError(f"Invalid graph input: x={tuple(x.shape)}, adjacency={tuple(adjacency.shape)}")
        message = F.gelu(graph_matmul(adjacency, self.proj(x)) + self.bias)
        return self.norm(x + self.dropout(message))


class ResidualGraphChannel(nn.Module):
    def __init__(self, d_model: int, dropout: float, num_layers: int) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be >= 1")
        self.layers = nn.ModuleList(ResidualGraphLayer(d_model, dropout) for _ in range(num_layers))

    def forward(self, x: Tensor, adjacency: Tensor) -> Tensor:
        for layer in self.layers:
            x = layer(x, adjacency)
        return x


class StaticClusterSemanticChannel(nn.Module):
    """Propagate dynamic cluster features through a static inter-cluster graph."""

    def __init__(self, d_model: int, dropout: float, num_layers: int) -> None:
        super().__init__()
        self.cluster_channel = ResidualGraphChannel(d_model, dropout, num_layers)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: Tensor, adjacency: Tensor, membership: Tensor, outlier_assignment: Tensor,
                clusters: Tensor = None) -> Tensor:
        n = x.shape[2]
        if membership.ndim != 2 or membership.shape[0] != n or outlier_assignment.shape != membership.shape:
            raise ValueError("Invalid cluster membership or outlier assignment shape")

        membership = membership.to(x.dtype)
        outlier_assignment = outlier_assignment.to(x.dtype)
        if clusters is None:
            counts = membership.sum(dim=0).clamp_min(1.0)
            clusters = torch.einsum("nk,btnd->btkd", membership, x) / counts.view(1, 1, -1, 1)
        clusters = self.cluster_channel(clusters, adjacency)
        return self.norm(torch.einsum("nk,btkd->btnd", membership + outlier_assignment, clusters))


class HeterogeneousSpatialEncoder(nn.Module):
    """Channel-wise graph convolution with node-adaptive branch fusion."""

    def __init__(self, config, input_dim: int) -> None:
        super().__init__()
        d, p, layers = config.spatial_dim, config.spatial_dropout, config.graph_layers
        self.mode = getattr(config, "spatial_mode", "cluster_role")
        if self.mode not in ("original", "cluster_role"):
            raise ValueError("spatial_mode must be 'original' or 'cluster_role'")
        self.local_backend = getattr(config, "local_graph_backend", "sparse")
        if self.local_backend not in ("sparse", "dense"):
            raise ValueError("local_graph_backend must be 'sparse' or 'dense'")
        self.kernel_eps = float(getattr(config, "kernel_eps", 1e-8))
        self.functional_tau = float(getattr(config, "functional_tau", 4.0))
        self.steiner_tau = float(getattr(config, "steiner_tau", 4.0))
        if not all(math.isfinite(v) and v > 0 for v in
                   (self.kernel_eps, self.functional_tau, self.steiner_tau)):
            raise ValueError("kernel_eps and propagation tau values must be finite and positive")
        local_layers = layers if self.mode == "original" else int(getattr(config, "specialized_local_layers", 1))
        self.input_proj = nn.Linear(input_dim, d)
        self.input_norm = nn.LayerNorm(d)
        self.road = ResidualGraphChannel(d, p, layers)
        self.functional = ResidualGraphChannel(d, p, local_layers)
        self.steiner = ResidualGraphChannel(d, p, local_layers)
        self.semantic = StaticClusterSemanticChannel(d, p, layers)
        self.normal_gate = nn.Sequential(nn.Linear(3 * d, d), nn.GELU(), nn.Linear(d, 3))
        self.outlier_gate = nn.Sequential(nn.Linear(3 * d, d), nn.GELU(), nn.Linear(d, 3))
        self.output_norm = nn.LayerNorm(d)

        self._init_gate(self.normal_gate, [config.normal_gate_init_road, config.normal_gate_init_func,
                                           config.normal_gate_init_semantic])
        self._init_gate(self.outlier_gate, [config.outlier_gate_init_road, config.outlier_gate_init_steiner,
                                            config.outlier_gate_init_semantic])
        self._prepared = False
        self.functional_buckets = nn.ModuleList()
        if self.mode == "cluster_role":
            low = int(getattr(config, "propagation_dim", 16))
            if not 1 <= low <= d:
                raise ValueError("propagation_dim must be in [1, spatial_dim]")
            initial_role = float(getattr(config, "steiner_role_init", 1.0 / 3.0))
            if not 0 < initial_role < 1:
                raise ValueError("steiner_role_init must be strictly between zero and one")
            self.low_proj = nn.Linear(d, low, bias=False)
            self.functional_up = nn.Linear(low, d, bias=False)
            self.steiner_up = nn.Linear(low, d, bias=False)
            self.functional_output_norm = nn.LayerNorm(d)
            self.steiner_output_norm = nn.LayerNorm(d)
            self.long_dropout = nn.Dropout(p)
            self.role_logits = nn.Parameter(torch.full((3,), math.log(initial_role / (1.0 - initial_role))))
            # Only the small signature persists; large derived kernels do not.
            self.register_buffer("graph_signature", torch.zeros(32, dtype=torch.uint8))

    def _cache(self, name: str, value: Tensor) -> None:
        # Derived graph buffers are rebuilt from the unchanged graph_bundle.npz;
        # excluding them avoids dynamic-shape checkpoint mismatches and graph copies.
        value = value.to(device=self.input_proj.weight.device)
        if name in self._buffers:
            self._buffers[name] = value
        else:
            self.register_buffer(name, value, persistent=False)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        signature_key = prefix + "graph_signature"
        if self.mode == "cluster_role" and signature_key in state_dict:
            if not self._prepared:
                error_msgs.append("Prepare spatial graphs before loading this checkpoint")
            elif not torch.equal(state_dict[signature_key].detach().cpu(), self.graph_signature.detach().cpu()):
                error_msgs.append("Checkpoint graph/tau signature does not match the prepared graph bundle")
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                     missing_keys, unexpected_keys, error_msgs)

    @torch.no_grad()
    def prepare_graphs(self, graphs: Mapping[str, Tensor]) -> Dict[str, object]:
        """Prepare fixed responses once from RAW affinities, never from H0.

        No changes to preprocess.py or graph_bundle.npz are needed. Re-run this
        method after changing the graph bundle or any kernel configuration.
        """
        if self.mode == "original":
            # The baseline can use the SAME local backend as the new encoder.
            # Select "dense" for an exact reproduction of the old dense path.
            for name in ("a_en_road", "a_func", "a_steiner"):
                if name + "_norm" in graphs:
                    value = graphs[name + "_norm"].detach().float()
                else:
                    value = graphs[name].detach().float().clamp_min(0)
                    value = value + torch.eye(value.shape[0], device=value.device, dtype=value.dtype)
                    inv = value.sum(1).clamp_min(1e-8).rsqrt()
                    value = inv[:, None] * value * inv[None, :]
                if self.local_backend == "sparse":
                    value = value.to_sparse().coalesce()
                self._cache("original_" + name, value)
            self._prepared = True
            return {"mode": self.mode, "local_backend": self.local_backend}
        required = ("a_en_road", "a_func", "a_steiner", "a_semantic", "normal_membership",
                    "outlier_soft_assignment", "outlier_mask", "steiner_node_mask")
        missing = [name for name in required if name not in graphs]
        if missing:
            raise KeyError(f"Missing graph inputs for spatial preparation: {missing}")
        raw = {name: graphs[name].detach().to(device="cpu", dtype=torch.float64) for name in required[:6]}
        outlier = graphs["outlier_mask"].detach().to(device="cpu", dtype=torch.bool)
        supplied_steiner_mask = graphs["steiner_node_mask"].detach().to(device="cpu", dtype=torch.bool)
        q, r = raw["normal_membership"], raw["outlier_soft_assignment"]
        if q.ndim != 2 or r.shape != q.shape or outlier.shape != (q.shape[0],):
            raise ValueError("Invalid membership, assignment or outlier-mask shape")
        n, k = q.shape
        if supplied_steiner_mask.shape != (n,):
            raise ValueError("steiner_node_mask must have shape (N,)")
        for name in ("a_en_road", "a_func", "a_steiner"):
            if raw[name].shape != (n, n):
                raise ValueError(f"{name} must have shape {(n, n)}")
        if raw["a_semantic"].shape != (k, k):
            raise ValueError("Semantic adjacency must have shape (K,K)")
        _check_affinity(raw["a_en_road"], "A_en_road", symmetric=False)
        for name in ("a_func", "a_steiner", "a_semantic"):
            _check_affinity(raw[name], name)
        if not torch.isfinite(q).all() or not torch.isfinite(r).all() or (q < 0).any() or (r < 0).any():
            raise ValueError("Membership and assignment must be finite and nonnegative")
        normal = (~outlier).nonzero(as_tuple=False).flatten()
        outliers = outlier.nonzero(as_tuple=False).flatten()
        counts = q.sum(dim=0)
        if not k or (counts <= 0).any():
            raise ValueError("Every normal cluster must retain at least one normal node")
        if (not torch.allclose(q[normal].sum(1), torch.ones(normal.numel(), dtype=torch.float64))
                or not torch.all((q[normal] == 0) | (q[normal] == 1))
                or torch.count_nonzero(q[outlier]) or torch.count_nonzero(r[~outlier])):
            raise ValueError("Q must be one-hot only on normal nodes; R must be zero on normal nodes")
        if outliers.numel() and not torch.allclose(r[outlier].sum(1), torch.ones(outliers.numel(), dtype=torch.float64)):
            raise ValueError("Outlier assignment rows must sum to one")
        functional_rows, functional_columns = (raw["a_func"] > 0).nonzero(as_tuple=True)
        if functional_rows.numel():
            labels_all = q.argmax(1)
            invalid = (outlier[functional_rows] | outlier[functional_columns]
                       | (labels_all[functional_rows] != labels_all[functional_columns]))
            if invalid.any():
                raise ValueError("Functional edges must connect normal nodes in the same cluster")
        steiner_support = raw["a_steiner"] > 0
        physical_support = (raw["a_en_road"] > 0) | (raw["a_en_road"].T > 0)
        if (steiner_support & ~physical_support & ~torch.eye(n, dtype=torch.bool)).any():
            raise ValueError("Steiner support contains a non-physical edge")

        def normalized(name: str) -> Tensor:
            value = graphs.get(name + "_norm")
            if value is not None:
                return value.detach().to(device="cpu", dtype=torch.float32)
            affinity = raw[name].float()
            affinity = affinity + torch.eye(affinity.shape[0], dtype=affinity.dtype)
            inv = affinity.sum(1).clamp_min(1e-8).rsqrt()
            return inv[:, None] * affinity * inv[None, :]

        def local_matrix(value: Tensor) -> Tensor:
            return value.to_sparse().coalesce() if self.local_backend == "sparse" else value.contiguous()

        self._cache("normal_indices", normal)
        self._cache("outlier_indices", outliers)
        self._cache("cluster_pool", (q.T / counts[:, None]).float())
        self._cache("background_membership", (q + r).float())
        self._cache("road_local_adjacency", local_matrix(normalized("a_en_road")))
        self._cache("functional_local_adjacency", local_matrix(normalized("a_func")[normal][:, normal]))
        self._cache("semantic_local_adjacency", normalized("a_semantic"))

        # Cluster buckets keep padding bounded while GPU products batch all B/T
        # positions and all equally padded clusters together.
        buckets = {}
        labels = q[normal].argmax(1)
        true_functional_entries = 0
        for cluster in range(k):
            positions = (labels == cluster).nonzero(as_tuple=False).flatten()
            nodes = normal[positions]
            affinity = raw["a_func"][nodes][:, nodes].clone()
            affinity.fill_diagonal_(0.0)
            kernel = _resolvent(affinity, self.functional_tau, self.kernel_eps)
            size = positions.numel()
            padded = (1 << (size - 1).bit_length()) if size <= 8 else ((size + 15) // 16) * 16
            group = buckets.setdefault(padded, ([], []))
            group[0].append(kernel)
            group[1].append(positions)
            true_functional_entries += positions.numel() ** 2
        device = self.input_proj.weight.device
        self.functional_buckets = nn.ModuleList([
            FunctionalKernelBucket(*buckets[size], size) for size in sorted(buckets)
        ]).to(device)

        # Only components with >=2 terminals are meaningful routing supports.
        st = raw["a_steiner"].clone()
        st.fill_diagonal_(0.0)
        if ((st > 0).any(1) & ~supplied_steiner_mask).any():
            raise ValueError("steiner_node_mask omits nodes with valid Steiner edges")
        components = []
        for component in _connected_components(st):
            indices = torch.tensor(component, dtype=torch.long)
            edge_count = int(torch.triu(st[indices][:, indices] > 0, diagonal=1).sum())
            if edge_count and edge_count != indices.numel() - 1:
                raise ValueError("A_steiner must be a forest; a connected component contains a cycle")
            terminals = indices[outlier[indices] & supplied_steiner_mask[indices]]
            if terminals.numel() >= 2 and (st[indices][:, indices] > 0).any():
                components.append((indices, terminals))
        source_nodes = torch.tensor(sorted(node for comp, _ in components for node in comp.tolist()), dtype=torch.long)
        terminal_nodes = torch.tensor(sorted(node for _, terms in components for node in terms.tolist()), dtype=torch.long)
        ns, m = source_nodes.numel(), terminal_nodes.numel()
        source_position = torch.full((n,), -1, dtype=torch.long)
        terminal_position = torch.full((n,), -1, dtype=torch.long)
        source_position[source_nodes] = torch.arange(ns)
        terminal_position[terminal_nodes] = torch.arange(m)
        query = torch.zeros(m, ns, dtype=torch.float64)
        if ns:
            # The SAME scale for the entire effective forest, including components.
            scale = float(st[source_nodes][:, source_nodes].sum(1).mean())
            for component, terminals in components:
                affinity = st[component][:, component]
                query_local = torch.searchsorted(component, terminals)
                block = _resolvent(affinity, self.steiner_tau, self.kernel_eps,
                                    queries=query_local, degree_scale=scale)
                rows, columns = terminal_position[terminals], source_position[component]
                query[rows[:, None], columns[None, :]] = block
        self_columns = source_position[terminal_nodes]
        own = query[torch.arange(m), self_columns] if m else torch.empty(0, dtype=torch.float64)
        tt = query * outlier[source_nodes].to(query.dtype).view(1, -1)
        if m:
            tt[torch.arange(m), self_columns] = 0.0
        ti = query * (~outlier[source_nodes]).to(query.dtype).view(1, -1)
        tt = tt / (own[:, None] + tt.sum(1, keepdim=True) + self.kernel_eps)
        ti = ti / (own[:, None] + ti.sum(1, keepdim=True) + self.kernel_eps)
        # K*(M*C) = (K*M)*C: background propagation can use K cluster sources.
        bg = query @ (q + r)[source_nodes]
        outlier_position = torch.full((n,), -1, dtype=torch.long)
        outlier_position[outliers] = torch.arange(outliers.numel())
        valid_outliers = torch.zeros(outliers.numel(), dtype=torch.bool)
        if m:
            valid_outliers[outlier_position[terminal_nodes]] = True
        self._cache("steiner_source_indices", source_nodes)
        self._cache("steiner_terminal_indices", terminal_nodes)
        self._cache("terminal_outlier_positions", outlier_position[terminal_nodes])
        self._cache("outlier_has_steiner", valid_outliers)
        self._cache("steiner_query_kernel", query.float())
        self._cache("steiner_bg_kernel", bg.float())
        self._cache("steiner_tt_kernel", tt.float())
        self._cache("steiner_ti_kernel", ti.float())
        st_local = normalized("a_steiner")[source_nodes][:, source_nodes]
        self._cache("steiner_local_adjacency", local_matrix(st_local))
        self._cache("terminal_source_positions", self_columns)
        digest = hashlib.sha256()
        digest.update(repr(("cluster_role_v1", self.functional_tau, self.steiner_tau, self.kernel_eps)).encode("ascii"))
        signature_inputs = dict(raw)
        signature_inputs.update(outlier_mask=outlier, steiner_node_mask=supplied_steiner_mask)
        for name in ("a_en_road", "a_func", "a_steiner", "a_semantic"):
            signature_inputs[name + "_norm"] = normalized(name)
        for name in sorted(signature_inputs):
            value = signature_inputs[name].contiguous()
            digest.update(name.encode("ascii"))
            digest.update(str(tuple(value.shape)).encode("ascii"))
            digest.update(value.numpy().tobytes())
        signature = digest.digest()
        self.graph_signature.copy_(torch.tensor(list(signature), dtype=torch.uint8, device=device))
        self._prepared = True
        self.preparation_info = {
            "mode": self.mode, "nodes": n, "normal_nodes": normal.numel(),
            "outlier_nodes": outliers.numel(), "clusters": k,
            "steiner_sources": ns, "steiner_queries": m, "local_backend": self.local_backend,
            "functional_buckets": len(self.functional_buckets),
            "functional_entries": true_functional_entries,
            "functional_padded_entries": sum(bucket.kernel.numel() for bucket in self.functional_buckets),
            "functional_tau": self.functional_tau, "steiner_tau": self.steiner_tau,
            "graph_signature": signature.hex()[:16],
        }
        return dict(self.preparation_info)

    @staticmethod
    def _init_gate(gate: nn.Sequential, bias) -> None:
        nn.init.zeros_(gate[-1].weight)
        with torch.no_grad():
            gate[-1].bias.copy_(torch.tensor(bias, dtype=torch.float32))

    def forward(self, x: Tensor, a_road: Tensor, a_func: Tensor, a_steiner: Tensor, a_semantic: Tensor,
                membership: Tensor, outlier_assignment: Tensor, outlier_mask: Tensor,
                steiner_node_mask: Tensor) -> Tensor:
        if self.mode == "cluster_role":
            return self._forward_cluster_role(x, membership, outlier_assignment)
        return self._forward_original(x, a_road, a_func, a_steiner, a_semantic, membership,
                                      outlier_assignment, outlier_mask, steiner_node_mask)

    def _forward_cluster_role(self, x: Tensor, membership: Tensor, outlier_assignment: Tensor) -> Tensor:
        if not self._prepared:
            raise RuntimeError("Call model.prepare_spatial_graphs(graphs) once before forward")
        if x.ndim != 4 or x.shape[2] != self.background_membership.shape[0]:
            raise ValueError("Spatial input must have shape (B,T,N,F) matching the prepared graph")
        h0 = self.input_norm(self.input_proj(x))
        b, t, n, _ = h0.shape
        # A small, explicit FP32 island prevents AMP from rounding away weak
        # path responses or changing background/deviation subtraction to FP16.
        with torch.autocast(device_type=h0.device.type, enabled=False):
            clusters = torch.einsum("kn,btnd->btkd", self.cluster_pool, h0.float())
            low = F.linear(h0.float(), self.low_proj.weight.float())
            cluster_low = F.linear(clusters, self.low_proj.weight.float())
            background = torch.einsum("nk,btkd->btnd", self.background_membership, cluster_low)
            delta = low - background
            delta_normal = delta.index_select(2, self.normal_indices)
            func_message = torch.zeros_like(delta_normal)
            for bucket in self.functional_buckets:
                func_message.index_copy_(2, bucket.output_positions, bucket(delta_normal))
            st_message = None
            if self.steiner_terminal_indices.numel():
                alpha = torch.sigmoid(self.role_logits.float())
                mixed_delta_kernel = alpha[1] * self.steiner_tt_kernel + alpha[2] * self.steiner_ti_kernel
                kernel = torch.cat((alpha[0] * self.steiner_bg_kernel, mixed_delta_kernel), dim=1)
                sources = torch.cat((cluster_low, delta.index_select(2, self.steiner_source_indices)), dim=2)
                flat_sources = sources.permute(2, 0, 1, 3).reshape(sources.shape[2], -1)
                st_message = torch.mm(kernel, flat_sources)
                st_message = st_message.reshape(-1, b, t, low.shape[-1]).permute(1, 2, 0, 3)

        road = self.road(h0, self.road_local_adjacency)
        normal_h0 = h0.index_select(2, self.normal_indices)
        functional_local = self.functional(normal_h0, self.functional_local_adjacency)
        functional_update = self.functional_up(F.gelu(func_message.to(h0.dtype)))
        functional = self.functional_output_norm(functional_local + self.long_dropout(functional_update))
        semantic = self.semantic(h0, self.semantic_local_adjacency, membership, outlier_assignment,
                                 clusters=clusters.to(h0.dtype))
        road_normal, sem_normal = road.index_select(2, self.normal_indices), semantic.index_select(2, self.normal_indices)
        weights = torch.softmax(self.normal_gate(torch.cat((road_normal, functional, sem_normal), dim=-1)), dim=-1)
        normal = weights[..., :1] * road_normal + weights[..., 1:2] * functional + weights[..., 2:] * sem_normal
        output = normal.new_zeros(b, t, n, h0.shape[-1])
        output.index_copy_(2, self.normal_indices, normal)
        if self.outlier_indices.numel():
            road_out = road.index_select(2, self.outlier_indices)
            sem_out = semantic.index_select(2, self.outlier_indices)
            # Invalid query rows are zero BEFORE gate concatenation.
            steiner_out = road_out.new_zeros(b, t, self.outlier_indices.numel(), h0.shape[-1])
            if st_message is not None:
                st_local = self.steiner(h0.index_select(2, self.steiner_source_indices), self.steiner_local_adjacency)
                st_local = st_local.index_select(2, self.terminal_source_positions)
                update = self.steiner_up(F.gelu(st_message.to(h0.dtype)))
                steiner = self.steiner_output_norm(st_local + self.long_dropout(update))
                steiner_out.index_copy_(2, self.terminal_outlier_positions, steiner.to(steiner_out.dtype))
            logits = self.outlier_gate(torch.cat((road_out, steiner_out, sem_out), dim=-1))
            steiner_logits = logits[..., 1].masked_fill(~self.outlier_has_steiner.view(1, 1, -1), torch.finfo(logits.dtype).min)
            logits = torch.stack((logits[..., 0], steiner_logits, logits[..., 2]), dim=-1)
            weights = torch.softmax(logits, dim=-1)
            outlier = weights[..., :1] * road_out + weights[..., 1:2] * steiner_out + weights[..., 2:] * sem_out
            output.index_copy_(2, self.outlier_indices, outlier.to(output.dtype))
        return self.output_norm(output + h0)

    def _forward_original(self, x: Tensor, a_road: Tensor, a_func: Tensor, a_steiner: Tensor, a_semantic: Tensor,
                          membership: Tensor, outlier_assignment: Tensor, outlier_mask: Tensor,
                          steiner_node_mask: Tensor) -> Tensor:
        if self._prepared:
            a_road = self.original_a_en_road
            a_func = self.original_a_func
            a_steiner = self.original_a_steiner
        h0 = self.input_norm(self.input_proj(x))
        n, k = h0.shape[2], membership.shape[1]
        if any(a.shape != (n, n) for a in (a_road, a_func, a_steiner)):
            raise ValueError("Node-level graph shape does not match the input node count")
        if a_semantic.shape != (k, k) or outlier_mask.shape != (n,) or steiner_node_mask.shape != (n,):
            raise ValueError("Semantic graph or node mask shape is inconsistent")

        h_road = self.road(h0, a_road)
        h_func = self.functional(h0, a_func)
        h_steiner = self.steiner(h0, a_steiner)
        h_sem = self.semantic(h0, a_semantic, membership, outlier_assignment)

        normal_gate = torch.softmax(self.normal_gate(torch.cat((h_road, h_func, h_sem), dim=-1)), dim=-1)
        h_normal = normal_gate[..., :1] * h_road + normal_gate[..., 1:2] * h_func + normal_gate[..., 2:] * h_sem

        valid = steiner_node_mask.bool().view(1, 1, n)
        # The same invalid-input correction is applied to the original spatial
        # architecture, so ablations do not attribute this mask fix to long range.
        h_steiner = torch.where(valid.unsqueeze(-1), h_steiner, torch.zeros_like(h_steiner))
        logits = self.outlier_gate(torch.cat((h_road, h_steiner, h_sem), dim=-1))
        steiner_logits = torch.where(valid, logits[..., 1], torch.full_like(logits[..., 1], torch.finfo(logits.dtype).min))
        logits = torch.stack((logits[..., 0], steiner_logits, logits[..., 2]), dim=-1)
        outlier_gate = torch.softmax(logits, dim=-1)
        h_outlier = outlier_gate[..., :1] * h_road + outlier_gate[..., 1:2] * h_steiner + outlier_gate[..., 2:] * h_sem

        route = outlier_mask.bool().view(1, 1, n, 1)
        return self.output_norm(torch.where(route, h_outlier, h_normal) + h0)


class MambaTemporalEncoder(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        d = config.mamba_d_model
        kwargs = dict(d_model=d, d_state=config.mamba_d_state, d_conv=config.mamba_d_conv, expand=config.mamba_expand)
        self.bidirectional = bool(config.bidirectional_mamba)
        self.forward_mamba = Mamba(**kwargs)
        self.backward_mamba = Mamba(**kwargs) if self.bidirectional else None
        self.bi_proj = nn.Linear(2 * d, d) if self.bidirectional else None
        self.dropout = nn.Dropout(config.temporal_dropout)
        self.norm = nn.LayerNorm(d)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 3:
            raise ValueError(f"Temporal input must be (B*N,T,D), got {tuple(x.shape)}")
        forward = self.forward_mamba(x)
        if not self.bidirectional:
            return self.norm(x + self.dropout(forward))
        backward = torch.flip(self.backward_mamba(torch.flip(x, dims=(1,))), dims=(1,))
        fused = F.gelu(self.bi_proj(torch.cat((forward, backward), dim=-1)))
        return self.norm(x + self.dropout(fused))


class DirectMultiStepForecastHead(nn.Module):
    def __init__(self, d_model: int, input_len: int, output_len: int) -> None:
        super().__init__()
        self.input_len = input_len
        self.time_proj = nn.Linear(input_len, output_len)
        self.output_proj = nn.Linear(d_model, 1)

    def forward(self, x: Tensor) -> Tensor:
        if x.shape[1] != self.input_len:
            raise ValueError(f"Expected input_len={self.input_len}, got {x.shape[1]}")
        return self.output_proj(self.time_proj(x.transpose(1, 2)).transpose(1, 2))


class HCGLMamba(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.config = config
        self.spatial = HeterogeneousSpatialEncoder(config, config.raw_feature_dim)
        self.spatial_to_temporal = nn.Identity() if config.spatial_dim == config.mamba_d_model else nn.Linear(
            config.spatial_dim, config.mamba_d_model)
        self.temporal = MambaTemporalEncoder(config)
        self.head = DirectMultiStepForecastHead(config.mamba_d_model, config.input_len, config.output_len)

    def prepare_spatial_graphs(self, graphs: Mapping[str, Tensor]) -> Dict[str, object]:
        """One-time spatial setup; temporal encoder and forecast head are untouched."""
        info = self.spatial.prepare_graphs(graphs)
        print("Spatial layout: " + " | ".join(f"{key}={value}" for key, value in info.items()))
        return info

    def forward(self, x: Tensor, a_en_road: Tensor, a_func: Tensor, a_steiner: Tensor, a_semantic: Tensor,
                normal_membership: Tensor, outlier_soft_assignment: Tensor, outlier_mask: Tensor,
                steiner_node_mask: Tensor) -> Tensor:
        if x.ndim != 4:
            raise ValueError(f"x must be (B,T,N,F), got {tuple(x.shape)}")
        b, t, n, f = x.shape
        if t != self.config.input_len or f != self.config.raw_feature_dim:
            raise ValueError(f"Expected T={self.config.input_len}, F={self.config.raw_feature_dim}; got T={t}, F={f}")

        h = self.spatial(x, a_en_road, a_func, a_steiner, a_semantic, normal_membership,
                         outlier_soft_assignment, outlier_mask, steiner_node_mask)
        h = self.spatial_to_temporal(h).permute(0, 2, 1, 3).contiguous().view(b * n, t, self.config.mamba_d_model)
        y = self.head(self.temporal(h)).view(b, n, self.config.output_len, 1)
        return y.permute(0, 2, 1, 3).contiguous()
