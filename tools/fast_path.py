"""A* acceleration and optional corner checks on the current safe grid.

One CSR graph per observed-map epoch, NumPy-equivalent vectorized heuristics,
the same (f, lexicographic voxel) heap order, and an epoch-local query cache.
No approximate routes, early survey exit, dropped targets or unsafe shortcuts.
"""

import heapq
import functools
import time
import numpy as np
from numba import njit


@njit(cache=True)
def mask_graph(mask, directions, distances, check_corners=False):
    """Build a 26-neighbour graph. Optionally exclude diagonals across blocked cells."""
    nx, ny, nz = mask.shape
    index = np.full(mask.shape, -1, dtype=np.int64)
    coords = np.argwhere(mask)
    count = 0
    for xyz in coords:
        a, b, c = xyz
        for delta in directions:
            x, y, z = a + delta[0], b + delta[1], c + delta[2]
            if 0 <= x < nx and 0 <= y < ny and 0 <= z < nz and mask[x, y, z]:
                # The native graph omits isolated cells.
                index[a, b, c] = count
                count += 1
                break
    nodes = np.argwhere(index >= 0)
    offsets = np.zeros(count + 1, dtype=np.int64)
    edges = np.empty(count * len(directions), dtype=np.int64)
    costs = np.empty(len(edges), dtype=np.float64)
    k = 0
    for i, xyz in enumerate(nodes):
        a, b, c = xyz
        for j, delta in enumerate(directions):
            x, y, z = a + delta[0], b + delta[1], c + delta[2]
            if 0 <= x < nx and 0 <= y < ny and 0 <= z < nz and index[x, y, z] >= 0:
                # A center-to-center diagonal touches every cell in this
                # 2x2x2 box. Rejecting it now lets A* find an alternate route
                # instead of rejecting the entire destination after search.
                if check_corners and not (
                    mask[x, b, c]
                    and mask[a, y, c]
                    and mask[a, b, z]
                    and mask[x, y, c]
                    and mask[x, b, z]
                    and mask[a, y, z]
                ):
                    continue
                edges[k] = index[x, y, z]
                costs[k] = distances[j]
                k += 1
        offsets[i + 1] = k
    return nodes, index.ravel(), offsets, edges[:k], costs[:k]


@njit(cache=True)
def nearest_distance(centers, goals):
    """Compute the same A* heuristic without a nodes × goals × 3 array."""
    result = np.empty(len(centers), dtype=np.float64)
    for i, p in enumerate(centers):
        best = np.inf
        for q in goals:
            dx, dy, dz = q[0] - p[0], q[1] - p[1], q[2] - p[2]
            best = min(best, dx * dx + dy * dy + dz * dz)
        result[i] = np.sqrt(best)
    return result


@njit(cache=True, fastmath=False)
def _search(offsets, neighbors, weights, heuristic, start, target_ids):
    n = len(offsets) - 1
    distances = np.full(n, np.inf, dtype=np.float64)
    parents = np.full(n, -1, dtype=np.int64)
    goal_slot = np.full(n, -1, dtype=np.int64)
    paths = [np.empty(0, dtype=np.int64) for _ in range(len(target_ids))]
    lengths = np.full(len(target_ids), np.inf, dtype=np.float64)
    remaining = 0
    for i in range(len(target_ids)):
        node = target_ids[i]
        if node >= 0:
            goal_slot[node] = i
            remaining += 1
    if start < 0:
        return paths, lengths
    distances[start] = 0.0
    queue = [(0.0, start)]
    while queue and remaining:
        _, current = heapq.heappop(queue)
        slot = goal_slot[current]
        if slot >= 0:
            goal_slot[current] = -1
            remaining -= 1
            reverse = [current]
            node = current
            while parents[node] >= 0:
                node = parents[node]
                reverse.append(node)
            path = np.empty(len(reverse), dtype=np.int64)
            for i in range(len(reverse)):
                path[i] = reverse[len(reverse) - 1 - i]
            paths[slot] = path
            lengths[slot] = distances[current]
            if remaining == 0:
                break
        # Deliberately retain the native behavior for stale heap entries.
        for e in range(offsets[current], offsets[current + 1]):
            neighbor = neighbors[e]
            score = distances[current] + weights[e]
            if score < distances[neighbor]:
                distances[neighbor] = score
                parents[neighbor] = current
                heapq.heappush(queue, (score + heuristic[neighbor], neighbor))
    return paths, lengths


class ExactPathEngine:
    def __init__(self, check_corners=False):
        self.check_corners = check_corners
        self.vm = None
        self.epoch = 0
        self.cache = {}
        self.stats = {}

    def prepare(self, vm, mask=None):
        begin = time.perf_counter()
        self.vm = vm
        self.epoch += 1
        self.cache = {}
        self.size = vm.size.cpu().numpy().copy()
        self.dim = vm.dim.cpu().numpy().copy()
        self.bbox = vm.bbox.cpu().numpy().copy()
        self.direct = mask is not None
        if self.direct:
            self.nodes, self.lookup, self.offsets, self.neighbors, self.weights = mask_graph(
                mask, vm.graph.directions, vm.graph.direction_distances, self.check_corners
            )
            self.centers = vm.voxel_centers.cpu().numpy()[self.lookup >= 0]
            self.stats = dict(
                epoch=self.epoch,
                nodes=len(self.nodes),
                edges=len(self.neighbors),
                graph_seconds=time.perf_counter() - begin,
                queries=0,
                cache_hits=0,
                heuristic_seconds=0.0,
                search_seconds=0.0,
            )
            return
        graph = vm.graph.dense_graph
        keys = sorted(graph)
        self.nodes = np.asarray(keys, dtype=np.int64).reshape(-1, 3)
        lookup = {tuple(k): i for i, k in enumerate(keys)}
        offsets = [0]
        neighbors = []
        weights = []
        for key in keys:
            for neighbor, weight in graph[key]:
                neighbors.append(lookup[tuple(neighbor)])
                weights.append(weight)
            offsets.append(len(neighbors))
        self.offsets = np.asarray(offsets, dtype=np.int64)
        self.neighbors = np.asarray(neighbors, dtype=np.int64)
        self.weights = np.asarray(weights, dtype=np.float64)
        assert np.isfinite(self.weights).all() and np.all(self.weights >= 0)
        flat = (
            np.ravel_multi_index(self.nodes.T, tuple(self.dim)) if keys else np.empty(0, dtype=np.int64)
        )
        self.lookup = np.full(int(np.prod(self.dim)), -1, dtype=np.int64)
        self.lookup[flat] = np.arange(len(keys))
        self.centers = vm.voxel_centers.cpu().numpy()[flat].copy()
        self.stats = dict(
            epoch=self.epoch,
            nodes=len(keys),
            edges=len(weights),
            graph_seconds=time.perf_counter() - begin,
            queries=0,
            cache_hits=0,
            heuristic_seconds=0.0,
            search_seconds=0.0,
        )

    def _ids(self, indices):
        valid = np.all((indices >= 0) & (indices < self.dim), axis=1)
        out = np.full(len(indices), -1, dtype=np.int64)
        out[valid] = self.lookup[np.ravel_multi_index(indices[valid].T, tuple(self.dim))]
        return out

    def search_goal(self, start, goals, vm):
        assert vm is self.vm, "prepare current observed graph before any query"
        start = np.asarray(start)
        goals = np.asarray(goals)
        assert goals.ndim == 2 and goals.shape[1] == 3
        start_index = np.floor((start - self.bbox[0]) / self.size).astype(int)
        # Include exact goals (not just voxels): native heuristic uses their XYZ.
        key = (start_index.tobytes(), goals.dtype.str, goals.shape, goals.tobytes())
        self.stats["queries"] += 1
        if key in self.cache:
            self.stats["cache_hits"] += 1
            paths, lengths = self.cache[key]
            return [list(p) for p in paths], list(lengths)
        goal_indices = np.array([np.floor((g - self.bbox[0]) / self.size).astype(int) for g in goals])
        if len(goals) == 0:
            return [], []
        ids = self._ids(goal_indices)
        targets, inverse = np.unique(ids, return_inverse=True)
        h = np.empty(len(self.nodes), dtype=np.float64)
        t = time.perf_counter()
        # Bounded blocks preserve the same subtract/square/sum/sqrt/min order
        # within each XYZ vector as the original np.linalg.norm(axis=1).
        if self.direct:
            h = nearest_distance(self.centers, goals)
        else:
            for lo in range(0, len(h), 1024):
                delta = goals[None, :, :] - self.centers[lo : lo + 1024, None, :]
                h[lo : lo + 1024] = np.min(np.linalg.norm(delta, axis=2), axis=1)
        self.stats["heuristic_seconds"] += time.perf_counter() - t
        t = time.perf_counter()
        paths, lengths = _search(
            self.offsets, self.neighbors, self.weights, h, int(self._ids(start_index[None])[0]), targets
        )
        self.stats["search_seconds"] += time.perf_counter() - t
        result_paths = [tuple(map(tuple, self.nodes[paths[i]])) for i in inverse]
        result_lengths = [float(lengths[i]) for i in inverse]
        self.cache[key] = (result_paths, result_lengths)
        return [list(p) for p in result_paths], list(result_lengths)


def install(planner):
    engine = ExactPathEngine(check_corners=planner.explore)
    geometry = planner.geometry

    @functools.wraps(geometry)
    def prepare_geometry(vm):
        result = geometry(vm)
        engine.prepare(vm, planner.traversable if planner.compact else None)
        return result

    planner.geometry = prepare_geometry
    planner.path_planner.search_goal = engine.search_goal
    planner.exact_path_engine = engine
    return engine
