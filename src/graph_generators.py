"""
Benchmark task graph generators.

Supported topologies:
- Gaussian Elimination (GE)
- Laplace equation solver
- Stencil computation
- Epigenomics workflow
"""

import numpy as np
from typing import List, Dict
from src.models import Task, Edge, TaskGraph


def _generate_computation_costs(
    num_tasks: int,
    num_processors: int,
    speed_factors: List[float],
    rng: np.random.RandomState,
    base_range: tuple = (10, 50),
) -> Dict[int, Dict[int, float]]:
    """Generate heterogeneous computation costs for all tasks."""
    costs = {}
    for t in range(num_tasks):
        base = rng.uniform(*base_range)
        costs[t] = {p: base / speed_factors[p] for p in range(num_processors)}
    return costs


def _scale_edge_weights(
    edges: List[Edge],
    tasks: Dict[int, Task],
    ccr: float,
    rng: np.random.RandomState,
) -> List[Edge]:
    """Scale edge weights to achieve the target CCR."""
    if not edges or not tasks:
        return edges

    avg_comp = float(np.mean([t.avg_cost for t in tasks.values()]))
    target_avg_comm = ccr * avg_comp

    raw_weights = np.array([e.weight for e in edges])
    if raw_weights.mean() < 1e-9:
        raw_weights = rng.uniform(0.5, 1.5, size=len(edges))

    scale = target_avg_comm / raw_weights.mean()

    scaled_edges = []
    for i, e in enumerate(edges):
        new_weight = max(0.1, raw_weights[i] * scale)
        scaled_edges.append(Edge(src=e.src, dst=e.dst, weight=new_weight))

    return scaled_edges


def generate_gaussian_elimination(
    matrix_size: int,
    num_processors: int,
    speed_factors: List[float],
    ccr: float = 0.2,
    seed: int = 42,
    graph_id: int = 0,
) -> TaskGraph:
    """
    Generate a Gaussian Elimination DAG.

    For matrix size n, total tasks = (n-1)(n+2)/2.
    n=3 -> 5 tasks, n=4 -> 9 tasks.

    Structure:
    - D_k: division/pivot task at stage k (k=0..n-2)
    - E_{k,j}: elimination task at stage k for row j (j=k+1..n-1)

    Edges:
    - D_k -> E_{k,j} for all j in [k+1, n-1]
    - E_{k,j} -> D_{k+1} when j == k+1
    - E_{k,j} -> E_{k+1,j} for j > k+1
    """
    n = matrix_size
    rng = np.random.RandomState(seed)

    task_map = {}  # (type, k, j) -> task_id
    tid = 0

    for k in range(n - 1):
        task_map[('D', k)] = tid
        tid += 1
        for j in range(k + 1, n):
            task_map[('E', k, j)] = tid
            tid += 1

    num_tasks = tid
    comp_costs = _generate_computation_costs(
        num_tasks, num_processors, speed_factors, rng
    )

    tasks = {i: Task(id=i, computation_costs=comp_costs[i]) for i in range(num_tasks)}

    edges = []
    for k in range(n - 1):
        d_id = task_map[('D', k)]
        for j in range(k + 1, n):
            e_id = task_map[('E', k, j)]
            edges.append(Edge(src=d_id, dst=e_id, weight=rng.uniform(0.5, 1.5)))

        for j in range(k + 1, n):
            e_id = task_map[('E', k, j)]
            if j == k + 1 and k + 1 < n - 1:
                d_next = task_map[('D', k + 1)]
                edges.append(Edge(src=e_id, dst=d_next, weight=rng.uniform(0.5, 1.5)))
            if k + 1 < n - 1 and j > k + 1:
                e_next = task_map.get(('E', k + 1, j))
                if e_next is not None:
                    edges.append(Edge(src=e_id, dst=e_next, weight=rng.uniform(0.5, 1.5)))

    edges = _scale_edge_weights(edges, tasks, ccr, rng)

    return TaskGraph(
        graph_id=graph_id,
        tasks=tasks,
        edges=edges,
        name=f"GE{matrix_size}-{num_tasks}tasks",
    )


def generate_laplace(
    grid_size: int,
    num_processors: int,
    speed_factors: List[float],
    ccr: float = 0.2,
    seed: int = 42,
    graph_id: int = 0,
) -> TaskGraph:
    """
    Generate a Laplace equation solver DAG.

    Grid of size n x n -> n^2 tasks.
    n=2 -> 4 tasks, n=3 -> 9 tasks.

    Dependencies follow a wavefront pattern:
    - (i,j) -> (i+1,j) and (i,j) -> (i,j+1)
    """
    n = grid_size
    rng = np.random.RandomState(seed)
    num_tasks = n * n

    comp_costs = _generate_computation_costs(
        num_tasks, num_processors, speed_factors, rng
    )
    tasks = {i: Task(id=i, computation_costs=comp_costs[i]) for i in range(num_tasks)}

    def idx(i, j):
        return i * n + j

    edges = []
    for i in range(n):
        for j in range(n):
            if i + 1 < n:
                edges.append(Edge(
                    src=idx(i, j), dst=idx(i + 1, j),
                    weight=rng.uniform(0.5, 1.5)
                ))
            if j + 1 < n:
                edges.append(Edge(
                    src=idx(i, j), dst=idx(i, j + 1),
                    weight=rng.uniform(0.5, 1.5)
                ))

    edges = _scale_edge_weights(edges, tasks, ccr, rng)

    return TaskGraph(
        graph_id=graph_id,
        tasks=tasks,
        edges=edges,
        name=f"Laplace{grid_size}x{grid_size}-{num_tasks}tasks",
    )


def generate_stencil(
    n_cells: int,
    n_steps: int,
    num_processors: int,
    speed_factors: List[float],
    ccr: float = 0.2,
    seed: int = 42,
    graph_id: int = 0,
) -> TaskGraph:
    """
    Generate a 1D Stencil computation DAG.

    n_cells cells over n_steps time steps.
    Total tasks = n_cells * n_steps.

    Dependencies: task(step, cell) depends on task(step-1, cell-1),
    task(step-1, cell), task(step-1, cell+1) from the previous time step.
    """
    rng = np.random.RandomState(seed)
    num_tasks = n_cells * n_steps

    comp_costs = _generate_computation_costs(
        num_tasks, num_processors, speed_factors, rng
    )
    tasks = {i: Task(id=i, computation_costs=comp_costs[i]) for i in range(num_tasks)}

    def idx(step, cell):
        return step * n_cells + cell

    edges = []
    for step in range(1, n_steps):
        for cell in range(n_cells):
            for dc in [-1, 0, 1]:
                neighbor = cell + dc
                if 0 <= neighbor < n_cells:
                    edges.append(Edge(
                        src=idx(step - 1, neighbor),
                        dst=idx(step, cell),
                        weight=rng.uniform(0.5, 1.5),
                    ))

    edges = _scale_edge_weights(edges, tasks, ccr, rng)

    return TaskGraph(
        graph_id=graph_id,
        tasks=tasks,
        edges=edges,
        name=f"Stencil{n_cells}x{n_steps}-{num_tasks}tasks",
    )


def generate_epigenomics(
    n_pipelines: int,
    num_processors: int,
    speed_factors: List[float],
    ccr: float = 0.2,
    seed: int = 42,
    graph_id: int = 0,
) -> TaskGraph:
    """
    Generate an Epigenomics workflow DAG.

    Structure (simplified Pegasus-style):
    - 1 split task (source)
    - n_pipelines parallel map tasks
    - n_pipelines parallel filter tasks
    - n_pipelines parallel count tasks
    - 1 merge task (sink)

    Total tasks = 3 * n_pipelines + 2.
    """
    rng = np.random.RandomState(seed)
    num_tasks = 3 * n_pipelines + 2

    comp_costs = _generate_computation_costs(
        num_tasks, num_processors, speed_factors, rng
    )
    tasks = {i: Task(id=i, computation_costs=comp_costs[i]) for i in range(num_tasks)}

    split_id = 0
    map_ids = list(range(1, 1 + n_pipelines))
    filter_ids = list(range(1 + n_pipelines, 1 + 2 * n_pipelines))
    count_ids = list(range(1 + 2 * n_pipelines, 1 + 3 * n_pipelines))
    merge_id = 1 + 3 * n_pipelines

    edges = []
    for m_id in map_ids:
        edges.append(Edge(src=split_id, dst=m_id, weight=rng.uniform(0.5, 1.5)))

    for i in range(n_pipelines):
        edges.append(Edge(
            src=map_ids[i], dst=filter_ids[i], weight=rng.uniform(0.5, 1.5)
        ))

    for i in range(n_pipelines):
        edges.append(Edge(
            src=filter_ids[i], dst=count_ids[i], weight=rng.uniform(0.5, 1.5)
        ))

    for c_id in count_ids:
        edges.append(Edge(src=c_id, dst=merge_id, weight=rng.uniform(0.5, 1.5)))

    edges = _scale_edge_weights(edges, tasks, ccr, rng)

    return TaskGraph(
        graph_id=graph_id,
        tasks=tasks,
        edges=edges,
        name=f"Epigenomics{n_pipelines}pipe-{num_tasks}tasks",
    )


def generate_all_benchmarks(
    num_processors: int,
    speed_factors: List[float],
    ccr: float = 0.2,
    seed: int = 42,
) -> List[TaskGraph]:
    """Generate a suite of benchmark task graphs."""
    graphs = []
    gid = 0

    for ms in [3, 4, 5, 6]:
        graphs.append(generate_gaussian_elimination(
            matrix_size=ms, num_processors=num_processors,
            speed_factors=speed_factors, ccr=ccr,
            seed=seed + gid, graph_id=gid,
        ))
        gid += 1

    for gs in [2, 3, 4]:
        graphs.append(generate_laplace(
            grid_size=gs, num_processors=num_processors,
            speed_factors=speed_factors, ccr=ccr,
            seed=seed + gid, graph_id=gid,
        ))
        gid += 1

    for nc, ns in [(3, 3), (4, 3), (4, 4)]:
        graphs.append(generate_stencil(
            n_cells=nc, n_steps=ns, num_processors=num_processors,
            speed_factors=speed_factors, ccr=ccr,
            seed=seed + gid, graph_id=gid,
        ))
        gid += 1

    for np_ in [2, 3, 4]:
        graphs.append(generate_epigenomics(
            n_pipelines=np_, num_processors=num_processors,
            speed_factors=speed_factors, ccr=ccr,
            seed=seed + gid, graph_id=gid,
        ))
        gid += 1

    return graphs
