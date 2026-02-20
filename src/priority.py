"""
Part 1: Priority assignment using upward ranking (bottom-level).

Computes rank_u for each task and assigns message priorities.
Tasks with higher rank_u are more critical and should be scheduled first.
"""

from typing import Dict, List, Tuple
from src.models import TaskGraph, HeterogeneousSystem


def compute_upward_rank(
    graph: TaskGraph,
    system: HeterogeneousSystem,
) -> Dict[int, float]:
    """
    Compute upward rank (rank_u) for each task in the graph.

    rank_u(n_exit) = avg_computation(n_exit)
    rank_u(n_i) = avg_comp(n_i) + max_{n_j in succ(n_i)} (c_{i,j} + rank_u(n_j))

    where avg_comp is the average computation cost across all processors,
    and c_{i,j} is the communication cost of edge (i,j).
    """
    rank = {}

    def _rank(task_id: int) -> float:
        if task_id in rank:
            return rank[task_id]

        task = graph.tasks[task_id]
        avg_comp = task.avg_cost

        succs = graph.successors(task_id)
        if not succs:
            rank[task_id] = avg_comp
            return rank[task_id]

        max_successor_cost = 0.0
        for s in succs:
            comm = graph.edge_weight(task_id, s)
            max_successor_cost = max(max_successor_cost, comm + _rank(s))

        rank[task_id] = avg_comp + max_successor_cost
        return rank[task_id]

    for tid in graph.tasks:
        _rank(tid)

    return rank


def compute_message_priorities(
    graph: TaskGraph,
    task_ranks: Dict[int, float],
) -> Dict[Tuple[int, int], float]:
    """
    Assign priority to each message (edge).

    Based on the project handout (Phase 1, Message Nodes):

        PG(M_{k}^{gq}) = c̄_{k}^{g} + PG(T_{j}^{gq})

    Here we approximate c̄_{k}^{g} with the edge communication cost (already scaled
    to the target CCR) and PG(T_j^{gq}) with the destination task's upward rank.

    Higher priority messages are scheduled earlier when gateways are contended.
    """
    msg_priorities = {}
    for edge in graph.edges:
        # Priority = comm_cost + rank(destination)
        msg_priorities[(edge.src, edge.dst)] = graph.edge_weight(edge.src, edge.dst) + task_ranks[edge.dst]
    return msg_priorities


def get_priority_sorted_tasks(
    graphs: List[TaskGraph],
    system: HeterogeneousSystem,
) -> Tuple[
    List[Tuple[int, int, float]],
    Dict[int, Dict[int, float]],
    Dict[int, Dict[Tuple[int, int], float]],
]:
    """
    Compute priorities for all tasks across multiple graphs.

    Returns:
        priority_list: List of (graph_id, task_id, rank) sorted by rank descending
        all_ranks: {graph_id: {task_id: rank}}
        all_msg_priorities: {graph_id: {(src, dst): priority}}
    """
    all_ranks = {}
    all_msg_priorities = {}
    priority_list = []

    for graph in graphs:
        ranks = compute_upward_rank(graph, system)
        msg_prios = compute_message_priorities(graph, ranks)

        all_ranks[graph.graph_id] = ranks
        all_msg_priorities[graph.graph_id] = msg_prios

        for tid, r in ranks.items():
            priority_list.append((graph.graph_id, tid, r))

    priority_list.sort(key=lambda x: x[2], reverse=True)

    return priority_list, all_ranks, all_msg_priorities
