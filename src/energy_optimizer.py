"""
Part 3: DVFS-based energy optimization using slack reclamation.

Takes the max-frequency schedule from Part 2 and iteratively reduces
processor frequencies for tasks with available slack, maximizing
energy savings while respecting all deadlines.

The algorithm selects the task with the highest energy-savings-to-time-penalty
ratio at each step, and this process continues until all slack is consumed.
"""

from typing import Dict, List, Optional, Tuple
from src.models import (
    TaskGraph, HeterogeneousSystem, Schedule, TaskScheduleEntry, MessageScheduleEntry,
)


def _compute_task_slack(
    entry: TaskScheduleEntry,
    graph: TaskGraph,
    system: HeterogeneousSystem,
    schedule: Schedule,
) -> float:
    """
    Compute the local slack for a scheduled task.

    Slack = the maximum amount we can extend this task's execution time
    without violating any scheduling constraint:

    1. Must not overlap with the next task on the same processor
    2. Data must arrive at each successor before the successor starts
       (task.end + comm_time <= succ.start for cross-processor successors)
    3. Exit tasks must finish before the graph deadline
    """
    slack = float('inf')

    # Constraint 1: gap to next task on the same processor
    proc_tasks = schedule.processor_tasks(entry.processor_id)
    for i, pt in enumerate(proc_tasks):
        if pt.graph_id == entry.graph_id and pt.task_id == entry.task_id:
            if i + 1 < len(proc_tasks):
                gap = proc_tasks[i + 1].start_time - entry.end_time
                slack = min(slack, gap)
            break

    # Constraint 2: successors must receive data on time
    succs = graph.successors(entry.task_id)
    for s_id in succs:
        s_entry = schedule.get_task_entry(graph.graph_id, s_id)
        if s_entry is None:
            continue

        if s_entry.processor_id == entry.processor_id:
            gap = s_entry.start_time - entry.end_time
        else:
            comm_cost = graph.edge_weight(entry.task_id, s_id)
            min_transfer = min(gw.transfer_time(comm_cost) for gw in system.gateways)
            gap = s_entry.start_time - entry.end_time - min_transfer

        slack = min(slack, gap)

    # Constraint 3: deadline for exit tasks
    if not succs and graph.deadline is not None:
        deadline_gap = graph.deadline - entry.end_time
        slack = min(slack, deadline_gap)

    return max(0.0, slack)


def _energy_savings_ratio(
    entry: TaskScheduleEntry,
    new_freq: float,
    system: HeterogeneousSystem,
) -> Tuple[float, float, float]:
    """
    Compute energy savings and time penalty for reducing a task's frequency.

    Returns: (energy_saved, time_penalty, ratio = energy_saved / time_penalty)
    """
    proc = system.processors[entry.processor_id]
    base_time = entry.base_exec_time

    old_energy = proc.energy(base_time, entry.frequency)
    new_energy = proc.energy(base_time, new_freq)
    energy_saved = old_energy - new_energy

    old_duration = proc.exec_time(base_time, entry.frequency)
    new_duration = proc.exec_time(base_time, new_freq)
    time_penalty = new_duration - old_duration

    if time_penalty <= 1e-9:
        ratio = energy_saved * 1e6 if energy_saved > 0 else 0.0
    else:
        ratio = energy_saved / time_penalty

    return energy_saved, time_penalty, ratio


def _best_freq_candidate(
    entry: TaskScheduleEntry,
    system: HeterogeneousSystem,
) -> List[Tuple[float, float, float, float]]:
    """Return all beneficial (new_freq, energy_saved, time_penalty, ratio) candidates.

    The handout's "cost" formula compares the benefit of lowering one DVFS level
    versus jumping to the minimum. Generalizing that idea, we evaluate *all* lower
    frequency levels and keep the best ones.
    """
    proc = system.processors[entry.processor_id]
    candidates: List[Tuple[float, float, float, float]] = []

    # Consider any lower DVFS level as a potential move.
    for f in sorted(proc.frequency_levels, reverse=True):
        if f >= entry.frequency - 1e-9:
            continue
        energy_saved, time_penalty, ratio = _energy_savings_ratio(entry, f, system)
        if energy_saved > 1e-12 and time_penalty > 1e-12 and ratio > 0:
            candidates.append((f, energy_saved, time_penalty, ratio))

    # Sort by best ratio first.
    candidates.sort(key=lambda x: x[3], reverse=True)
    return candidates


def _find_earliest_slot_for_message(
    existing: List[MessageScheduleEntry],
    duration: float,
    earliest_start: float,
) -> float:
    """Insertion-based earliest-slot search (same idea as Part 2 gateway scheduling)."""
    if not existing:
        return earliest_start

    existing = sorted(existing, key=lambda m: m.start_time)

    if earliest_start + duration <= existing[0].start_time:
        return earliest_start

    for i in range(len(existing) - 1):
        gap_start = max(earliest_start, existing[i].end_time)
        gap_end = existing[i + 1].start_time
        if gap_end - gap_start >= duration:
            return gap_start

    return max(earliest_start, existing[-1].end_time)


def _recompute_all_messages(
    schedule: Schedule,
    graphs: List[TaskGraph],
    system: HeterogeneousSystem,
    msg_priorities_by_graph: Dict[int, Dict[Tuple[int, int], float]],
) -> Optional[List[MessageScheduleEntry]]:
    """Re-schedule *all* inter-processor messages given fixed task placements.

    Why this exists:
    - Part 3 changes task *end times* when frequency is reduced.
    - Any outgoing message must start **after** the producer finishes.
    - The original message schedule (from Part 2) may become inconsistent.

    We rebuild the gateway schedules from scratch using insertion-based scheduling.
    If any message cannot fit in [producer_end, consumer_start], we return None.
    """
    # Prepare per-gateway message lists.
    by_gw: Dict[int, List[MessageScheduleEntry]] = {gw.id: [] for gw in system.gateways}

    # Build list of required inter-processor messages.
    to_schedule: List[Tuple[float, float, int, int, int, float]] = []
    # tuple: (priority, dst_start, graph_id, src, dst, comm_cost)

    for graph in graphs:
        prios = msg_priorities_by_graph.get(graph.graph_id, {})
        for e in graph.edges:
            src_entry = schedule.get_task_entry(graph.graph_id, e.src)
            dst_entry = schedule.get_task_entry(graph.graph_id, e.dst)
            if src_entry is None or dst_entry is None:
                continue
            if src_entry.processor_id == dst_entry.processor_id:
                continue

            pr = prios.get((e.src, e.dst), 0.0)
            to_schedule.append((pr, dst_entry.start_time, graph.graph_id, e.src, e.dst, e.weight))

    # Higher priority first; ties: earlier consumer start first.
    to_schedule.sort(key=lambda x: (x[0], -x[1]), reverse=True)

    new_msgs: List[MessageScheduleEntry] = []

    for pr, dst_start, graph_id, src, dst, comm_cost in to_schedule:
        src_entry = schedule.get_task_entry(graph_id, src)
        dst_entry = schedule.get_task_entry(graph_id, dst)
        if src_entry is None or dst_entry is None:
            continue

        earliest_start = src_entry.end_time
        latest_end = dst_entry.start_time

        # No time window at all.
        if latest_end - earliest_start <= 1e-9:
            return None

        best_choice = None  # (msg_end, msg_start, gw_id)
        for gw in system.gateways:
            duration = gw.transfer_time(comm_cost)
            msg_start = _find_earliest_slot_for_message(by_gw[gw.id], duration, earliest_start)
            msg_end = msg_start + duration

            if msg_end <= latest_end + 1e-9:
                if best_choice is None or msg_end < best_choice[0] - 1e-9:
                    best_choice = (msg_end, msg_start, gw.id)

        if best_choice is None:
            return None

        msg_end, msg_start, gw_id = best_choice
        m = MessageScheduleEntry(
            src_task_id=src,
            dst_task_id=dst,
            graph_id=graph_id,
            gateway_id=gw_id,
            start_time=msg_start,
            end_time=msg_end,
        )
        new_msgs.append(m)
        by_gw[gw_id].append(m)

    return new_msgs


def optimize_energy(
    schedule: Schedule,
    graphs: List[TaskGraph],
    system: HeterogeneousSystem,
) -> Schedule:
    """
    Iteratively reduce processor frequencies to minimize energy consumption.

    Algorithm (Part 3):
    1. Start from the max-frequency schedule produced by Part 2.
    2. For each task, compute:
       - Available slack (how much the task can be extended)
       - Energy savings from reducing frequency by one level
       - Time penalty (execution time increase)
       - Efficiency ratio = energy_saved / time_penalty
    3. Select the task with the highest efficiency ratio,
       subject to time_penalty <= available_slack.
    4. Reduce the selected task's frequency, extending its end time.
    5. Repeat until no more valid reductions are found.

    This greedy approach ensures maximum energy savings per unit of
    consumed slack at each step.
    """
    opt_schedule = schedule.copy()
    graph_map = {g.graph_id: g for g in graphs}

    # Pre-compute message priorities for Part 3 message re-scheduling.
    # (Uses the same Phase-1 PG(M)=c̄+PG(T_dst) idea.)
    from src.priority import compute_upward_rank, compute_message_priorities

    msg_priorities_by_graph: Dict[int, Dict[Tuple[int, int], float]] = {}
    for g in graphs:
        ranks = compute_upward_rank(g, system)
        msg_priorities_by_graph[g.graph_id] = compute_message_priorities(g, ranks)

    num_freq_levels = len(system.processors[0].frequency_levels)
    max_iterations = len(opt_schedule.task_entries) * num_freq_levels * 2

    # Keep message schedule consistent with task end-times.
    initial_msgs = _recompute_all_messages(opt_schedule, graphs, system, msg_priorities_by_graph)
    if initial_msgs is not None:
        opt_schedule.message_entries = initial_msgs

    for _ in range(max_iterations):
        candidates: List[Tuple[float, Tuple[int, int], float, float]] = []
        # tuple: (ratio, key, new_freq, time_penalty)

        for key, entry in opt_schedule.task_entries.items():
            graph_id, _task_id = key
            graph = graph_map.get(graph_id)
            if graph is None:
                continue

            slack = _compute_task_slack(entry, graph, system, opt_schedule)
            if slack <= 1e-9:
                continue

            for new_freq, energy_saved, time_penalty, ratio in _best_freq_candidate(entry, system):
                if time_penalty <= slack + 1e-9:
                    candidates.append((ratio, key, new_freq, time_penalty))
                    break  # keep only best ratio for this task

        if not candidates:
            break

        candidates.sort(key=lambda x: x[0], reverse=True)

        applied = False
        for ratio, key, new_freq, _time_penalty in candidates:
            old_entry = opt_schedule.task_entries[key]
            proc = system.processors[old_entry.processor_id]
            base_time = old_entry.base_exec_time
            new_duration = proc.exec_time(base_time, new_freq)

            # Apply tentatively.
            opt_schedule.task_entries[key] = TaskScheduleEntry(
                task_id=old_entry.task_id,
                graph_id=old_entry.graph_id,
                processor_id=old_entry.processor_id,
                start_time=old_entry.start_time,
                end_time=old_entry.start_time + new_duration,
                frequency=new_freq,
            )

            # Rebuild messages and verify feasibility.
            new_msgs = _recompute_all_messages(opt_schedule, graphs, system, msg_priorities_by_graph)
            if new_msgs is None:
                # Revert and try next candidate.
                opt_schedule.task_entries[key] = old_entry
                continue

            opt_schedule.message_entries = new_msgs
            applied = True
            break

        if not applied:
            break

    return opt_schedule
