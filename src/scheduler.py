"""
Part 2: HEFT-like task and message scheduling with gateway support.

Schedules tasks on processors and messages on gateways to minimize makespan.
All tasks are scheduled at maximum processor frequency.
"""

from typing import Dict, List, Optional, Tuple
from src.models import (
    TaskGraph, HeterogeneousSystem, Schedule,
    TaskScheduleEntry, MessageScheduleEntry,
)


def _get_processor_available_time(
    proc_id: int,
    schedule: Schedule,
) -> float:
    """Get the earliest time a processor becomes free."""
    tasks = schedule.processor_tasks(proc_id)
    if not tasks:
        return 0.0
    return tasks[-1].end_time


def _find_earliest_slot(
    proc_id: int,
    duration: float,
    earliest_start: float,
    schedule: Schedule,
) -> float:
    """
    Find the earliest time slot on a processor where a task can be inserted.
    Uses insertion-based scheduling (looks for gaps between existing tasks).
    """
    proc_tasks = schedule.processor_tasks(proc_id)

    if not proc_tasks:
        return earliest_start

    if earliest_start + duration <= proc_tasks[0].start_time:
        return earliest_start

    for i in range(len(proc_tasks) - 1):
        gap_start = max(earliest_start, proc_tasks[i].end_time)
        gap_end = proc_tasks[i + 1].start_time
        if gap_end - gap_start >= duration:
            return gap_start

    return max(earliest_start, proc_tasks[-1].end_time)


def _get_gateway_available_time(
    gw_id: int,
    schedule: Schedule,
    tentative_msgs: Optional[List[MessageScheduleEntry]] = None,
) -> float:
    """Get the earliest time a gateway becomes free, considering tentative messages."""
    committed = schedule.gateway_messages(gw_id)
    avail = 0.0
    if committed:
        avail = committed[-1].end_time

    if tentative_msgs:
        for m in tentative_msgs:
            if m.gateway_id == gw_id:
                avail = max(avail, m.end_time)

    return avail


def _find_gateway_earliest_slot(
    gw_id: int,
    duration: float,
    earliest_start: float,
    schedule: Schedule,
    tentative_msgs: Optional[List[MessageScheduleEntry]] = None,
) -> float:
    """Find earliest slot on a gateway for a message."""
    all_msgs = list(schedule.gateway_messages(gw_id))

    if tentative_msgs:
        for m in tentative_msgs:
            if m.gateway_id == gw_id:
                all_msgs.append(m)
        all_msgs.sort(key=lambda m: m.start_time)

    if not all_msgs:
        return earliest_start

    if earliest_start + duration <= all_msgs[0].start_time:
        return earliest_start

    for i in range(len(all_msgs) - 1):
        gap_start = max(earliest_start, all_msgs[i].end_time)
        gap_end = all_msgs[i + 1].start_time
        if gap_end - gap_start >= duration:
            return gap_start

    return max(earliest_start, all_msgs[-1].end_time)


def schedule_single_task(
    graph: TaskGraph,
    task_id: int,
    system: HeterogeneousSystem,
    schedule: Schedule,
    msg_priorities: Dict[Tuple[int, int], float],
) -> None:
    """
    Schedule a single task on the best processor, including message scheduling
    on gateways for inter-processor communication.
    """
    task = graph.tasks[task_id]
    preds = graph.predecessors(task_id)

    pred_msgs_sorted = sorted(
        preds,
        key=lambda p: msg_priorities.get((p, task_id), 0),
        reverse=True,
    )

    best_proc_id = -1
    best_eft = float('inf')
    best_est = 0.0
    best_tentative_msgs: List[MessageScheduleEntry] = []

    for proc in system.processors:
        tentative_msgs: List[MessageScheduleEntry] = []
        data_ready = 0.0

        for pred_id in pred_msgs_sorted:
            pred_entry = schedule.get_task_entry(graph.graph_id, pred_id)
            if pred_entry is None:
                continue

            if pred_entry.processor_id == proc.id:
                data_ready = max(data_ready, pred_entry.end_time)
            else:
                comm_cost = graph.edge_weight(pred_id, task_id)
                if comm_cost <= 0:
                    data_ready = max(data_ready, pred_entry.end_time)
                    continue

                best_gw_id = -1
                best_msg_end = float('inf')
                best_msg_start = 0.0

                for gw in system.gateways:
                    transfer_time = gw.transfer_time(comm_cost)
                    msg_start = _find_gateway_earliest_slot(
                        gw.id, transfer_time, pred_entry.end_time,
                        schedule, tentative_msgs,
                    )
                    msg_end = msg_start + transfer_time

                    if msg_end < best_msg_end:
                        best_msg_end = msg_end
                        best_msg_start = msg_start
                        best_gw_id = gw.id

                if best_gw_id >= 0:
                    tentative_msgs.append(MessageScheduleEntry(
                        src_task_id=pred_id,
                        dst_task_id=task_id,
                        graph_id=graph.graph_id,
                        gateway_id=best_gw_id,
                        start_time=best_msg_start,
                        end_time=best_msg_end,
                    ))
                    data_ready = max(data_ready, best_msg_end)

        exec_time = task.computation_costs[proc.id]
        est = _find_earliest_slot(proc.id, exec_time, data_ready, schedule)
        eft = est + exec_time

        if eft < best_eft:
            best_eft = eft
            best_est = est
            best_proc_id = proc.id
            best_tentative_msgs = list(tentative_msgs)

    schedule.task_entries[(graph.graph_id, task_id)] = TaskScheduleEntry(
        task_id=task_id,
        graph_id=graph.graph_id,
        processor_id=best_proc_id,
        start_time=best_est,
        end_time=best_eft,
        frequency=1.0,
    )
    schedule.message_entries.extend(best_tentative_msgs)


def schedule_graphs(
    graphs: List[TaskGraph],
    system: HeterogeneousSystem,
    priority_list: List[Tuple[int, int, float]],
    all_msg_priorities: Dict[int, Dict[Tuple[int, int], float]],
) -> Schedule:
    """
    Schedule all tasks from multiple graphs using HEFT-like algorithm.

    Tasks are scheduled in priority order (from Part 1).
    Each task is assigned to the processor that gives minimum EFT.
    Messages are scheduled on gateways for inter-processor communication.
    All tasks run at maximum frequency.
    """
    schedule = Schedule()
    graph_map = {g.graph_id: g for g in graphs}

    for graph_id, task_id, _ in priority_list:
        graph = graph_map[graph_id]

        preds = graph.predecessors(task_id)
        all_preds_scheduled = all(
            schedule.get_task_entry(graph_id, p) is not None for p in preds
        )
        if not all_preds_scheduled:
            continue

        msg_prios = all_msg_priorities.get(graph_id, {})
        schedule_single_task(graph, task_id, system, schedule, msg_prios)

    unscheduled = []
    for graph in graphs:
        for tid in graph.tasks:
            if schedule.get_task_entry(graph.graph_id, tid) is None:
                unscheduled.append((graph.graph_id, tid))

    max_iter = len(unscheduled) * len(unscheduled) + 1
    iteration = 0
    while unscheduled and iteration < max_iter:
        iteration += 1
        progress = False
        remaining = []
        for graph_id, task_id in unscheduled:
            graph = graph_map[graph_id]
            preds = graph.predecessors(task_id)
            all_preds_scheduled = all(
                schedule.get_task_entry(graph_id, p) is not None for p in preds
            )
            if all_preds_scheduled:
                msg_prios = all_msg_priorities.get(graph_id, {})
                schedule_single_task(graph, task_id, system, schedule, msg_prios)
                progress = True
            else:
                remaining.append((graph_id, task_id))
        unscheduled = remaining
        if not progress:
            break

    return schedule


def compute_deadlines(
    graphs: List[TaskGraph],
    system: HeterogeneousSystem,
    deadline_factor: float = 1.0,
) -> None:
    """
    Compute deadlines for each graph by scheduling individually.

    1. Schedule each graph independently using Part 1 + Part 2 at max frequency.
    2. deadline = makespan * deadline_factor
    3. Set period = deadline.
    """
    from src.priority import get_priority_sorted_tasks

    for graph in graphs:
        plist, _, msg_prios = get_priority_sorted_tasks([graph], system)
        sched = schedule_graphs([graph], system, plist, msg_prios)
        makespan = sched.graph_makespan(graph.graph_id)
        graph.deadline = makespan * deadline_factor
