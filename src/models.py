"""
Core data models for the energy-aware real-time scheduling system.
"""

import copy
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass
class Task:
    """A task in a DAG with heterogeneous execution costs."""
    id: int
    computation_costs: Dict[int, float]  # proc_id -> execution time at max freq

    @property
    def avg_cost(self) -> float:
        return float(np.mean(list(self.computation_costs.values())))

    @property
    def min_cost(self) -> float:
        return float(min(self.computation_costs.values()))


@dataclass
class Edge:
    """A directed edge representing data dependency between tasks."""
    src: int
    dst: int
    weight: float  # communication cost (transfer time in ms)


@dataclass
class TaskGraph:
    """A directed acyclic graph of tasks."""
    graph_id: int
    tasks: Dict[int, Task]
    edges: List[Edge]
    deadline: Optional[float] = None
    name: str = ""

    def successors(self, task_id: int) -> List[int]:
        return [e.dst for e in self.edges if e.src == task_id]

    def predecessors(self, task_id: int) -> List[int]:
        return [e.src for e in self.edges if e.dst == task_id]

    def edge_weight(self, src: int, dst: int) -> float:
        for e in self.edges:
            if e.src == src and e.dst == dst:
                return e.weight
        return 0.0

    def get_edge(self, src: int, dst: int) -> Optional[Edge]:
        for e in self.edges:
            if e.src == src and e.dst == dst:
                return e
        return None

    def entry_tasks(self) -> List[int]:
        dsts = {e.dst for e in self.edges}
        return [tid for tid in self.tasks if tid not in dsts]

    def exit_tasks(self) -> List[int]:
        srcs = {e.src for e in self.edges}
        return [tid for tid in self.tasks if tid not in srcs]

    @property
    def num_tasks(self) -> int:
        return len(self.tasks)


@dataclass
class Processor:
    """A processor with DVFS capability."""
    id: int
    speed_factor: float
    frequency_levels: List[float] = field(
        default_factory=lambda: [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4]
    )
    power_static: float = 0.1

    def power_dynamic(self, freq: float) -> float:
        return freq ** 3

    def power_total(self, freq: float) -> float:
        return self.power_static + self.power_dynamic(freq)

    def exec_time(self, base_time: float, freq: float) -> float:
        return base_time / freq

    def energy(self, base_time: float, freq: float) -> float:
        t = self.exec_time(base_time, freq)
        return self.power_total(freq) * t

    def next_lower_freq(self, current_freq: float) -> Optional[float]:
        levels = sorted(self.frequency_levels, reverse=True)
        for f in levels:
            if f < current_freq - 1e-9:
                return f
        return None


@dataclass
class Gateway:
    """A communication gateway with fixed bandwidth."""
    id: int
    bandwidth: float = 1.0

    def transfer_time(self, comm_cost: float) -> float:
        return comm_cost / self.bandwidth


@dataclass
class HeterogeneousSystem:
    """A heterogeneous multi-processor system with shared gateways."""
    processors: List[Processor]
    gateways: List[Gateway]

    @property
    def num_processors(self) -> int:
        return len(self.processors)

    @property
    def num_gateways(self) -> int:
        return len(self.gateways)


@dataclass
class TaskScheduleEntry:
    """Scheduling record for a single task."""
    task_id: int
    graph_id: int
    processor_id: int
    start_time: float
    end_time: float
    frequency: float = 1.0

    @property
    def duration(self) -> float:
        return self.end_time - self.start_time

    @property
    def base_exec_time(self) -> float:
        """Recover execution time at max frequency."""
        return self.duration * self.frequency


@dataclass
class MessageScheduleEntry:
    """Scheduling record for a message on a gateway."""
    src_task_id: int
    dst_task_id: int
    graph_id: int
    gateway_id: int
    start_time: float
    end_time: float

    @property
    def duration(self) -> float:
        return self.end_time - self.start_time


@dataclass
class Schedule:
    """Complete schedule for all tasks and messages."""
    task_entries: Dict[Tuple[int, int], TaskScheduleEntry] = field(
        default_factory=dict
    )
    message_entries: List[MessageScheduleEntry] = field(default_factory=list)

    def get_task_entry(self, graph_id: int, task_id: int) -> Optional[TaskScheduleEntry]:
        return self.task_entries.get((graph_id, task_id))

    def processor_tasks(self, proc_id: int) -> List[TaskScheduleEntry]:
        entries = [e for e in self.task_entries.values() if e.processor_id == proc_id]
        return sorted(entries, key=lambda e: e.start_time)

    def gateway_messages(self, gw_id: int) -> List[MessageScheduleEntry]:
        msgs = [m for m in self.message_entries if m.gateway_id == gw_id]
        return sorted(msgs, key=lambda m: m.start_time)

    def makespan(self) -> float:
        if not self.task_entries:
            return 0.0
        return max(e.end_time for e in self.task_entries.values())

    def graph_makespan(self, graph_id: int) -> float:
        entries = [e for e in self.task_entries.values() if e.graph_id == graph_id]
        if not entries:
            return 0.0
        return max(e.end_time for e in entries)

    def total_energy(self, system: HeterogeneousSystem) -> float:
        total = 0.0
        for entry in self.task_entries.values():
            proc = system.processors[entry.processor_id]
            base_time = entry.base_exec_time
            total += proc.energy(base_time, entry.frequency)
        return total

    def copy(self) -> 'Schedule':
        return copy.deepcopy(self)


def create_system(
    num_processors: int,
    num_gateways: int,
    seed: int = 42
) -> HeterogeneousSystem:
    """Create a heterogeneous system with given number of processors and gateways.

    Processor speed factors range from 0.8 to 1.5 to create meaningful
    heterogeneity while keeping tasks spread across processors.
    """
    rng = np.random.RandomState(seed)

    processors = []
    for i in range(num_processors):
        speed = 0.8 + (i / max(num_processors - 1, 1)) * 0.7
        speed *= rng.uniform(0.95, 1.05)
        processors.append(Processor(id=i, speed_factor=speed))

    gateways = []
    for i in range(num_gateways):
        gateways.append(Gateway(id=i, bandwidth=1.0))

    return HeterogeneousSystem(processors=processors, gateways=gateways)
