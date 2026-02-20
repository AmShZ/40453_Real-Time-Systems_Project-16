"""
Main runner for Project 16:
Energy-aware, deadline-aware scheduling for multiple task DAGs
on heterogeneous systems.

Phase 1: Generate graphs and implement Parts 1 & 2 (priority + scheduling)
Phase 2: Implement Part 3 (DVFS energy optimization) and generate energy charts
"""

import os
import numpy as np
from typing import List, Dict, Tuple

from src.models import (
    TaskGraph, HeterogeneousSystem, Schedule, create_system,
)
from src.graph_generators import (
    generate_gaussian_elimination,
    generate_laplace,
    generate_stencil,
    generate_epigenomics,
    generate_all_benchmarks,
)
from src.priority import get_priority_sorted_tasks
from src.scheduler import schedule_graphs, compute_deadlines
from src.energy_optimizer import optimize_energy
from src.visualization import (
    plot_energy_comparison,
    plot_energy_savings_pct,
    plot_schedule_gantt,
    print_schedule_summary,
)

OUTPUT_DIR = "output"


DEADLINE_FACTOR = 1.5  # Period = 1.5 * HEFT makespan (gives slack for DVFS)


def run_scheduling_pipeline(
    graphs: List[TaskGraph],
    system: HeterogeneousSystem,
    label: str = "",
    deadline_factor: float = DEADLINE_FACTOR,
) -> Tuple[Schedule, Schedule]:
    """
    Run the full scheduling pipeline (Parts 1-3).

    Returns: (schedule_before_dvfs, schedule_after_dvfs)
    """
    # Part 1: compute priorities
    priority_list, all_ranks, all_msg_prios = get_priority_sorted_tasks(
        graphs, system
    )

    # Part 2: schedule at max frequency
    schedule_base = schedule_graphs(
        graphs, system, priority_list, all_msg_prios
    )

    # Set deadlines based on actual combined schedule
    # (each graph's deadline = its completion time in the combined schedule * factor)
    for graph in graphs:
        actual_makespan = schedule_base.graph_makespan(graph.graph_id)
        graph.deadline = actual_makespan * deadline_factor

    # Part 3: DVFS energy optimization
    schedule_optimized = optimize_energy(schedule_base, graphs, system)

    if label:
        print_schedule_summary(schedule_base, system, f"{label} - Max Freq")
        print_schedule_summary(schedule_optimized, system, f"{label} - DVFS Optimized")

    return schedule_base, schedule_optimized


def phase1_demo():
    """
    Phase 1: Generate graphs and demonstrate Parts 1 & 2.
    Test with Gaussian Elimination (5,9 tasks) and Laplace (4,9 tasks).
    """
    print("\n" + "=" * 70)
    print("PHASE 1: Graph Generation + Part 1 (Priority) + Part 2 (Scheduling)")
    print("=" * 70)

    system = create_system(num_processors=4, num_gateways=4, seed=42)
    speed_factors = [p.speed_factor for p in system.processors]

    ge5 = generate_gaussian_elimination(
        matrix_size=3, num_processors=4, speed_factors=speed_factors,
        ccr=0.2, seed=100, graph_id=0,
    )
    ge9 = generate_gaussian_elimination(
        matrix_size=4, num_processors=4, speed_factors=speed_factors,
        ccr=0.2, seed=101, graph_id=1,
    )
    lap4 = generate_laplace(
        grid_size=2, num_processors=4, speed_factors=speed_factors,
        ccr=0.2, seed=102, graph_id=2,
    )
    lap9 = generate_laplace(
        grid_size=3, num_processors=4, speed_factors=speed_factors,
        ccr=0.2, seed=103, graph_id=3,
    )

    test_graphs = [
        (ge5, "GE(3) - 5 tasks"),
        (ge9, "GE(4) - 9 tasks"),
        (lap4, "Laplace(2x2) - 4 tasks"),
        (lap9, "Laplace(3x3) - 9 tasks"),
    ]

    for graph, desc in test_graphs:
        print(f"\n--- {desc} ---")
        print(f"  Tasks: {graph.num_tasks}, Edges: {len(graph.edges)}")
        print(f"  Entry tasks: {graph.entry_tasks()}")
        print(f"  Exit tasks: {graph.exit_tasks()}")

        sched_base, sched_opt = run_scheduling_pipeline(
            [graph], system, label=desc
        )

        gantt_path = os.path.join(OUTPUT_DIR, "phase1",
                                  f"gantt_{graph.name}_before.png")
        plot_schedule_gantt(sched_base, system,
                           f"Schedule (Max Freq): {desc}", gantt_path)

        gantt_path_opt = os.path.join(OUTPUT_DIR, "phase1",
                                      f"gantt_{graph.name}_after.png")
        plot_schedule_gantt(sched_opt, system,
                           f"Schedule (DVFS Optimized): {desc}", gantt_path_opt)


def phase2_specific_benchmarks():
    """
    Phase 2a: Run the algorithm with specific benchmarks:
    - Gaussian Elimination with 5 and 9 tasks
    - Laplace with 4 and 9 tasks
    """
    print("\n" + "=" * 70)
    print("PHASE 2a: Specific Benchmark Results (GE & Laplace)")
    print("=" * 70)

    system = create_system(num_processors=4, num_gateways=4, seed=42)
    speed_factors = [p.speed_factor for p in system.processors]

    configs = [
        ("GE-5", generate_gaussian_elimination(3, 4, speed_factors, 0.2, 200, 0)),
        ("GE-9", generate_gaussian_elimination(4, 4, speed_factors, 0.2, 201, 1)),
        ("Laplace-4", generate_laplace(2, 4, speed_factors, 0.2, 202, 2)),
        ("Laplace-9", generate_laplace(3, 4, speed_factors, 0.2, 203, 3)),
    ]

    results = {}
    for name, graph in configs:
        sched_base, sched_opt = run_scheduling_pipeline(
            [graph], system, label=name
        )
        e_before = sched_base.total_energy(system)
        e_after = sched_opt.total_energy(system)
        results[name] = (e_before, e_after)

    plot_energy_comparison(
        results,
        "Energy: GE & Laplace (4 cores, 4 GW, CCR=0.2)",
        os.path.join(OUTPUT_DIR, "phase2", "specific_benchmarks_energy.png"),
    )
    plot_energy_savings_pct(
        results,
        "Energy Savings: GE & Laplace (4 cores, 4 GW, CCR=0.2)",
        os.path.join(OUTPUT_DIR, "phase2", "specific_benchmarks_savings.png"),
    )


def phase2_energy_charts():
    """
    Phase 2b: Generate energy consumption charts for all configurations.

    Configurations:
    1. 4 cores, 4 gateways, CCR=0.2
    2. 8 cores, 4 gateways, CCR=0.2
    3. 4 cores, 8 gateways, CCR=0.2
    4. 8 cores, 8 gateways, CCR=0.2
    5. 4 cores, 4 gateways, CCR=0.5
    """
    print("\n" + "=" * 70)
    print("PHASE 2b: Energy Consumption Charts (All Configurations)")
    print("=" * 70)

    configurations = [
        (4, 4, 0.2, "4cores_4gw_ccr02"),
        (8, 4, 0.2, "8cores_4gw_ccr02"),
        (4, 8, 0.2, "4cores_8gw_ccr02"),
        (8, 8, 0.2, "8cores_8gw_ccr02"),
        # Required by the handout: 16 cores, 4 gateways, CCR=0.2
        (16, 4, 0.2, "16cores_4gw_ccr02"),
        (4, 4, 0.5, "4cores_4gw_ccr05"),
    ]

    for n_proc, n_gw, ccr, config_name in configurations:
        print(f"\n--- Config: {n_proc} cores, {n_gw} gateways, CCR={ccr} ---")

        system = create_system(
            num_processors=n_proc, num_gateways=n_gw, seed=42
        )
        speed_factors = [p.speed_factor for p in system.processors]

        benchmarks = {}
        gid = 0

        for ms in [3, 4, 5]:
            name = f"GE({ms})"
            g = generate_gaussian_elimination(
                ms, n_proc, speed_factors, ccr, seed=300 + gid, graph_id=gid,
            )
            benchmarks[name] = g
            gid += 1

        for gs in [2, 3, 4]:
            name = f"Laplace({gs}x{gs})"
            g = generate_laplace(
                gs, n_proc, speed_factors, ccr, seed=300 + gid, graph_id=gid,
            )
            benchmarks[name] = g
            gid += 1

        for nc, ns in [(3, 3), (4, 3)]:
            name = f"Stencil({nc}x{ns})"
            g = generate_stencil(
                nc, ns, n_proc, speed_factors, ccr, seed=300 + gid, graph_id=gid,
            )
            benchmarks[name] = g
            gid += 1

        for np_ in [2, 3]:
            name = f"Epigen({np_}p)"
            g = generate_epigenomics(
                np_, n_proc, speed_factors, ccr, seed=300 + gid, graph_id=gid,
            )
            benchmarks[name] = g
            gid += 1

        results = {}
        for name, graph in benchmarks.items():
            sched_base, sched_opt = run_scheduling_pipeline(
                [graph], system, label=f"{config_name}/{name}"
            )
            e_before = sched_base.total_energy(system)
            e_after = sched_opt.total_energy(system)
            results[name] = (e_before, e_after)

        title = f"Energy Consumption ({n_proc} cores, {n_gw} GW, CCR={ccr})"
        plot_energy_comparison(
            results, title,
            os.path.join(OUTPUT_DIR, "phase2", f"energy_{config_name}.png"),
        )
        plot_energy_savings_pct(
            results,
            f"Energy Savings (%) - {n_proc} cores, {n_gw} GW, CCR={ccr}",
            os.path.join(OUTPUT_DIR, "phase2", f"savings_{config_name}.png"),
        )

    print("\n--- Multi-Graph Scheduling Demo ---")
    system = create_system(num_processors=4, num_gateways=4, seed=42)
    speed_factors = [p.speed_factor for p in system.processors]

    multi_graphs = [
        generate_gaussian_elimination(4, 4, speed_factors, 0.2, 400, 0),
        generate_laplace(3, 4, speed_factors, 0.2, 401, 1),
        generate_stencil(3, 3, 4, speed_factors, 0.2, 402, 2),
        generate_epigenomics(2, 4, speed_factors, 0.2, 403, 3),
    ]

    sched_base, sched_opt = run_scheduling_pipeline(
        multi_graphs, system, label="Multi-Graph (4 DAGs together)"
    )

    plot_schedule_gantt(
        sched_base, system,
        "Multi-Graph Schedule (Max Freq)",
        os.path.join(OUTPUT_DIR, "phase2", "multi_graph_gantt_before.png"),
    )
    plot_schedule_gantt(
        sched_opt, system,
        "Multi-Graph Schedule (DVFS Optimized)",
        os.path.join(OUTPUT_DIR, "phase2", "multi_graph_gantt_after.png"),
    )

    results_multi = {
        "GE(4)": (
            sum(e.duration * system.processors[e.processor_id].power_total(e.frequency)
                for e in sched_base.task_entries.values() if e.graph_id == 0),
            sum(e.duration * system.processors[e.processor_id].power_total(e.frequency)
                for e in sched_opt.task_entries.values() if e.graph_id == 0),
        ),
        "Laplace(3x3)": (
            sum(e.duration * system.processors[e.processor_id].power_total(e.frequency)
                for e in sched_base.task_entries.values() if e.graph_id == 1),
            sum(e.duration * system.processors[e.processor_id].power_total(e.frequency)
                for e in sched_opt.task_entries.values() if e.graph_id == 1),
        ),
        "Stencil(3x3)": (
            sum(e.duration * system.processors[e.processor_id].power_total(e.frequency)
                for e in sched_base.task_entries.values() if e.graph_id == 2),
            sum(e.duration * system.processors[e.processor_id].power_total(e.frequency)
                for e in sched_opt.task_entries.values() if e.graph_id == 2),
        ),
        "Epigen(2p)": (
            sum(e.duration * system.processors[e.processor_id].power_total(e.frequency)
                for e in sched_base.task_entries.values() if e.graph_id == 3),
            sum(e.duration * system.processors[e.processor_id].power_total(e.frequency)
                for e in sched_opt.task_entries.values() if e.graph_id == 3),
        ),
    }

    plot_energy_comparison(
        results_multi,
        "Multi-Graph Energy (4 cores, 4 GW, CCR=0.2)",
        os.path.join(OUTPUT_DIR, "phase2", "multi_graph_energy.png"),
    )


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 70)
    print("Project 16: Energy-Aware Deadline-Aware Scheduling")
    print("for Multiple Task DAGs on Heterogeneous Systems")
    print("=" * 70)

    phase1_demo()

    phase2_specific_benchmarks()

    phase2_energy_charts()

    print("\n" + "=" * 70)
    print("All done! Charts saved to:", OUTPUT_DIR)
    print("=" * 70)


if __name__ == "__main__":
    main()
