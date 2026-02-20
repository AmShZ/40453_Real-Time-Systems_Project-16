"""
Visualization module for energy consumption charts and schedule analysis.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple
from src.models import HeterogeneousSystem, Schedule


def plot_energy_comparison(
    results: Dict[str, Tuple[float, float]],
    title: str,
    save_path: str,
) -> None:
    """
    Plot grouped bar chart comparing energy before and after DVFS optimization.

    Args:
        results: {benchmark_name: (energy_before, energy_after)}
        title: Chart title
        save_path: File path to save the chart
    """
    benchmarks = list(results.keys())
    before = [results[b][0] for b in benchmarks]
    after = [results[b][1] for b in benchmarks]

    x = np.arange(len(benchmarks))
    width = 0.35

    fig, ax = plt.subplots(figsize=(12, 6))

    bars1 = ax.bar(x - width / 2, before, width, label='Max Frequency (Part 2)',
                   color='#e74c3c', alpha=0.85, edgecolor='black', linewidth=0.5)
    bars2 = ax.bar(x + width / 2, after, width, label='DVFS Optimized (Part 3)',
                   color='#2ecc71', alpha=0.85, edgecolor='black', linewidth=0.5)

    ax.set_xlabel('Benchmark Topology', fontsize=12, fontweight='bold')
    ax.set_ylabel('Energy Consumption (normalized)', fontsize=12, fontweight='bold')
    ax.set_title(title, fontsize=14, fontweight='bold', pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(benchmarks, rotation=25, ha='right', fontsize=10)
    ax.legend(fontsize=11, loc='upper right')
    ax.grid(axis='y', alpha=0.3, linestyle='--')

    for bar in bars1:
        height = bar.get_height()
        ax.annotate(f'{height:.1f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=8)
    for bar in bars2:
        height = bar.get_height()
        ax.annotate(f'{height:.1f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=8)

    fig.tight_layout()
    os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved chart: {save_path}")


def plot_energy_savings_pct(
    results: Dict[str, Tuple[float, float]],
    title: str,
    save_path: str,
) -> None:
    """
    Plot percentage energy savings for each benchmark.
    """
    benchmarks = list(results.keys())
    savings_pct = []
    for b in benchmarks:
        before, after = results[b]
        if before > 0:
            pct = (before - after) / before * 100
        else:
            pct = 0.0
        savings_pct.append(pct)

    fig, ax = plt.subplots(figsize=(12, 6))

    colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(benchmarks)))
    bars = ax.bar(range(len(benchmarks)), savings_pct, color=colors,
                  edgecolor='black', linewidth=0.5)

    ax.set_xlabel('Benchmark Topology', fontsize=12, fontweight='bold')
    ax.set_ylabel('Energy Savings (%)', fontsize=12, fontweight='bold')
    ax.set_title(title, fontsize=14, fontweight='bold', pad=15)
    ax.set_xticks(range(len(benchmarks)))
    ax.set_xticklabels(benchmarks, rotation=25, ha='right', fontsize=10)
    ax.grid(axis='y', alpha=0.3, linestyle='--')

    for bar, pct in zip(bars, savings_pct):
        ax.annotate(f'{pct:.1f}%',
                    xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=9, fontweight='bold')

    fig.tight_layout()
    os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved chart: {save_path}")


def plot_schedule_gantt(
    schedule: Schedule,
    system: HeterogeneousSystem,
    title: str,
    save_path: str,
) -> None:
    """
    Plot a Gantt chart of the schedule showing tasks on processors.
    Color intensity indicates frequency level.
    """
    fig, ax = plt.subplots(figsize=(14, max(4, system.num_processors * 0.8)))

    cmap = plt.cm.RdYlGn
    y_labels = []

    for proc_id in range(system.num_processors):
        tasks = schedule.processor_tasks(proc_id)
        y_labels.append(f'P{proc_id}')

        for entry in tasks:
            color = cmap(1.0 - entry.frequency)
            ax.barh(
                proc_id, entry.duration, left=entry.start_time,
                height=0.6, color=color, edgecolor='black', linewidth=0.5,
            )
            if entry.duration > 2:
                ax.text(
                    entry.start_time + entry.duration / 2, proc_id,
                    f'G{entry.graph_id}T{entry.task_id}\nf={entry.frequency:.1f}',
                    ha='center', va='center', fontsize=6,
                )

    ax.set_yticks(range(system.num_processors))
    ax.set_yticklabels(y_labels)
    ax.set_xlabel('Time (ms)', fontsize=11)
    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.grid(axis='x', alpha=0.3, linestyle='--')

    fig.tight_layout()
    os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved chart: {save_path}")


def print_schedule_summary(
    schedule: Schedule,
    system: HeterogeneousSystem,
    label: str = "",
) -> None:
    """Print a summary of the schedule."""
    print(f"\n{'='*60}")
    print(f"Schedule Summary: {label}")
    print(f"{'='*60}")
    print(f"  Makespan:       {schedule.makespan():.2f} ms")
    print(f"  Total Energy:   {schedule.total_energy(system):.2f}")
    print(f"  Tasks:          {len(schedule.task_entries)}")
    print(f"  Messages:       {len(schedule.message_entries)}")

    for proc_id in range(system.num_processors):
        tasks = schedule.processor_tasks(proc_id)
        if tasks:
            utilization = sum(t.duration for t in tasks) / schedule.makespan() * 100
            freqs = [t.frequency for t in tasks]
            avg_freq = np.mean(freqs) if freqs else 1.0
            print(f"  Proc {proc_id}: {len(tasks)} tasks, "
                  f"util={utilization:.1f}%, avg_freq={avg_freq:.2f}")
    print(f"{'='*60}\n")
