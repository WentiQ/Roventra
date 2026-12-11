"""Tests for Phase 7 baselines, comparative evaluation, and reporting (M7.1-M7.16)."""

from pathlib import Path

from roventra.agents.evaluation import (
    ExperimentConfig,
    compare_all_agents,
    generate_markdown_report,
    plot_comparison_charts,
)


def test_compare_all_agents_runs_across_explored_and_unseen_environments() -> None:
    """All three agents should run cleanly across explored and unseen environments."""
    config = ExperimentConfig(dt=0.4, max_steps=25, target_places=3, odometry_seed=42)
    metrics = compare_all_agents(config=config)

    # 4 environments x 3 agents = 12 evaluation records
    assert len(metrics) == 12
    env_names = {m.environment_name for m in metrics}
    assert {"corridor_maze", "pillar_field", "unseen_zigzag", "unseen_chambers"} == env_names

    qraezev_metrics = [m for m in metrics if m.agent_name == "Qraezev"]
    reactive_metrics = [m for m in metrics if m.agent_name == "Reactive"]
    assert all(m.prediction_accuracy is not None for m in qraezev_metrics)
    assert all(m.memory_items_count > 0 for m in qraezev_metrics)
    assert all(m.memory_items_count == 0 for m in reactive_metrics)


def test_plot_and_report_generation(tmp_path: Path) -> None:
    """plot_comparison_charts and generate_markdown_report should produce valid outputs."""
    config = ExperimentConfig(dt=0.4, max_steps=15, target_places=2, odometry_seed=7)
    metrics = compare_all_agents(config=config)

    chart_path = plot_comparison_charts(metrics, tmp_path / "comparison.png")
    report_path = generate_markdown_report(
        metrics,
        tmp_path / "report.md",
        json_path=tmp_path / "results.json",
    )

    assert chart_path.exists() and chart_path.stat().st_size > 0
    assert report_path.exists() and "Qraezev" in report_path.read_text(encoding="utf-8")
    assert (tmp_path / "results.json").exists()
