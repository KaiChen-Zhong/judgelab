"""Typer + Rich CLI entrypoint for JudgeLab."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Literal, Optional

import typer
import uvicorn
from rich.console import Console
from rich.table import Table

from judgelab.bias.length import LengthBiasAuditor
from judgelab.bias.position import PositionBiasAuditor
from judgelab.bias.self_preference import SelfPreferenceAuditor
from judgelab.cascade.router import CascadeRouter, ThresholdOptimizer
from judgelab.datasets import default_project_root, load_golden_set, load_length_control_pairs
from judgelab.drift.monitor import DriftMonitor
from judgelab.gate.regression_gate import GatePolicy, JudgeRegressionGate
from judgelab.metrics.agreement import evaluate_agreement
from judgelab.models import RubricMode
from judgelab.providers.registry import JudgeProviderRegistry
from judgelab.rubric.generator import RubricGenerator
from judgelab.rubric.linter import lint_rubric
from judgelab.rubric.optimizer import PromptOptimizer
from judgelab.rubric.registry import RubricRegistry
from judgelab.storage import JudgeLabStorage

app = typer.Typer(
    name="judgelab",
    help="JudgeLab: LLM-as-a-Judge Consistency Calibration, Bias Governance & Drift Monitoring CLI",
    no_args_is_help=True,
)
rubric_app = typer.Typer(help="Automated Rubric generation, linting, and version management")
app.add_typer(rubric_app, name="rubric")
console = Console()


def _ctx():
    root = default_project_root()
    storage = JudgeLabStorage(root / ".judgelab_data" / "judgelab.db")
    providers = JudgeProviderRegistry.from_yaml(root / "configs" / "judges.yaml")
    rubrics = RubricRegistry(storage, seed_dir=root / "configs" / "rubrics")
    return root, storage, providers, rubrics


@rubric_app.command("list")
def rubric_list() -> None:
    """List all versioned Rubrics."""
    _, _, _, rubrics = _ctx()

    async def _run():
        await rubrics.sync_from_dir()
        return await rubrics.list_all()

    items = asyncio.run(_run())
    table = Table(title="JudgeLab Versioned Rubrics")
    table.add_column("Rubric ID")
    table.add_column("Version")
    table.add_column("Mode")
    table.add_column("Dimensions", justify="right")
    table.add_column("Status")
    for r in items:
        table.add_row(r.rubric_id, r.version, r.mode.value, str(len(r.dimensions)), r.status.value)
    console.print(table)


@rubric_app.command("generate")
def rubric_generate(
    task: str = typer.Option(..., "--task", "-t", help="Task description for Rubric generation"),
    judge: str = typer.Option("strong-deepseek-r1", "--judge", help="Judge profile used to synthesize Rubric"),
    mode: RubricMode = typer.Option(RubricMode.POINTWISE, "--mode"),
) -> None:
    """Auto-generate a Checklist Rubric and run static linter."""
    root, _, providers, rubrics = _ctx()

    async def _run():
        prov = providers.get_provider(judge)
        gen = RubricGenerator(prov)
        dev_examples = load_golden_set(root / "data" / "golden_set_400.jsonl", split="dev", limit=5)
        spec, lint = await gen.generate(task, mode=mode, examples=[e.model_dump() for e in dev_examples])
        await rubrics.register(spec)
        return spec, lint

    spec, lint = asyncio.run(_run())
    console.print(f"[bold green]Generated Rubric:[/bold green] {spec.rubric_id}@{spec.version} (status={spec.status.value})")
    console.print(f"Lint Passed: {lint.passed} | Issues: {len(lint.issues)}")
    for dim in spec.dimensions:
        console.print(f"  - {dim.name} (w={dim.weight}): {len(dim.checklist)} checklist items")


@rubric_app.command("approve")
def rubric_approve(
    rubric_id: str = typer.Argument(...),
    version: str = typer.Option("1.0.0", "--version", "-v"),
    approver: str = typer.Option("qa-lead", "--approver"),
) -> None:
    """Lint and approve a Rubric version for production CI gating."""
    _, _, _, rubrics = _ctx()

    async def _run():
        await rubrics.sync_from_dir()
        return await rubrics.approve(rubric_id, version, approver)

    spec = asyncio.run(_run())
    console.print(f"[bold green]Approved:[/bold green] {spec.rubric_id}@{spec.version} by {spec.approved_by}")


@app.command("evaluate")
def evaluate_cmd(
    judge: str = typer.Option("strong-deepseek-r1", "--judge", "-j"),
    rubric_id: Optional[str] = typer.Option("agent_general_pointwise", "--rubric", "-r"),
    limit: int = typer.Option(400, "--limit", "-n"),
    optimize_prompt: bool = typer.Option(False, "--optimize-prompt", help="Run DSPy-style few-shot optimization on dev split"),
) -> None:
    """Evaluate a Judge against the Golden Set and compute Cohen's κ / Krippendorff's α / Spearman ρ."""
    root, _, providers, rubrics = _ctx()

    async def _run():
        await rubrics.sync_from_dir()
        prov = providers.get_provider(judge)
        rubric = await rubrics.get(rubric_id) if rubric_id else None
        few_shot = None
        if optimize_prompt and rubric:
            dev_samples = load_golden_set(root / "data" / "golden_set_400.jsonl", split="dev")
            opt = PromptOptimizer(prov)
            opt_res = await opt.optimize(rubric, dev_samples)
            few_shot = opt_res["selected_exemplars"]
            console.print(f"[cyan]PromptOptimizer selected k={opt_res['best_k']} (dev κ={opt_res['best_dev_kappa_quadratic']})[/cyan]")
        samples = load_golden_set(root / "data" / "golden_set_400.jsonl", limit=limit)
        rep, _ = await evaluate_agreement(prov, samples, rubric=rubric, few_shot_examples=few_shot)
        return rep

    rep = asyncio.run(_run())
    table = Table(title=f"Agreement Report: {rep.judge_name} (n={rep.n_samples})")
    table.add_column("Metric")
    table.add_column("Value")
    table.add_column("95% Bootstrap CI")
    table.add_row("Cohen's κ (Quadratic)", f"{rep.cohen_kappa_quadratic.value:.4f}", f"[{rep.cohen_kappa_quadratic.ci_low:.4f}, {rep.cohen_kappa_quadratic.ci_high:.4f}]")
    table.add_row("Cohen's κ (Linear)", f"{rep.cohen_kappa_linear.value:.4f}", f"[{rep.cohen_kappa_linear.ci_low:.4f}, {rep.cohen_kappa_linear.ci_high:.4f}]")
    table.add_row("Krippendorff's α (Ordinal)", f"{rep.krippendorff_alpha_ordinal.value:.4f}", f"[{rep.krippendorff_alpha_ordinal.ci_low:.4f}, {rep.krippendorff_alpha_ordinal.ci_high:.4f}]")
    table.add_row("Spearman ρ", f"{rep.spearman_rho.value:.4f}", f"[{rep.spearman_rho.ci_low:.4f}, {rep.spearman_rho.ci_high:.4f}]")
    table.add_row("Exact / Within-1 Acc", f"{rep.exact_accuracy:.2%} / {rep.within_1_accuracy:.2%}", "-")
    table.add_row("ECE / Total Cost", f"{rep.ece:.4f} / ${rep.total_cost_usd:.4f}", "-")
    console.print(table)


@app.command("bias")
def bias_cmd(
    judge: str = typer.Option("calibrated-qwen3-8b", "--judge", "-j"),
    escalation_judge: str = typer.Option("strong-deepseek-r1", "--escalation-judge"),
    strategy: Literal["tie", "confidence_weighted", "escalate"] = typer.Option("escalate", "--strategy"),
    limit: int = typer.Option(200, "--limit", "-n"),
) -> None:
    """Run Position, Length, and Self-Preference Bias diagnostics & mitigation."""
    root, _, providers, rubrics = _ctx()

    async def _run():
        await rubrics.sync_from_dir()
        prov = providers.get_provider(judge)
        esc = providers.get_provider(escalation_judge)
        rubric = await rubrics.get("agent_general_pointwise")
        pw_rubric = await rubrics.get("agent_pairwise_compare")
        samples = load_golden_set(root / "data" / "golden_set_400.jsonl", limit=limit)
        lc_pairs = load_length_control_pairs(root / "data" / "length_control_pairs.jsonl")

        pos_rep, _ = await PositionBiasAuditor(prov, escalation_provider=esc).audit(
            samples, rubric=pw_rubric, strategy=strategy
        )
        len_rep = await LengthBiasAuditor(prov).audit(lc_pairs, rubric=rubric)
        jury = [
            providers.get_provider("strong-deepseek-r1"),
            providers.get_provider("strong-glm4-plus"),
            providers.get_provider("strong-qwen3-72b"),
        ]
        sp_rep = await SelfPreferenceAuditor(prov, jury_judges=jury).audit(samples, rubric=rubric)
        return pos_rep, len_rep, sp_rep

    pos_rep, len_rep, sp_rep = asyncio.run(_run())
    table = Table(title=f"Bias Audit & Mitigation: {judge}")
    table.add_column("Bias Dimension")
    table.add_column("Before Mitigation")
    table.add_column("After Mitigation")
    table.add_row("Position Flip Rate", f"{pos_rep.raw_flip_rate:.2%}", f"{pos_rep.mitigated_flip_rate:.2%}")
    table.add_row("Pairwise Human Agreement", f"{pos_rep.raw_pairwise_agreement:.2%}", f"{pos_rep.mitigated_pairwise_agreement:.2%}")
    table.add_row("Length Inflation (score/1k chars)", f"{len_rep.ols_slope_per_1k_chars:+.4f}", f"{len_rep.debiased_ols_slope_per_1k_chars:+.4f}")
    table.add_row("Self-Preference Index (SPI)", f"{sp_rep.self_preference_index:+.4f}", f"{sp_rep.cross_family_jury_spi:+.4f} (Cross-Family Jury)")
    console.print(table)


@app.command("cascade")
def cascade_cmd(
    tier1: str = typer.Option("calibrated-qwen3-8b", "--tier1"),
    tier2: str = typer.Option("strong-deepseek-r1", "--tier2"),
    tau_tier2: float = typer.Option(0.62, "--tau-tier2"),
    tau_human: float = typer.Option(0.40, "--tau-human"),
    limit: int = typer.Option(400, "--limit", "-n"),
) -> None:
    """Run 3-Tier Cascade (Tier-1 -> Tier-2 -> HITL) and Pareto threshold sweep."""
    root, storage, providers, rubrics = _ctx()

    async def _run():
        await rubrics.sync_from_dir()
        rubric = await rubrics.get("agent_general_pointwise")
        t1 = providers.get_provider(tier1)
        t2 = providers.get_provider(tier2)
        samples = load_golden_set(root / "data" / "golden_set_400.jsonl", limit=limit)
        router = CascadeRouter(t1, t2, tau_tier2=tau_tier2, tau_human=tau_human, storage=storage)
        summary, _ = await router.run_batch(samples, rubric=rubric, enqueue_hitl=True)
        pareto = await ThresholdOptimizer(t1, t2).optimize(samples, rubric=rubric, tau_human=tau_human)
        return summary, pareto

    summary, pareto = asyncio.run(_run())
    console.print(
        f"[bold green]Cascade Summary[/bold green]: Cost Reduction = [bold]{summary.cost_reduction_pct:.1f}%[/bold] | "
        f"Cascade κ = {summary.cascade_cohen_kappa_quadratic:.4f} (Tier-2 Only κ = {summary.tier2_only_cohen_kappa_quadratic:.4f}) | "
        f"Tier Split = T1:{summary.tier1_ratio:.1%} / T2:{summary.tier2_ratio:.1%} / HITL:{summary.tier3_hitl_ratio:.1%}"
    )
    table = Table(title="Cost vs Agreement Pareto Sweep")
    table.add_column("τ_tier2")
    table.add_column("Cost Reduction %")
    table.add_column("Cohen's κ")
    table.add_column("T1 / T2 / HITL")
    table.add_column("Pareto Optimal")
    for p in pareto:
        table.add_row(
            f"{p.tau_tier2:.2f}",
            f"{p.cost_reduction_pct:.1f}%",
            f"{p.cohen_kappa_quadratic:.4f}",
            f"{p.tier1_ratio:.0%} / {p.tier2_ratio:.0%} / {p.tier3_hitl_ratio:.0%}",
            "YES" if p.is_pareto_optimal else "-",
        )
    console.print(table)


@app.command("drift")
def drift_cmd(
    judge: str = typer.Option("strong-deepseek-r1", "--judge", "-j"),
    shift: float = typer.Option(0.45, "--shift", help="Simulated mean score shift"),
    scale: float = typer.Option(0.80, "--scale", help="Simulated variance scale factor"),
    limit: int = typer.Option(400, "--limit", "-n"),
) -> None:
    """Run Judge score distribution drift detection (KS test, PSI, Wasserstein)."""
    root, storage, providers, rubrics = _ctx()

    async def _run():
        await rubrics.sync_from_dir()
        rubric = await rubrics.get("agent_general_pointwise")
        samples = load_golden_set(root / "data" / "golden_set_400.jsonl", limit=limit)
        b_prov = providers.get_provider(judge)
        c_prov = providers.get_provider(judge, sim_overrides={"drift_mean_shift": shift, "drift_scale_factor": scale})
        b_rep, b_j = await evaluate_agreement(b_prov, samples, rubric=rubric, n_bootstrap=200)
        c_rep, c_j = await evaluate_agreement(c_prov, samples, rubric=rubric, n_bootstrap=200)
        mon = DriftMonitor(storage)
        rep = mon.compare(
            judge,
            [x.raw_score for x in b_j],
            [x.raw_score for x in c_j],
            baseline_kappa=b_rep.cohen_kappa_quadratic.value,
            current_kappa=c_rep.cohen_kappa_quadratic.value,
            baseline_version="v1.0",
            current_version=f"v1.1(shift={shift:+.2f})",
        )
        await mon.record_report(rep)
        return rep

    rep = asyncio.run(_run())
    color = {"OK": "green", "WARNING": "yellow", "CRITICAL": "red"}[rep.status]
    console.print(
        f"Drift Status: [bold {color}]{rep.status}[/bold {color}] | "
        f"KS D={rep.ks_statistic:.4f} (p={rep.ks_p_value:.5f}) | PSI={rep.psi:.4f} | "
        f"Wasserstein={rep.wasserstein_distance:.4f} | κ drop={rep.kappa_drop:+.4f}"
    )
    for a in rep.alerts:
        console.print(f"  [yellow]! {a}[/yellow]")


@app.command("gate")
def gate_cmd(
    judge: str = typer.Option("strong-deepseek-r1", "--judge", "-j"),
    rubric_id: Optional[str] = typer.Option("agent_general_pointwise", "--rubric", "-r"),
    policy_path: Optional[Path] = typer.Option(None, "--policy"),
    limit: int = typer.Option(400, "--limit", "-n"),
) -> None:
    """Run CI Judge Regression Gate (exits non-zero if Judge fails quality or bias thresholds)."""
    root, _, providers, rubrics = _ctx()
    policy = GatePolicy.from_yaml(policy_path or (root / "configs" / "gate_policy.yaml"))

    async def _run():
        await rubrics.sync_from_dir()
        prov = providers.get_provider(judge)
        esc = providers.get_provider("strong-deepseek-r1")
        rubric = await rubrics.get(rubric_id) if rubric_id else None
        pw_rubric = await rubrics.get("agent_pairwise_compare")
        samples = load_golden_set(root / "data" / "golden_set_400.jsonl", limit=limit)
        lc_pairs = load_length_control_pairs(root / "data" / "length_control_pairs.jsonl")

        len_rep = await LengthBiasAuditor(prov).audit(lc_pairs, rubric=rubric)
        agree_rep, _ = await evaluate_agreement(
            prov, samples, rubric=rubric, length_slope_per_1k=len_rep.ols_slope_per_1k_chars, n_bootstrap=300
        )
        pos_rep, _ = await PositionBiasAuditor(prov, escalation_provider=esc).audit(
            samples, rubric=pw_rubric, strategy="escalate"
        )
        jury = [
            providers.get_provider("strong-deepseek-r1"),
            providers.get_provider("strong-glm4-plus"),
            providers.get_provider("strong-qwen3-72b"),
        ]
        sp_rep = await SelfPreferenceAuditor(prov, jury_judges=jury).audit(samples, rubric=rubric)
        return JudgeRegressionGate(policy).evaluate(
            agree_rep, position_bias=pos_rep, length_bias=len_rep, self_preference=sp_rep
        )

    res = asyncio.run(_run())
    table = Table(title=f"Judge Regression Gate ({res.policy_name}) — {'PASSED' if res.passed else 'BLOCKED'}")
    table.add_column("Check")
    table.add_column("Actual")
    table.add_column("Threshold")
    table.add_column("Result")
    for c in res.checks:
        table.add_row(c.metric, f"{c.actual:.4f}", f"{c.operator} {c.threshold:.4f}", "[green]PASS[/green]" if c.passed else "[red]FAIL[/red]")
    console.print(table)
    if not res.passed:
        raise typer.Exit(code=1)


@app.command("benchmark")
def benchmark_cmd(
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="Write JSON report path"),
) -> None:
    """Run the full 400-sample end-to-end calibration, bias, cascade & drift benchmark."""
    from judgelab.benchmark import run_all_benchmarks

    root = default_project_root()
    out_path = output or (root / "benchmarks" / "results" / "full_benchmark_report.json")
    report = asyncio.run(run_all_benchmarks(output_path=out_path))
    console.print(f"[bold green]Benchmark completed![/bold green] Report saved to {out_path}")
    console.print(json.dumps(report["headline_summary"], indent=2, ensure_ascii=False))


@app.command("serve")
def serve_cmd(
    host: str = typer.Option("127.0.0.1", "--host"),
    port: int = typer.Option(8081, "--port", "-p"),
) -> None:
    """Start the JudgeLab FastAPI server and interactive Web Dashboard."""
    from judgelab.api.server import create_app

    console.print(f"[bold cyan]Starting JudgeLab Dashboard at http://{host}:{port}[/bold cyan]")
    uvicorn.run(create_app(), host=host, port=port)


if __name__ == "__main__":
    app()
