"""Production Typer + Rich CLI entrypoint for JudgeLab."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Literal, Optional

import typer
import uvicorn
from rich.console import Console
from rich.table import Table

from judgelab.benchmarks_io import (
    export_golden_jsonl,
    import_helpsteer2,
    import_mt_bench_human,
    import_rewardbench,
)
from judgelab.bias.length import LengthBiasAuditor
from judgelab.bias.position import PositionBiasAuditor
from judgelab.bias.self_preference import SelfPreferenceAuditor
from judgelab.cascade.router import CascadeRouter, ThresholdOptimizer
from judgelab.datasets import default_project_root, load_golden_set, load_length_control_pairs
from judgelab.drift.monitor import DriftMonitor
from judgelab.gate.regression_gate import GatePolicy, JudgeRegressionGate
from judgelab.metrics.agreement import evaluate_agreement
from judgelab.metrics.bad_cases import analyze_bad_cases, render_bad_case_markdown
from judgelab.metrics.calibration import ConfidenceCalibrator
from judgelab.models import RubricMode
from judgelab.providers.registry import JudgeProviderRegistry
from judgelab.rubric.generator import RubricGenerator
from judgelab.rubric.optimizer import PromptOptimizer
from judgelab.rubric.registry import RubricRegistry
from judgelab.shadow.runner import ShadowModeRunner
from judgelab.storage import JudgeLabStorage

app = typer.Typer(
    name="judgelab",
    help="JudgeLab: Production LLM-as-a-Judge Calibration, Bias Governance, Shadow Rollout & Drift Monitoring CLI",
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
    judge: str = typer.Option("strong-deepseek-r1", "--judge"),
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


@app.command("import-benchmark")
def import_benchmark_cmd(
    source: Literal["mt_bench", "rewardbench", "helpsteer2"] = typer.Option(..., "--source", "-s"),
    input_path: Path = typer.Option(..., "--input", "-i", exists=True),
    output_path: Path = typer.Option(..., "--output", "-o"),
    limit: Optional[int] = typer.Option(None, "--limit", "-n"),
) -> None:
    """Import real public human-annotated LLM-Judge benchmarks (MT-Bench / RewardBench / HelpSteer2) into Golden Set JSONL."""
    if source == "mt_bench":
        samples = import_mt_bench_human(input_path, limit=limit)
    elif source == "rewardbench":
        samples = import_rewardbench(input_path, limit=limit)
    else:
        samples = import_helpsteer2(input_path, limit=limit)
    saved = export_golden_jsonl(samples, output_path)
    console.print(f"[bold green]Imported {len(samples)} samples from {source}[/bold green] -> {saved}")


@app.command("evaluate")
def evaluate_cmd(
    judge: str = typer.Option("strong-deepseek-r1", "--judge", "-j"),
    rubric_id: Optional[str] = typer.Option("agent_general_pointwise", "--rubric", "-r"),
    dataset: Optional[Path] = typer.Option(None, "--dataset", "-d", help="Custom Golden Set JSONL path"),
    limit: int = typer.Option(400, "--limit", "-n"),
    concurrency: int = typer.Option(16, "--concurrency", "-c"),
    use_cache: bool = typer.Option(True, "--cache/--no-cache"),
    run_id: Optional[str] = typer.Option(None, "--run-id", help="Checkpoint run ID for crash-safe resume"),
    optimize_prompt: bool = typer.Option(False, "--optimize-prompt"),
) -> None:
    """Concurrently evaluate a Judge against the Golden Set with caching, checkpoint resume & telemetry."""
    root, storage, providers, rubrics = _ctx()

    async def _run():
        await rubrics.sync_from_dir()
        prov = providers.get_provider(judge)
        rubric = await rubrics.get(rubric_id) if rubric_id else None
        ds_path = dataset or (root / "data" / "golden_set_400.jsonl")
        few_shot = None
        if optimize_prompt and rubric:
            dev_samples = load_golden_set(ds_path, split="dev")
            opt_res = await PromptOptimizer(prov).optimize(rubric, dev_samples)
            few_shot = opt_res["selected_exemplars"]
            console.print(f"[cyan]PromptOptimizer selected k={opt_res['best_k']} (dev κ={opt_res['best_dev_kappa_quadratic']})[/cyan]")
        samples = load_golden_set(ds_path, limit=limit)
        rep, _ = await evaluate_agreement(
            prov,
            samples,
            rubric=rubric,
            few_shot_examples=few_shot,
            max_concurrency=concurrency,
            storage=storage,
            use_cache=use_cache,
            run_id=run_id,
        )
        return rep

    rep = asyncio.run(_run())
    table = Table(title=f"Agreement & Telemetry: {rep.judge_name} (valid={rep.n_valid}/{rep.n_samples})")
    table.add_column("Metric")
    table.add_column("Value")
    table.add_column("Detail / 95% CI")
    table.add_row("Cohen's κ (Quadratic)", f"{rep.cohen_kappa_quadratic.value:.4f}", f"[{rep.cohen_kappa_quadratic.ci_low:.4f}, {rep.cohen_kappa_quadratic.ci_high:.4f}]")
    table.add_row("Human Quadratic κ Ceiling", f"{rep.human_quadratic_kappa_ceiling or 0:.4f}", f"Human Fleiss' κ={rep.human_inter_rater_fleiss_kappa}")
    table.add_row("Krippendorff's α (Ordinal)", f"{rep.krippendorff_alpha_ordinal.value:.4f}", f"[{rep.krippendorff_alpha_ordinal.ci_low:.4f}, {rep.krippendorff_alpha_ordinal.ci_high:.4f}]")
    table.add_row("Spearman ρ", f"{rep.spearman_rho.value:.4f}", f"[{rep.spearman_rho.ci_low:.4f}, {rep.spearman_rho.ci_high:.4f}]")
    table.add_row("Exact / Within-1 Acc", f"{rep.exact_accuracy:.2%} / {rep.within_1_accuracy:.2%}", f"MAE={rep.mae:.4f}, ECE={rep.ece:.4f}")
    table.add_row("Cache Hit / Parse Fail (DLQ)", f"{rep.telemetry.cache_hit_rate:.1%} / {rep.telemetry.parse_failure_rate:.2%}", f"DLQ={rep.telemetry.dlq_count}, Resumed={rep.telemetry.resumed_from_checkpoint}")
    table.add_row("P95 Latency / QPS / Cost", f"{rep.telemetry.latency_p95_ms:.1f}ms / {rep.telemetry.throughput_qps:.1f}", f"${rep.total_cost_usd:.4f} (${rep.telemetry.cost_per_1k_evals_usd:.3f}/1k)")
    console.print(table)


@app.command("bias")
def bias_cmd(
    judge: str = typer.Option("calibrated-qwen3-8b", "--judge", "-j"),
    escalation_judge: str = typer.Option("strong-deepseek-r1", "--escalation-judge"),
    strategy: Literal["tie", "confidence_weighted", "escalate"] = typer.Option("escalate", "--strategy"),
    limit: int = typer.Option(200, "--limit", "-n"),
) -> None:
    """Run Position, 5-Fold OOS Length, and Self-Preference Bias diagnostics & mitigation."""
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
        len_rep = await LengthBiasAuditor(prov).audit(lc_pairs, rubric=rubric, cv_folds=5)
        jury = [
            providers.get_provider("strong-deepseek-r1"),
            providers.get_provider("strong-glm4-plus"),
            providers.get_provider("strong-qwen3-72b"),
        ]
        sp_rep = await SelfPreferenceAuditor(prov, jury_judges=jury).audit(samples, rubric=rubric)
        return pos_rep, len_rep, sp_rep

    pos_rep, len_rep, sp_rep = asyncio.run(_run())
    table = Table(title=f"Bias Audit & OOS Mitigation: {judge}")
    table.add_column("Bias Dimension")
    table.add_column("Before Mitigation")
    table.add_column("After Mitigation (OOS)")
    table.add_row("Position Flip Rate", f"{pos_rep.raw_flip_rate:.2%}", f"{pos_rep.mitigated_flip_rate:.2%}")
    table.add_row("Pairwise Human Agreement", f"{pos_rep.raw_pairwise_agreement:.2%}", f"{pos_rep.mitigated_pairwise_agreement:.2%}")
    table.add_row("Length Slope (5-Fold OOS)", f"{len_rep.ols_slope_per_1k_chars:+.4f}", f"{len_rep.debiased_ols_slope_per_1k_chars:+.4f} (std={len_rep.oos_slope_std})")
    table.add_row("Self-Preference Index (SPI)", f"{sp_rep.self_preference_index:+.4f}", f"{sp_rep.cross_family_jury_spi:+.4f} (Cross-Family Jury)")
    console.print(table)


@app.command("cascade")
def cascade_cmd(
    tier1: str = typer.Option("calibrated-qwen3-8b", "--tier1"),
    tier2: str = typer.Option("strong-deepseek-r1", "--tier2"),
    tau_tier2: float = typer.Option(0.62, "--tau-tier2"),
    tau_human: float = typer.Option(0.42, "--tau-human"),
    limit: int = typer.Option(400, "--limit", "-n"),
) -> None:
    """Run concurrent 3-Tier Cascade (Tier-1 -> Tier-2 -> HITL) and Pareto threshold sweep."""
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
        f"Split = T1:{summary.tier1_ratio:.1%} / T2:{summary.tier2_ratio:.1%} / HITL:{summary.tier3_hitl_ratio:.1%}"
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


@app.command("shadow")
def shadow_cmd(
    prod: str = typer.Option("calibrated-qwen3-8b", "--prod"),
    shadow: str = typer.Option("strong-deepseek-r1", "--shadow"),
    limit: int = typer.Option(200, "--limit", "-n"),
) -> None:
    """Run Shadow Mode rollout comparing Production Judge vs Candidate Shadow Judge."""
    root, storage, providers, rubrics = _ctx()

    async def _run():
        await rubrics.sync_from_dir()
        rubric = await rubrics.get("agent_general_pointwise")
        samples = load_golden_set(root / "data" / "golden_set_400.jsonl", limit=limit)
        runner = ShadowModeRunner(providers.get_provider(prod), providers.get_provider(shadow), storage=storage)
        return await runner.run(samples, prod_rubric=rubric, shadow_rubric=rubric)

    rep = asyncio.run(_run())
    console.print(
        f"[bold cyan]Shadow Recommendation:[/bold cyan] {rep.recommendation} | "
        f"Prod-Shadow κ={rep.prod_shadow_kappa_quadratic:.4f} | "
        f"Gate Flip Rate={rep.gate_flip_rate:.2%} (P->F:{rep.pass_to_fail_count}, F->P:{rep.fail_to_pass_count}) | "
        f"HITL Routed={rep.routed_to_hitl_count}"
    )


@app.command("calibrate")
def calibrate_cmd(
    judge: str = typer.Option("calibrated-qwen3-8b", "--judge", "-j"),
    method: Literal["platt_scaling", "temperature_scaling"] = typer.Option("platt_scaling", "--method"),
) -> None:
    """Fit Platt/Temperature scaling on Dev split and measure OOS ECE reduction on Test split."""
    root, storage, providers, rubrics = _ctx()

    async def _run():
        await rubrics.sync_from_dir()
        rubric = await rubrics.get("agent_general_pointwise")
        prov = providers.get_provider(judge)
        dev = load_golden_set(root / "data" / "golden_set_400.jsonl", split="dev")
        test = load_golden_set(root / "data" / "golden_set_400.jsonl", split="test")
        _, dj = await evaluate_agreement(prov, dev, rubric=rubric, n_bootstrap=50, storage=storage)
        _, tj = await evaluate_agreement(prov, test, rubric=rubric, n_bootstrap=50, storage=storage)
        dm = {s.sample_id: s.human_score_a for s in dev}
        tm = {s.sample_id: s.human_score_a for s in test}
        return ConfidenceCalibrator(method=method).fit_and_evaluate(
            [j.confidence for j in dj],
            [1 if j.score == dm[j.sample_id] else 0 for j in dj],
            [j.confidence for j in tj],
            [1 if j.score == tm[j.sample_id] else 0 for j in tj],
        )

    rep = asyncio.run(_run())
    console.print(
        f"[bold green]Calibration ({rep.method}):[/bold green] "
        f"Raw ECE={rep.raw_ece:.4f} -> Calibrated ECE={rep.calibrated_ece:.4f} "
        f"(Reduction={rep.ece_reduction_pct:.1f}%) | Brier {rep.raw_brier:.4f} -> {rep.calibrated_brier:.4f}"
    )


@app.command("bad-cases")
def bad_cases_cmd(
    output: Optional[Path] = typer.Option(None, "--output", "-o"),
) -> None:
    """Generate automated Bad Case Root-Cause Post-Mortem comparing Baseline vs Calibrated Judge."""
    root, storage, providers, rubrics = _ctx()

    async def _run():
        await rubrics.sync_from_dir()
        rubric = await rubrics.get("agent_general_pointwise")
        samples = load_golden_set(root / "data" / "golden_set_400.jsonl")
        base_p = providers.get_provider("baseline-uncalibrated")
        cal_p = providers.get_provider("strong-deepseek-r1")
        _, bj = await evaluate_agreement(base_p, samples, rubric=None, n_bootstrap=50, storage=storage)
        _, cj = await evaluate_agreement(cal_p, samples, rubric=rubric, n_bootstrap=50, storage=storage)
        b_sum = analyze_bad_cases(base_p.name, base_p.model_family, samples, bj)
        c_sum = analyze_bad_cases(cal_p.name, cal_p.model_family, samples, cj)
        out = output or (root / "benchmarks" / "results" / "bad_case_analysis.md")
        render_bad_case_markdown(b_sum, c_sum, output_path=out)
        return b_sum, c_sum, out

    b_sum, c_sum, out = asyncio.run(_run())
    console.print(
        f"[bold green]Bad Case Report Saved:[/bold green] {out} | "
        f"Severe Bad Case Rate: {b_sum.severe_bad_case_rate:.2%} -> {c_sum.severe_bad_case_rate:.2%}"
    )


@app.command("drift")
def drift_cmd(
    judge: str = typer.Option("strong-deepseek-r1", "--judge", "-j"),
    shift: float = typer.Option(0.45, "--shift"),
    scale: float = typer.Option(0.80, "--scale"),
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
        b_rep, b_j = await evaluate_agreement(b_prov, samples, rubric=rubric, n_bootstrap=150)
        c_rep, c_j = await evaluate_agreement(c_prov, samples, rubric=rubric, n_bootstrap=150)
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


@app.command("gate")
def gate_cmd(
    judge: str = typer.Option("strong-deepseek-r1", "--judge", "-j"),
    rubric_id: Optional[str] = typer.Option("agent_general_pointwise", "--rubric", "-r"),
    policy_path: Optional[Path] = typer.Option(None, "--policy"),
    limit: int = typer.Option(400, "--limit", "-n"),
) -> None:
    """Run CI Judge Regression Gate (exits non-zero if Judge fails quality or bias thresholds)."""
    root, storage, providers, rubrics = _ctx()
    policy = GatePolicy.from_yaml(policy_path or (root / "configs" / "gate_policy.yaml"))

    async def _run():
        await rubrics.sync_from_dir()
        prov = providers.get_provider(judge)
        esc_name = "strong-qwen3-72b" if judge == "strong-deepseek-r1" else "strong-deepseek-r1"
        esc = providers.get_provider(esc_name)
        rubric = await rubrics.get(rubric_id) if rubric_id else None
        pw_rubric = await rubrics.get("agent_pairwise_compare")
        samples = load_golden_set(root / "data" / "golden_set_400.jsonl", limit=limit)
        lc_pairs = load_length_control_pairs(root / "data" / "length_control_pairs.jsonl")

        len_rep = await LengthBiasAuditor(prov).audit(lc_pairs, rubric=rubric, cv_folds=5)
        agree_rep, _ = await evaluate_agreement(
            prov,
            samples,
            rubric=rubric,
            length_slope_per_1k=len_rep.ols_slope_per_1k_chars,
            n_bootstrap=300,
            storage=storage,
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
    output: Optional[Path] = typer.Option(None, "--output", "-o"),
) -> None:
    """Run the full 400-sample end-to-end calibration, OOS bias, cascade, shadow, drift & Bad Case benchmark."""
    from benchmarks.run_full_benchmark import run_all_benchmarks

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
    """Start the JudgeLab FastAPI server, Prometheus /metrics, and interactive Web Dashboard."""
    from judgelab.api.server import create_app

    console.print(f"[bold cyan]Starting JudgeLab v0.2 Dashboard at http://{host}:{port}[/bold cyan]")
    uvicorn.run(create_app(), host=host, port=port)


if __name__ == "__main__":
    app()
