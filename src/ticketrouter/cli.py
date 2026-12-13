"""Typer CLI for ticketrouter: generate, train, evaluate, classify, and route."""

from __future__ import annotations

import json
from pathlib import Path

import typer

from ticketrouter.config import get_settings
from ticketrouter.evaluate import run_full_evaluation
from ticketrouter.generator import generate_synthetic_dataset
from ticketrouter.pipeline import (
    classify_text,
    load_model_bundle,
    save_model_bundle,
    split_by_group,
    train_models,
)
from ticketrouter.router import route_ticket

app = typer.Typer(help="Offline-first synthetic support-ticket NLP/LLM pipeline.")


@app.command()
def generate(
    seed: int = typer.Option(42, help="Random seed for deterministic generation."),
    out: Path | None = typer.Option(None, help="Output JSONL path."),
) -> None:
    """Generate a deterministic synthetic ticket dataset."""
    settings = get_settings()
    out_path = out or (Path(settings.data_dir) / "synthetic_tickets.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tickets, meta = generate_synthetic_dataset(seed=seed)
    lines = [t.model_dump_json() for t in tickets]
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    typer.echo(json.dumps({"output": str(out_path), "metadata": meta.model_dump()}, indent=2))


@app.command()
def train(
    seed: int = typer.Option(42, help="Random seed."),
    model_dir: Path | None = typer.Option(None, help="Directory to save model bundle."),
) -> None:
    """Train category & priority models on group-split synthetic data."""
    settings = get_settings()
    target_dir = model_dir or Path(settings.model_dir)
    tickets, _ = generate_synthetic_dataset(seed=seed)
    split = split_by_group(tickets, seed=seed)
    bundle = train_models(split, seed=seed)
    bundle_path, meta_path = save_model_bundle(bundle, target_dir)
    typer.echo(
        json.dumps(
            {
                "bundle_path": str(bundle_path),
                "meta_path": str(meta_path),
                "selected_model": bundle["selected_model_name"],
                "validation_threshold": bundle["validation_threshold"],
                "synthetic": True,
            },
            indent=2,
        )
    )


@app.command()
def evaluate(
    seed: int = typer.Option(42, help="Random seed."),
    model_dir: Path | None = typer.Option(None, help="Directory to save evaluation_report.json."),
    hard_set: Path = typer.Option(
        Path("data/hard_set_final.jsonl"), help="Path to hard_set JSONL."
    ),
    ablation: bool = typer.Option(True, help="Run feature and redaction ablations."),
) -> None:
    """Evaluate all baselines & models on held-out templates and hard_set.jsonl."""
    settings = get_settings()
    target_dir = model_dir or Path(settings.model_dir)
    bundle, report = run_full_evaluation(seed=seed, hard_set_path=hard_set, include_ablation=ablation)
    save_model_bundle(bundle, target_dir)
    report_path = target_dir / "evaluation_report.json"
    report_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    typer.echo(report.model_dump_json(indent=2))


@app.command()
def classify(
    text: str = typer.Argument(..., help="Support ticket text to classify."),
    model_dir: Path | None = typer.Option(None, help="Directory containing trained bundle."),
) -> None:
    """Classify a single ticket string (PII is redacted first)."""
    if not text.strip():
        typer.echo("Error: ticket text must not be empty.", err=True)
        raise typer.Exit(code=1)
    settings = get_settings()
    target_dir = model_dir or Path(settings.model_dir)
    try:
        bundle = load_model_bundle(target_dir)
    except (FileNotFoundError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    result = classify_text(text, bundle)
    typer.echo(result.model_dump_json(indent=2))


@app.command()
def route(
    file: Path = typer.Argument(..., help="JSONL or text file of tickets to route."),
    model_dir: Path | None = typer.Option(None, help="Directory containing trained bundle."),
) -> None:
    """Route tickets from a file (one JSON object with 'text' or plain line per ticket)."""
    if not file.exists():
        typer.echo(f"Error: file not found: {file}", err=True)
        raise typer.Exit(code=1)
    settings = get_settings()
    target_dir = model_dir or Path(settings.model_dir)
    try:
        bundle = load_model_bundle(target_dir)
    except (FileNotFoundError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    decisions = []
    for raw_line in file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("{"):
            try:
                obj = json.loads(line)
                ticket_text = str(obj["text"])
            except (json.JSONDecodeError, KeyError) as exc:
                typer.echo(f"Error: malformed JSON line: {exc}", err=True)
                raise typer.Exit(code=1) from exc
        else:
            ticket_text = line
        decisions.append(route_ticket(ticket_text, bundle).model_dump())

    typer.echo(json.dumps(decisions, indent=2))


if __name__ == "__main__":
    app()
