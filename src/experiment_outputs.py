"""Output categories and compatibility with paths from older experiment reports."""

from pathlib import Path

CNN_GRU_EXPERIMENTS = "cnn-gru-experiments"
CNN_ANALYSES = "cnn-analyses"
FEATURE_VALIDATION = "feature-validation"
FEATUREGRU_COMPARISONS = "featuregru-comparisons"
HYPERPARAMETER_OPTIMIZATION = "hyperparameter-optimization"
FEATURE_ABLATION = "feature-ablation"
BENCHMARKS = "benchmarks"
OUTPUT_CATEGORIES = (
    CNN_GRU_EXPERIMENTS, CNN_ANALYSES, FEATURE_VALIDATION, FEATUREGRU_COMPARISONS,
    HYPERPARAMETER_OPTIMIZATION, FEATURE_ABLATION, BENCHMARKS,
)


def training_output_root(
    project_root: Path, model: str, *, ablation: bool = False,
    output_root: Path | None = None, category: str | None = None,
) -> Path:
    """Route training outputs by default and preserve explicit output roots."""
    if output_root is not None and category is None:
        return output_root.resolve()
    if category is None:
        if model == "cnngru":
            category = CNN_GRU_EXPERIMENTS
        elif ablation:
            category = FEATURE_ABLATION
        else:
            category = FEATUREGRU_COMPARISONS
    base = output_root if output_root is not None else project_root / "outputs"
    return (base / category).resolve()


def resolve_experiment_path(path: Path, project_root: Path) -> Path:
    """Resolve a current or previously flat path under the project's outputs directory."""
    if path.exists():
        return path
    root = project_root.resolve() / "outputs"
    try:
        parts = path.resolve().relative_to(root).parts
    except ValueError:
        # Relative CLI paths may be specified from outside the project.
        if path.is_absolute() or not path.parts or path.parts[0] != "outputs":
            return path
        parts = path.parts[1:]
    if not parts:
        return path
    if parts[0] in OUTPUT_CATEGORIES:
        return root.joinpath(*parts)
    matches = [root.joinpath(category, *parts) for category in OUTPUT_CATEGORIES
               if root.joinpath(category, *parts).exists()]
    if len(matches) > 1:
        raise ValueError(f"Ambiguous legacy output path {path}; use its category directory")
    return matches[0] if matches else path
