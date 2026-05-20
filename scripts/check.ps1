param(
    [string]$Environment = ".venv-check"
)

$ErrorActionPreference = "Stop"
$previousEnvironment = $env:UV_PROJECT_ENVIRONMENT

try {
    $env:UV_PROJECT_ENVIRONMENT = $Environment

    uv sync --locked --extra dev
    uv lock --check
    uv run --extra dev ruff format --check .
    uv run --extra dev ruff check src tests examples scripts
    uv run --extra dev mypy src tests
    uv run --extra dev python -m codespell_lib .
    uv run --extra dev pytest

    uv sync --locked --extra dev --extra notebook --dry-run
    uv sync --locked --extra dev --extra notebook --extra dspy --dry-run
}
finally {
    if ($null -eq $previousEnvironment) {
        Remove-Item Env:\UV_PROJECT_ENVIRONMENT -ErrorAction SilentlyContinue
    }
    else {
        $env:UV_PROJECT_ENVIRONMENT = $previousEnvironment
    }
}
