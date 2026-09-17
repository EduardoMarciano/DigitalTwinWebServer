"""Single place that knows where each directory of the repository lives."""

from __future__ import annotations

from pathlib import Path

# Repository root, resolved from the fixed position of this file: src/utils/.
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


def repository_root() -> Path:
    """Return the repository root directory.

    :return: Path produced by the operation.
    """
    return REPOSITORY_ROOT


def source_dir(root: Path | None = None) -> Path:
    """Return the directory holding every Python package.

    :param root: Repository root replacing the resolved one.
    :return: Path produced by the operation.
    """
    return (root or REPOSITORY_ROOT) / "src"


def data_dir(root: Path | None = None) -> Path:
    """Return the directory holding every experiment artifact.

    :param root: Repository root replacing the resolved one.
    :return: Path produced by the operation.
    """
    return (root or REPOSITORY_ROOT) / "data"


def raw_dir(experiment_id: str | None = None, root: Path | None = None) -> Path:
    """Return the raw log directory, optionally narrowed to one experiment.

    :param experiment_id: Experiment identifier narrowing the directory.
    :param root: Repository root replacing the resolved one.
    :return: Path produced by the operation.
    """
    directory = data_dir(root) / "raw"
    return directory if experiment_id is None else directory / experiment_id


def processed_dir(experiment_id: str | None = None, root: Path | None = None) -> Path:
    """Return the built dataset directory, optionally narrowed to one experiment.

    :param experiment_id: Experiment identifier narrowing the directory.
    :param root: Repository root replacing the resolved one.
    :return: Path produced by the operation.
    """
    directory = data_dir(root) / "processed"
    return directory if experiment_id is None else directory / experiment_id


def results_dir(experiment_id: str | None = None, root: Path | None = None) -> Path:
    """Return the training results directory, optionally narrowed to one experiment.

    :param experiment_id: Experiment identifier narrowing the directory.
    :param root: Repository root replacing the resolved one.
    :return: Path produced by the operation.
    """
    directory = data_dir(root) / "results"
    return directory if experiment_id is None else directory / experiment_id


def scenarios_dir(root: Path | None = None) -> Path:
    """Return the directory holding the versioned scenario definitions.

    :param root: Repository root replacing the resolved one.
    :return: Path produced by the operation.
    """
    return data_dir(root) / "scenarios"


def web_server_dir(root: Path | None = None) -> Path:
    """Return the directory holding the target web server and its compose file.

    :param root: Repository root replacing the resolved one.
    :return: Path produced by the operation.
    """
    return (root or REPOSITORY_ROOT) / "webServer"


def load_generator_dir(root: Path | None = None) -> Path:
    """Return the directory holding the load generator and its compose file.

    :param root: Repository root replacing the resolved one.
    :return: Path produced by the operation.
    """
    return source_dir(root) / "loadGenerator"


def orchestrator_dir(root: Path | None = None) -> Path:
    """Return the directory holding the experiment entry points.

    :param root: Repository root replacing the resolved one.
    :return: Path produced by the operation.
    """
    return source_dir(root) / "orchestrator"
