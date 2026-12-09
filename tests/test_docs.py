"""Run the Python examples in ``docs/`` and ``README.md``.

Every fenced ``python`` block on a page is executed in page order, in one shared
namespace, so a page's ``Setup`` block defines the names the later blocks use -- the
same way a reader works through the page. A block that is *not* meant to be executed
says so in its fence title (see :data:`NOT_EXECUTED`), which also renders as a label
above the block, so a reader can tell which blocks they can paste.

What the shared namespace does and does not prove. It proves that a page works as a
walkthrough: read top to bottom, every block runs. It does *not* prove that a block
works on its own, because the setup block's imports satisfy every later block on the
page -- a block that uses ``Spectrum`` without importing it passes here and raises
``NameError`` for a reader who copies that one block. Thirty blocks were in exactly
that state until 2026-11-05 (a JOSS review item), and this test was green throughout.
:func:`test_each_block_imports_the_names_it_uses` is the per-block check that finds
them: it reports the names a block loads but neither imports nor binds that an earlier
block on the same page imported. Keep the imports repeated in every block; the data
each page's setup block defines is deliberately shared, and the pages say so.

Examples run in a scratch directory that links the shipped fixtures under
``tests/data``, so files an example writes (``spectrum.html``, ``scan_001.npz``, ...)
never land in the checkout. ``Figure.show()`` is stubbed and matplotlib is forced onto
its non-interactive backend, because a test run has no browser and no display.
"""

from __future__ import annotations

import ast
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from pytest_examples import CodeExample, EvalExample, find_examples

ROOT = Path(__file__).parent.parent

# The exact set of reasons a block may give for not being executed. Keeping it closed
# stops "not executed" from becoming a way to park a broken example.
NOT_EXECUTED = frozenset(
    {
        "signature only - not executed",
        "needs your own data file - not executed",
        "needs network access - not executed",
        "needs the Thermo .NET runtime - not executed",
    }
)

# Fixtures an example may open, linked into the scratch directory under tests/data.
FIXTURES = ("example.mzML", "example.mzML.gz", "example_dda.d", "example_dia.d", "example_prm.d", "mzspeclib")

# Modules a page's runnable examples need; the page is skipped when one is missing, so
# the test is meaningful on an install without the optional extras.
REQUIREMENTS: dict[str, tuple[str, ...]] = {
    "getting-started.md": ("mzmlpy", "spectrl"),
    "readers.md": ("mzmlpy", "tdfpy"),
    "scoring.md": ("mzmlpy",),
    "spectrum.md": ("mzmlpy", "spectrl"),
    "visualization.md": ("matplotlib", "kaleido", "mzmlpy", "tdfpy"),
    "api.md": ("matplotlib", "kaleido", "matchms", "spectrum_utils", "spectrl"),
    "README.md": ("spectrl",),
}

PAGES = [*sorted((ROOT / "docs").glob("*.md")), ROOT / "README.md"]


def _examples(page: Path) -> list[CodeExample]:
    return list(find_examples(page))


def _title(example: CodeExample) -> str:
    # pytest-examples lower-cases fence settings, so compare lower-cased titles.
    return example.prefix_settings().get("title", "")


_REASONS = frozenset(reason.lower() for reason in NOT_EXECUTED)


@pytest.fixture
def docs_cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A scratch working directory with ``tests/data`` beside it."""
    data = tmp_path / "tests" / "data"
    data.mkdir(parents=True)
    for name in FIXTURES:
        source = ROOT / "tests" / "data" / name
        target = data / name
        try:
            target.symlink_to(source, target_is_directory=source.is_dir())
        except OSError:  # Windows without developer mode
            if source.is_dir():
                shutil.copytree(source, target)
            else:
                shutil.copy2(source, target)
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.fixture
def headless(monkeypatch: pytest.MonkeyPatch) -> None:
    """No browser and no display: draw figures, never show them."""
    import plotly.graph_objects as go

    monkeypatch.setattr(go.Figure, "show", lambda self, *args, **kwargs: None, raising=False)
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")


@pytest.fixture
def utf8_sources(monkeypatch: pytest.MonkeyPatch) -> None:
    """Text files written during the test default to UTF-8, not to the platform locale.

    pytest-examples writes each block to a temporary ``.py`` file with a bare
    ``Path.write_text`` (``eval_example.py``), so under a cp1252 locale a block holding
    ``->``, an approximation sign or a Greek letter raises ``UnicodeEncodeError`` before the
    example runs at all. Python reads source files as UTF-8 whatever the locale, so UTF-8 is
    what those files want; where the locale is already UTF-8 this changes nothing.
    """
    write_text = Path.write_text

    def utf8_write_text(self: Path, data: str, encoding: str | None = None, *args: Any, **kwargs: Any) -> int:
        return write_text(self, data, encoding or "utf-8", *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", utf8_write_text)


@pytest.fixture
def theme_state() -> Iterator[None]:
    """Plot-theme module state, restored after the page.

    ``set_plot_theme("dark")`` and ``set_palette(...)`` are what a reader wants to see on the
    page, but both write globals in :mod:`spxtacular.theme` that would otherwise outlive the
    test and recolour every later one.
    """
    from spxtacular import theme

    mode = theme._DEFAULT_MODE
    # Restored in place, not reassigned, so a reference taken before the page stays valid.
    categorical = dict(theme._CATEGORICAL)
    charge_ramp = dict(theme._CHARGE_RAMP)
    sequential = dict(theme._SEQUENTIAL)
    try:
        yield
    finally:
        theme._DEFAULT_MODE = mode
        theme._CATEGORICAL.clear()
        theme._CATEGORICAL.update(categorical)
        theme._CHARGE_RAMP.clear()
        theme._CHARGE_RAMP.update(charge_ramp)
        theme._SEQUENTIAL.clear()
        theme._SEQUENTIAL.update(sequential)


@pytest.mark.parametrize("page", PAGES, ids=lambda path: path.name)
@pytest.mark.timeout(300)
# matchms warns about its own optional hdf5plugin on import; nothing to do with the example.
@pytest.mark.filterwarnings("ignore:hdf5plugin is missing")
def test_page_examples(
    page: Path,
    eval_example: EvalExample,
    docs_cwd: Path,
    headless: None,
    theme_state: None,
    utf8_sources: None,
) -> None:
    """Every executable block on the page runs, in order, in one namespace."""
    for module in REQUIREMENTS.get(page.name, ()):
        pytest.importorskip(module)
    namespace: dict[str, Any] = {}
    for example in _examples(page):
        if _title(example) in _REASONS:
            continue
        namespace = eval_example.run(example, module_globals=namespace)


@pytest.mark.parametrize("page", PAGES, ids=lambda path: path.name)
def test_unexecuted_blocks_give_a_known_reason(page: Path) -> None:
    """A block that is not executed says why, in the wording this test knows."""
    for example in _examples(page):
        title = _title(example)
        if not title:
            continue
        assert title in _REASONS, f"{example}: unknown fence title {title!r}; expected one of {sorted(NOT_EXECUTED)}"


def _imported(tree: ast.Module) -> set[str]:
    """The names a block's import statements bind (``import a.b`` binds ``a``)."""
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.asname or alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            names.update(alias.asname or alias.name for alias in node.names if alias.name != "*")
    return names


def _bound(tree: ast.Module) -> set[str]:
    """Every name the block binds anywhere: imports, assignments, loop and ``with`` targets,
    comprehension targets, ``def``/``class`` names, parameters and ``except ... as`` names.

    Counting a name bound anywhere in the block, whatever its scope, can only hide a
    missing import, never invent one."""
    names = _imported(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load):
            names.add(node.id)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.arg):
            names.add(node.arg)
        elif isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)) and node.name:
            names.add(node.name)
    return names


def _loaded(tree: ast.Module) -> set[str]:
    return {node.id for node in ast.walk(tree) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)}


@pytest.mark.parametrize("page", PAGES, ids=lambda path: path.name)
def test_each_block_imports_the_names_it_uses(page: Path) -> None:
    """A block that uses a name an earlier block on the page imported imports it too.

    :func:`test_page_examples` cannot see this, because it runs a page in one shared
    namespace (see the module docstring). Data a setup block defines (``spectrum``,
    ``reader``, ...) is meant to be shared, so only names that some earlier block got from
    an ``import`` are checked: a reader who copies one block gets a ``NameError`` for
    exactly those.
    """
    imported_so_far: set[str] = set()
    missing: list[str] = []
    for example in _examples(page):
        if _title(example) in _REASONS:
            continue
        tree = ast.parse(example.source)
        unbound = sorted((_loaded(tree) - _bound(tree)) & imported_so_far)
        if unbound:
            missing.append(f"{example}: uses {', '.join(unbound)} without importing")
        imported_so_far |= _imported(tree)
    assert not missing, "\n".join(missing)
