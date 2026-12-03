"""Deprecated: the sweep harness moved to the ``scripts/_bench`` package.

Kept so external tooling that still does ``import sweep_common`` keeps working; every
name resolves to its new home in ``_bench.runner``, ``_bench.manifest``,
``_bench.analysis``, ``_bench.cli`` or ``_bench.logparse``. Import from those instead.
"""

from _bench import analysis, cli, logparse, manifest, runner

_MODULES = (runner, manifest, analysis, cli, logparse)


def __getattr__(name: str):
    for module in _MODULES:
        if hasattr(module, name):
            return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
