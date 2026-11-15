"""Optional research configuration providers; the core has no research repository dependency."""
from __future__ import annotations

from copy import deepcopy
from importlib.metadata import entry_points
from typing import Any, Mapping

from .config import ConfigError

GROUP = "betalens.mining.config_resolvers"


def resolve_mining_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Expand a research provider's shorthand into ordinary mining configuration."""
    resolved = deepcopy(dict(config))
    name = str(resolved.get("factor_class", "")).strip().lower()
    providers = list(entry_points(group=GROUP, name=name)) if name else []
    if len(providers) > 1:
        raise ConfigError(f"Multiple mining configuration providers registered for {name!r}")
    if providers:
        resolved = providers[0].load()(resolved)
        if not isinstance(resolved, Mapping):
            raise ConfigError(f"Mining provider {name!r} must return a configuration mapping")
        resolved = dict(resolved)
    factors = resolved.get("factors") or {}
    if isinstance(factors, list):
        if any(not isinstance(item, Mapping) or not item.get("id") for item in factors):
            raise ConfigError(f"Factor shorthand requires an installed provider for {name!r}; otherwise list items need id and module")
        factors = {str(item["id"]): dict(item) for item in factors}
    if not isinstance(factors, Mapping) or not factors:
        raise ConfigError(f"factors must be a non-empty mapping; shorthand requires an installed provider for {name!r}")
    if any(isinstance(item, Mapping) and item.get("parameters") == "auto" for item in factors.values()):
        raise ConfigError(f"Automatic parameters require an installed configuration provider for {name!r}")
    resolved["factors"] = dict(factors)
    return resolved
