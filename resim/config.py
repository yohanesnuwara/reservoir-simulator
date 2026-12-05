"""Configuration loading and parameter overrides."""
import copy
import os

import yaml


def load_config(path):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg["_base_dir"] = os.path.dirname(os.path.abspath(path))
    cfg["_path"] = os.path.abspath(path)
    validate(cfg)
    return cfg


REQUIRED = {
    "grid": ("nx", "ny", "nz", "dx", "dy", "dz", "top", "porosity", "permx"),
    "pvt": (),
    "relperm": (),
    "initial": ("datum_depth", "datum_pressure"),
}


def validate(cfg):
    errors = []
    for sec, keys in REQUIRED.items():
        if sec not in cfg:
            errors.append("missing section '%s'" % sec)
            continue
        for k in keys:
            if k not in cfg[sec]:
                errors.append("missing '%s.%s'" % (sec, k))
    if str(cfg.get("units", "field")).lower() not in ("field", "metric"):
        errors.append("units must be 'field' or 'metric'")
    if errors:
        raise ValueError("Config errors:\n  " + "\n  ".join(errors))


def _resolve(container, key):
    """Index into dicts by key and into lists by integer index or by item 'name'."""
    if isinstance(container, list):
        if key.lstrip("-").isdigit():
            return int(key)
        for i, item in enumerate(container):
            if isinstance(item, dict) and str(item.get("name")) == key:
                return i
        raise KeyError("No list item named %r" % key)
    return key


def get_by_path(cfg, path):
    cur = cfg
    for part in path.split("."):
        cur = cur[_resolve(cur, part)]
    return cur


def set_by_path(cfg, path, value):
    """Set e.g. 'grid.perm_multiplier', 'relperm.nw', 'wells.P1.skin', 'grid.permx.0'."""
    parts = path.split(".")
    cur = cfg
    for part in parts[:-1]:
        k = _resolve(cur, part)
        if isinstance(cur, dict) and k not in cur:
            cur[k] = {}
        cur = cur[k]
    k = _resolve(cur, parts[-1])
    cur[k] = value


def with_parameters(cfg, params):
    """Deep copy of cfg with {path: value} overrides applied."""
    c = copy.deepcopy(cfg)
    for path, v in (params or {}).items():
        set_by_path(c, path, float(v))
    return c


def merge(base, overlay):
    """base with overlay merged in: dicts merged key by key, lists and values replaced."""
    out = dict(base)
    for k, v in overlay.items():
        out[k] = merge(base[k], v) if isinstance(v, dict) and isinstance(base.get(k), dict) else v
    return out


def make_case(base_path, overlay_path, out_path=None):
    """Write a case's config: the base config with the overlay merged in (merge), beside the overlay as config.yaml
    unless out_path is given. The overlay holds only what the case changes (and why, in comments); the written
    config says it is generated. Returns the path written."""
    with open(base_path) as f:
        base = yaml.safe_load(f)
    with open(overlay_path) as f:
        over = yaml.safe_load(f)
    out_path = out_path or os.path.join(os.path.dirname(os.path.abspath(overlay_path)), "config.yaml")
    rel = lambda p: os.path.relpath(os.path.abspath(p), os.path.dirname(os.path.abspath(out_path)))  # noqa: E731
    case = os.path.basename(os.path.dirname(os.path.abspath(out_path)))
    head = (f"# {case}: {rel(base_path)} with {rel(overlay_path)} merged in, written by resim make-case. "
            "Edit the overlay, not this file.\n")
    with open(out_path, "w") as f:
        f.write(head + yaml.safe_dump(merge(base, over), sort_keys=False, allow_unicode=True, width=120))
    return out_path
