import json
import os
from types import SimpleNamespace

def _parse_value(text):
    try:
        return json.loads(text)
    except ValueError:
        low = text.lower()
        if low in ("true", "false", "none"):
            return None if low == "none" else low == "true"
        return text

def load_config(path, changes=()):
    with open(path) as fh:
        values = json.load(fh)
    for item in changes or ():
        if "=" not in item:
            raise SystemExit(f"--set expects key=value, got '{item}'")
        key, text = item.split("=", 1)
        if key not in values:
            raise SystemExit(f"unknown setting '{key}'. Known: {', '.join(sorted(values))}")
        values[key] = _parse_value(text)

    base = os.path.dirname(os.path.dirname(os.path.abspath(path)))
    for key in ("data_root",):
        v = values.get(key)
        if isinstance(v, str) and v and not os.path.isabs(v):
            values[key] = os.path.normpath(os.path.join(base, v))
    return SimpleNamespace(**values)

def add_config_args(parser, default_config="configs/fog.json"):
    parser.add_argument("--config", default=default_config, help="settings file")
    parser.add_argument("--data_root", default=None, help="overrides data_root in the config")
    parser.add_argument("--degraded_dir", default=None,
                        help="overrides degraded_dir, e.g. Dense_Fog")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                        help="change any setting, e.g. --set eta=0.5 beta_init=0.1")

def config_from_args(args):
    cfg = load_config(args.config, args.set)
    if args.data_root:
        cfg.data_root = args.data_root
    if args.degraded_dir:
        cfg.degraded_dir = args.degraded_dir
    return cfg

def describe(cfg):
    return " | ".join(f"{k}={v}" for k, v in vars(cfg).items())
