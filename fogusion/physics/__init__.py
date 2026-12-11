def get_physics(cfg):
    if cfg.physics == "fog":
        from .fog import FogPhysics
        return FogPhysics(cfg)
    raise SystemExit(f"unknown physics '{cfg.physics}'")
