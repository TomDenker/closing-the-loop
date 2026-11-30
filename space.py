"""
space.py - the SEARCH SPACE: everything the agent is allowed to change.

One place defines (a) which settings exist, (b) which values are allowed, and
(c) a checker. train.py and loop.py both use it, so a config the agent invents
outside these limits is rejected before any compute is spent.

To let the agent change more things at the event: add a line to SPACE, then use
the new key in train.py / models.py. Nothing else needs to change.
"""

# kind "choice": value must be in the list.  "int"/"float": value must be in [low, high].
SPACE = {
    "arch":         {"kind": "choice", "values": ["tiny_cnn", "deeper_cnn", "resnet18_small"],
                     "help": "tiny_cnn = 3 conv blocks (~0.1 M params, fast); deeper_cnn = 4 blocks with 2 convs each; "
                             "resnet18_small = ResNet-18 adapted to small images (11 M params, slow)"},
    "width":        {"kind": "choice", "values": [16, 32, 64],
                     "help": "channels of the first conv block (tiny_cnn / deeper_cnn only; ignored by resnet18_small)"},
    "dropout":      {"kind": "choice", "values": [0.0, 0.2, 0.5], "help": "dropout before the final layer (CNNs only)"},
    "optimizer":    {"kind": "choice", "values": ["adamw", "sgd"], "help": "sgd = momentum 0.9, nesterov"},
    "lr":           {"kind": "float", "low": 1e-4, "high": 3e-2, "help": "peak learning rate (one-cycle schedule)"},
    "weight_decay": {"kind": "float", "low": 0.0, "high": 1e-2, "help": "L2 / decoupled weight decay"},
    "batch_size":   {"kind": "choice", "values": [64, 128, 256, 512], "help": "images per step"},
    "epochs":       {"kind": "int", "low": 1, "high": 30, "help": "passes over the 90k training images"},
    "aug_flip":     {"kind": "choice", "values": [True, False], "help": "random horizontal/vertical flips"},
    "aug_rot90":    {"kind": "choice", "values": [True, False], "help": "random 90-degree rotations"},
    "aug_color":    {"kind": "choice", "values": [True, False],
                     "help": "random brightness / contrast / per-channel colour scaling (mimics stain variation between hospitals)"},
    "resolution":   {"kind": "choice", "values": [28, 64],
                     "help": "image size; 64 needs the optional pathmnist_64.npz and is ~5x slower"},
}

# Not searched by the agent, but part of every config (set by the loop / command line).
FIXED_DEFAULTS = {"seed": 0, "time_limit_s": 600}

# A sane starting point; every key of SPACE must be present.
DEFAULT_CONFIG = {
    "arch": "tiny_cnn", "width": 32, "dropout": 0.0, "optimizer": "adamw", "lr": 0.003,
    "weight_decay": 0.0001, "batch_size": 128, "epochs": 5, "aug_flip": True, "aug_rot90": True,
    "aug_color": False, "resolution": 28,
}


def validate_config(cfg):
    """Return a clean config (defaults filled in) or raise ValueError with a plain-language reason."""
    if not isinstance(cfg, dict):
        raise ValueError("config must be a JSON object")
    unknown = [k for k in cfg if k not in SPACE and k not in FIXED_DEFAULTS]
    if unknown:
        raise ValueError(f"unknown setting(s): {unknown}. Allowed: {list(SPACE) + list(FIXED_DEFAULTS)}")
    clean = dict(DEFAULT_CONFIG)
    clean.update(FIXED_DEFAULTS)
    clean.update(cfg)
    for key, rule in SPACE.items():
        value = clean[key]
        if rule["kind"] == "choice":
            if value not in rule["values"] or isinstance(value, bool) != isinstance(rule["values"][0], bool):
                raise ValueError(f"{key}={value!r} not allowed; choose one of {rule['values']}")
        else:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{key}={value!r} must be a number")
            if rule["kind"] == "int" and int(value) != value:
                raise ValueError(f"{key}={value!r} must be a whole number")
            if not rule["low"] <= value <= rule["high"]:
                raise ValueError(f"{key}={value!r} outside [{rule['low']}, {rule['high']}]")
            clean[key] = int(value) if rule["kind"] == "int" else float(value)
    if not isinstance(clean["time_limit_s"], (int, float)) or clean["time_limit_s"] <= 0:
        raise ValueError("time_limit_s must be a positive number")
    return clean


def describe_space():
    """Plain-text description of the search space, used inside the prompt for the agent."""
    lines = []
    for key, rule in SPACE.items():
        allowed = rule["values"] if rule["kind"] == "choice" else f"{rule['kind']} in [{rule['low']}, {rule['high']}]"
        lines.append(f"- {key}: {allowed}  ({rule['help']})")
    return "\n".join(lines)
