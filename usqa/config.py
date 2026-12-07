"""Load research geometry and aggregation settings."""
import json
import math

def load_settings(path):
    data=json.loads(path.read_text(encoding="utf-8"))
    values={}
    for section in data.values():
        for key,value in section.items():
            if key in values:
                raise ValueError(f"Duplicate setting: {key}")
            values[key]=value
    return validate_design(values)

def validate_design(cfg):
    def positive(value):
        return not isinstance(value, bool) and isinstance(value, (float, int)) and math.isfinite(value) and value > 0
    designs = cfg.get("reference_probe_design")
    if not isinstance(designs, dict) or designs.keys() != {"linear", "curved"}:
        raise ValueError("Use the current settings.json: reference_probe_design must contain linear and curved")
    for kind, design in designs.items():
        if not isinstance(design, dict) or design.keys() != {"element_pitch_mm"} or not all(positive(v) for v in design.values()):
            raise ValueError(f"Invalid reference probe design: {kind}")
    if not positive(cfg.get("lateral_samples_per_element_pitch")) or cfg["lateral_samples_per_element_pitch"]<2:
        raise ValueError("lateral_samples_per_element_pitch must be at least 2")
    return cfg
