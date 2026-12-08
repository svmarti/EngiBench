"""YAML run files: one file, one :class:`~flexure_to.config.Config`.

A run is described by a YAML document with one mapping per section —
``mesh``, ``material``, ``motion``, ``optimise``, ``objective`` and
``solver`` — rather than by a command line of flat flags. Every ``Config``
field is addressable as a dotted key (``mesh.n``, ``motion.translation_load_mm``,
…), so the same namespace works in YAML, in ``--set`` overrides, in JSON and in
the generated reference table.

Two equivalent spellings are accepted for a setting::

    mesh:
      n: 20

    mesh.n: 20

``material`` is special: it may name a preset (``material: fibreflex40d``) or
be a mapping that names one and overrides fields from it::

    material:
      preset: varioshore-foamed
      solid_E_mpa: 25.0

Explicit settings always win over the preset, in the file and on the command
line alike. Unknown keys, wrong types and values ``Config`` itself rejects are
hard errors (:class:`ConfigError`); an unknown key is reported with the closest
valid name.

This module requires PyYAML. It is deliberately pure standard library
otherwise, so ``check``/``describe`` run on a plain ``python3`` with neither
numpy nor Firedrake:

    pip install pyyaml
"""

from __future__ import annotations

import dataclasses
import difflib
import json
import math
import os
from itertools import combinations
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

try:  # the loader's only third-party dependency
    import yaml
except ImportError as exc:  # pragma: no cover - exercised only on a bare python
    raise ImportError(
        "flexure_to.params needs PyYAML: `pip install pyyaml` (it is in "
        "requirements.txt). A hand-rolled YAML parser is not supported."
    ) from exc

from .config import ALL_DOFS, SYMMETRY_PLANES, Config


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------

class ConfigError(ValueError):
    """A run file that cannot be resolved into a valid :class:`Config`."""


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------

#: Documentation / YAML order. ``export`` carries no Config field (the exporter
#: is a subcommand, not a run setting); it is kept here so the reference table
#: has the documented shape.
SECTION_ORDER: Tuple[str, ...] = (
    "mesh", "material", "motion", "optimise", "objective", "solver", "export",
)

SECTIONS: Dict[str, Tuple[str, ...]] = {
    "mesh": (
        "cube_size_mm", "n", "filter_radius", "heaviside_eta",
        "beta_ramp", "beta_end_value", "beta_start_fraction",
        "beta_end_fraction",
    ),
    "material": (
        "material_law", "geometric_nonlinear", "material_nonlinear",
        "solid_E_mpa", "poissons_ratio", "yeoh_c20_ratio", "yeoh_c30_ratio",
        "void_E_mpa", "void_nu_blend", "void_poissons_ratio",
        "void_blend_soft_E_mpa",
    ),
    "motion": (
        "compliant_dofs", "translation_load_mm", "translation_load_by_motion",
        "translation_load_ramp", "rotation_load_rad", "initial_ceiling",
        "initial_ceiling_trans_mm", "initial_ceiling_rot_rad",
        "ceiling_reduce_trans_mm", "ceiling_reduce_rot_rad",
        "ceiling_reduce_budget", "ceiling_floor_trans_mm",
        "ceiling_floor_rot_rad", "ceiling_climb_trans_mm",
        "ceiling_climb_rot_rad", "ceiling_climb_start",
        "w0_grid_trans_mm", "w0_grid_rot_rad",
        "load_ramp",
    ),
    "optimise": (
        "se_constraints", "initial_design", "initial_design_params",
        "n_cycles", "mma_a0", "mma_c", "move_limit", "x_min", "symmetry",
        "max_vf_drop_per_cycle",
    ),
    # The objective is fixed (J = -sum alpha_DOC, capped by `se_constraints`):
    # seam 3 is implemented but not wired into the taped cycle, so the section
    # documents itself as empty rather than offering knobs that do nothing.
    "objective": (),
    "solver": (
        "displacement_pc", "schur_fact",
        "schur_precond", "quadrature_degree", "newton_rtol", "newton_max_it",
        "linear_rtol", "linear_max_it", "load_steps", "load_steps_by_motion",
        "ramp_dt0", "ramp_dt_min", "ramp_dt_max", "ramp_grow",
        "rescue_max_attempts", "rescue_move_limit",
    ),
    "export": (),
}

FIELD_SECTION: Dict[str, str] = {
    field: section for section in SECTION_ORDER for field in SECTIONS[section]
}

#: What a section with no settings means — used by the loader's error message and
#: by the generated document, so the two cannot drift apart. Written as a clause
#: that follows "the <section> section has no settings; ".
_EMPTY_SECTION: Dict[str, str] = {
    "objective": (
        "the objective is fixed (the compliant DOFs' normalised strain energies, "
        "capped by the strain-energy constraints) and the linearity objective is "
        "not wired into the taped cycle, so there is nothing to set"
    ),
    "export": (
        "exporting is the `export` subcommand, which reads a run directory and "
        "takes no run-file setting"
    ),
}

DOTTED_FIELDS: List[str] = [
    "%s.%s" % (section, field) for section in SECTION_ORDER
    for field in SECTIONS[section]
]


# ---------------------------------------------------------------------------
# Material presets
# ---------------------------------------------------------------------------

#: Named material calibrations. ``calibrated`` is metadata, never a Config
#: field: ``False`` means the modulus is a third-party tensile value, not a fit
#: to a print of ours, so a run that uses it must say so.
PRESETS: Dict[str, Dict[str, Any]] = {
    "fibreflex40d": {
        "material_law": "yeoh",
        "solid_E_mpa": 21.0,
        "poissons_ratio": 0.48,
        "yeoh_c20_ratio": -0.25,
        "yeoh_c30_ratio": 0.04,
        "void_E_mpa": 0.004,
        "void_poissons_ratio": 0.1,
        "void_blend_soft_E_mpa": 2.8,
        # FiberFlex 40D is the simulation reference and is never printed: a
        # part simulated with this preset prints in the body material, on the
        # VarioShore slot.
        "extruder": 5,
        "calibrated": True,
        "description": (
            "FiberFlex 40D at its print-effective modulus: the pipeline's "
            "reference material."
        ),
    },
    "varioshore-foamed": {
        "material_law": "yeoh",
        "solid_E_mpa": 30.7,
        "poissons_ratio": 0.48,
        "yeoh_c20_ratio": -0.25,
        "yeoh_c30_ratio": 0.04,
        "void_E_mpa": 0.004,
        "void_poissons_ratio": 0.1,
        "void_blend_soft_E_mpa": 2.8,
        "extruder": 5,
        "calibrated": False,
        "description": (
            "The same Yeoh law with Varioshore foamed TPU's third-party "
            "tensile modulus (30.7 MPa). Not calibrated here: the modulus is "
            "the datasheet tensile value, not a fit to a printed specimen."
        ),
    },
}

DEFAULT_PRESET: str = "fibreflex40d"

#: Keys in a preset that are provenance, not Config settings.
_PRESET_META: Tuple[str, ...] = ("calibrated", "description", "extruder")


def _symmetry_help() -> str:
    """The ``optimise.symmetry`` help, with the valid choices built from the set.

    The planes are declared once (``config.SYMMETRY_PLANES``), so a plane added
    there appears in the generated reference table without a second edit.
    """
    choices = ["[]"]
    for size in range(1, len(SYMMETRY_PLANES) + 1):
        for subset in combinations(SYMMETRY_PLANES, size):
            choices.append("[%s]" % ", ".join(subset))
    choices[0] = "[] (off)"
    return ("Mirror planes the design is projected onto after every MMA step: "
            "%s or %s." % (", ".join(choices[:-1]), choices[-1]))


#: Short help for the reference table. Kept free of experiment bookkeeping so
#: the generated document stands on its own.
HELP: Dict[str, str] = {
    # mesh
    "cube_size_mm": "Cube edge length (mm); the design domain is the full cube.",
    "n": "Elements per cube edge (n^3 cells); at least 2.",
    "filter_radius": (
        "Cone filter radius r_min, in elements (1 element = cube_size_mm / n), "
        "not in mm."
    ),
    "heaviside_eta": (
        "Heaviside threshold eta in (0, 1): the density that projects to itself."
    ),
    "beta_ramp": "Ramp the Heaviside sharpness beta from 0 to beta_end_value.",
    "beta_end_value": (
        "Final Heaviside sharpness beta at the end of the ramp; must be > 1."
    ),
    "beta_start_fraction": "Ramp start as a fraction of n_cycles, in (0, 1].",
    "beta_end_fraction": "Ramp end as a fraction of n_cycles, in (0, 1].",
    # material
    "material_law": (
        "Constitutive law; 'yeoh' is the third-order isochoric Yeoh with a "
        "perturbed-Lagrangian bulk term."
    ),
    "geometric_nonlinear": (
        "Large-strain kinematics (F = I + grad u, J = det F, isochoric split)."
    ),
    "material_nonlinear": (
        "Yeoh Ie^2/Ie^3 response terms; off keeps only the first-order C10 term."
    ),
    "solid_E_mpa": "Solid-phase Young's modulus (MPa), print-effective.",
    "poissons_ratio": "Solid-phase Poisson ratio, in (-1, 0.5).",
    "yeoh_c20_ratio": "C20/C10 ratio.",
    "yeoh_c30_ratio": "C30/C10 ratio.",
    "void_E_mpa": "Void-phase modulus (MPa); the soft floor, not zero.",
    "void_nu_blend": (
        "Fade the compressible void Poisson ratio to the solid value as E rises."
    ),
    "void_poissons_ratio": "Void-phase Poisson ratio (compressible), in (-1, 0.5).",
    "void_blend_soft_E_mpa": (
        "Top of the void-to-solid blend (MPa); must exceed void_E_mpa."
    ),
    # motion
    "compliant_dofs": (
        "Compliant DOFs (the free directions); the DOC set is their complement."
    ),
    "translation_load_mm": "Prescribed translation per motion (mm).",
    "translation_load_by_motion": (
        "Per-motion translation override (mm), e.g. {tz: 4.0}."
    ),
    "translation_load_ramp": (
        "Load continuation per translation: DOF -> [start_mm, n_ramp_cycles]."
    ),
    "rotation_load_rad": "Prescribed rotation per rotational motion (rad).",
    "initial_ceiling": (
        "Cycle-1 per-motion load ceiling; an entry wins over the standard "
        "start below, and an omitted motion uses it."
    ),
    "initial_ceiling_trans_mm": (
        "Standard cycle-1 translation ceiling (mm), capped at the motion's "
        "target; 0 begins at the full target."
    ),
    "initial_ceiling_rot_rad": (
        "Standard cycle-1 rotation ceiling (rad), capped at the motion's "
        "target; 0 begins at the full target."
    ),
    "ceiling_reduce_trans_mm": (
        "One adaptive-ceiling reduction step for translations (mm)."
    ),
    "ceiling_reduce_rot_rad": (
        "One adaptive-ceiling reduction step for rotations (rad)."
    ),
    "ceiling_reduce_budget": "Maximum ceiling reductions in a run.",
    "ceiling_floor_trans_mm": (
        "Lowest translation ceiling (mm); 0 disables the floor. May equal the "
        "target, which leaves no room to reduce."
    ),
    "ceiling_floor_rot_rad": (
        "Lowest rotation ceiling (rad); 0 disables the floor. May equal the "
        "target."
    ),
    "ceiling_climb_trans_mm": (
        "Upward climb step for a compliant translation (mm); 0 disables it. "
        "Applied from ceiling_climb_start toward the full target."
    ),
    "ceiling_climb_rot_rad": (
        "Upward climb step for a compliant rotation (rad); 0 disables it."
    ),
    "ceiling_climb_start": (
        "First cycle the compliant ceiling may climb (the climb starts the cycle "
        "after it); >= 1 when the climb is on."
    ),
    "w0_grid_trans_mm": (
        "Spacing of the tabulated W0 reference grid for translations (mm)."
    ),
    "w0_grid_rot_rad": (
        "Spacing of the tabulated W0 reference grid for rotations (rad)."
    ),
    "load_ramp": (
        "'adaptive' (probe, then taped replay) or 'fixed' (load_steps schedule)."
    ),
    # optimise
    "se_constraints": (
        "Strain-energy caps indexed by tx,ty,tz,rx,ry,rz; only compliant DOFs "
        "are active."
    ),
    "initial_design": "Initial design: solid, uniform, hollow_cube or random.",
    "initial_design_params": (
        "Parameters for the initial design: {value: 0.4} for uniform, "
        "{thickness: 0.2} for hollow_cube, {seed: 7} for random."
    ),
    "n_cycles": "Number of optimisation cycles; at least 1.",
    "mma_a0": "MMA asymptote expansion parameter a0.",
    "mma_c": "MMA move-limit scaling c.",
    "move_limit": "MMA per-cell move limit, in (0, 1].",
    "x_min": "Lower bound on the design variable, in [0, 0.5).",
    "symmetry": _symmetry_help(),
    "max_vf_drop_per_cycle": (
        "Cap the per-cycle drop of design volume fraction; 0 disables."
    ),
    # objective (no settings; see the section note in the generated document)
    # solver
    "displacement_pc": "Preconditioner for the displacement block.",
    "schur_fact": "Schur complement factorisation.",
    "schur_precond": "Schur complement preconditioner.",
    "quadrature_degree": "Quadrature degree.",
    "newton_rtol": "Newton relative tolerance.",
    "newton_max_it": "Maximum Newton iterations.",
    "linear_rtol": "Linear-solver relative tolerance.",
    "linear_max_it": "Maximum linear iterations.",
    "load_steps": "Fixed load increments per motion in the taped forward.",
    "load_steps_by_motion": "Per-motion override of load_steps, keyed by DOF.",
    "ramp_dt0": "Adaptive probe's first load fraction, in (0, 1].",
    "ramp_dt_min": "Smallest probe load fraction, in (0, 1].",
    "ramp_dt_max": "Largest probe load fraction, in (0, 1].",
    "ramp_grow": "Factor by which the probe grows a successful step; > 1.",
    "rescue_max_attempts": "Design-only rescue bisections on a full-load failure.",
    "rescue_move_limit": "MMA move-limit cap after a successful rescue.",
}


# ---------------------------------------------------------------------------
# Kind checks (derived from the dataclass annotations)
# ---------------------------------------------------------------------------

_KIND_BY_ANNOTATION: Dict[str, str] = {
    "float": "float",
    "int": "int",
    "bool": "bool",
    "str": "str",
    "Tuple[str, ...]": "str_tuple",
    "Tuple[float, ...]": "float_tuple",
    "Dict[str, float]": "float_map",
    "Dict[str, int]": "int_map",
    "Dict[str, Tuple[float, int]]": "ramp_map",
}

_TYPE_LABEL: Dict[str, str] = {
    "float": "float",
    "int": "int",
    "bool": "bool",
    "str": "str",
    "str_tuple": "list[str]",
    "float_tuple": "list[float]",
    "float_map": "map[str, float]",
    "int_map": "map[str, int]",
    "ramp_map": "map[str, [float, int]]",
}

_FIELD_KIND: Dict[str, str] = {}


def _build_field_kinds() -> None:
    for field in dataclasses.fields(Config):
        annotation = str(field.type)
        if annotation not in _KIND_BY_ANNOTATION:
            raise RuntimeError(
                "flexure_to.params has no kind rule for Config.%s (%r); add it to "
                "_KIND_BY_ANNOTATION" % (field.name, annotation))
        _FIELD_KIND[field.name] = _KIND_BY_ANNOTATION[annotation]


def _check_maps() -> None:
    """Fail loudly if a new Config field is not placed in a section."""
    fields = [field.name for field in dataclasses.fields(Config)]
    mapped = [field for section in SECTION_ORDER for field in SECTIONS[section]]
    duplicates = sorted({f for f in mapped if mapped.count(f) > 1})
    missing = sorted(set(fields) - set(mapped))
    extra = sorted(set(mapped) - set(fields))
    if duplicates or missing or extra:
        raise RuntimeError(
            "flexure_to.params section map is stale (duplicates=%s missing=%s "
            "unknown=%s); every Config field belongs to exactly one section"
            % (duplicates, missing, extra))
    for name, preset in PRESETS.items():
        unknown = sorted(set(preset) - set(fields) - set(_PRESET_META))
        if unknown:
            raise RuntimeError(
                "material preset %r sets unknown Config fields: %s"
                % (name, unknown))
    orphan_help = sorted(set(HELP) - set(fields))
    if orphan_help:
        raise RuntimeError(
            "flexure_to.params.HELP documents settings that do not exist: %s; "
            "the generated reference would carry a dead row"
            % (orphan_help,))


_build_field_kinds()
_check_maps()


# ---------------------------------------------------------------------------
# Coercion
# ---------------------------------------------------------------------------

def _show(value: Any) -> str:
    text = repr(value)
    return text if len(text) <= 60 else text[:57] + "..."


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _check_finite(name: str, value: float) -> float:
    if not math.isfinite(value):
        raise ConfigError("%s: expected a finite number, got %r" % (name, value))
    return value


def _coerce_float(name: str, value: Any) -> float:
    if not _is_number(value):
        raise ConfigError(
            "%s: expected a float, got %s (%s)"
            % (name, type(value).__name__, _show(value)))
    return _check_finite(name, float(value))


def _coerce_int(name: str, value: Any) -> int:
    if isinstance(value, bool):
        raise ConfigError(
            "%s: expected an int, got bool (%s)" % (name, _show(value)))
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float) and value.is_integer():
        return int(value)
    raise ConfigError(
        "%s: expected an int, got %s (%s)"
        % (name, type(value).__name__, _show(value)))


def _coerce_bool(name: str, value: Any) -> bool:
    if not isinstance(value, bool):
        raise ConfigError(
            "%s: expected a bool (true/false), got %s (%s)"
            % (name, type(value).__name__, _show(value)))
    return value


def _coerce_str(name: str, value: Any) -> str:
    if not isinstance(value, str):
        raise ConfigError(
            "%s: expected a string, got %s (%s)"
            % (name, type(value).__name__, _show(value)))
    return value


def _sequence(name: str, value: Any) -> List[Any]:
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ConfigError(
            "%s: expected a list, got %s (%s)"
            % (name, type(value).__name__, _show(value)))
    return list(value)


def _mapping(name: str, value: Any) -> Mapping[Any, Any]:
    if not isinstance(value, Mapping):
        raise ConfigError(
            "%s: expected a mapping, got %s (%s)"
            % (name, type(value).__name__, _show(value)))
    for key in value:
        if not isinstance(key, str):
            raise ConfigError(
                "%s: mapping keys must be strings, got %s (%s)"
                % (name, type(key).__name__, _show(key)))
    return value


def coerce(field: str, value: Any) -> Any:
    """Coerce one YAML value to the field's declared type; raise on a mismatch."""
    kind = _FIELD_KIND[field]
    name = "%s.%s" % (FIELD_SECTION[field], field)

    if kind == "float":
        return _coerce_float(name, value)
    if kind == "int":
        return _coerce_int(name, value)
    if kind == "bool":
        return _coerce_bool(name, value)
    if kind == "str":
        return _coerce_str(name, value)
    if kind == "str_tuple":
        items = _sequence(name, value)
        out = []
        for index, item in enumerate(items):
            if not isinstance(item, str):
                raise ConfigError(
                    "%s[%d]: expected a string, got %s (%s)"
                    % (name, index, type(item).__name__, _show(item)))
            out.append(item)
        return tuple(out)
    if kind == "float_tuple":
        items = _sequence(name, value)
        return tuple(
            _coerce_float("%s[%d]" % (name, index), item)
            for index, item in enumerate(items))
    if kind == "float_map":
        out_map = {}
        for key, item in _mapping(name, value).items():
            out_map[key] = _coerce_float("%s[%s]" % (name, key), item)
        return out_map
    if kind == "int_map":
        out_map = {}
        for key, item in _mapping(name, value).items():
            out_map[key] = _coerce_int("%s[%s]" % (name, key), item)
        return out_map
    if kind == "ramp_map":
        out_map = {}
        for key, item in _mapping(name, value).items():
            spec = _sequence("%s[%s]" % (name, key), item)
            if len(spec) != 2:
                raise ConfigError(
                    "%s[%s]: expected [start_mm, n_ramp_cycles], got %s"
                    % (name, key, _show(item)))
            out_map[key] = (
                _coerce_float("%s[%s][0]" % (name, key), spec[0]),
                _coerce_int("%s[%s][1]" % (name, key), spec[1]),
            )
        return out_map
    raise ConfigError("%s: unsupported field kind %r" % (name, kind))  # pragma: no cover


# ---------------------------------------------------------------------------
# Key resolution and suggestions
# ---------------------------------------------------------------------------

def _suggest(word: str, candidates: Sequence[str]) -> str:
    matches = difflib.get_close_matches(word, list(candidates), n=1, cutoff=0.55)
    return (" (did you mean %r?)" % matches[0]) if matches else ""


def _suggest_dotted(section: str, field: str) -> str:
    matches = difflib.get_close_matches(
        field, list(SECTIONS[section]), n=1, cutoff=0.55)
    return (" (did you mean %r?)" % ("%s.%s" % (section, matches[0]))
            if matches else "")


def _valid_in(section: str) -> str:
    fields = SECTIONS[section]
    if not fields:
        return ("the %s section has no settings; %s"
                % (section, _EMPTY_SECTION[section]))
    return "valid settings in %s: %s" % (section, ", ".join(fields))


def _check_setting_path(section: str, field: str, where: str) -> str:
    """Validate ``section.field`` and return the dotted name."""
    if section not in SECTIONS:
        raise ConfigError(
            "unknown section %r in %s%s; sections are: %s"
            % (section, where, _suggest(section, SECTION_ORDER),
               ", ".join(SECTION_ORDER)))
    if field not in FIELD_SECTION or FIELD_SECTION[field] != section:
        # A field placed in the wrong section is a common slip; name both.
        if field in FIELD_SECTION:
            raise ConfigError(
                "%r in %s belongs under %s, i.e. %s.%s"
                % (field, where, FIELD_SECTION[field],
                   FIELD_SECTION[field], field))
        raise ConfigError(
            "unknown setting %r in %s%s; %s"
            % (field, where, _suggest_dotted(section, field),
               _valid_in(section)))
    return "%s.%s" % (section, field)


def _check_preset(name: str, where: str) -> str:
    if not isinstance(name, str):
        raise ConfigError(
            "material preset in %s must be a name, got %s (%s)"
            % (where, type(name).__name__, _show(name)))
    if name not in PRESETS:
        raise ConfigError(
            "unknown material preset %r in %s%s; presets are: %s"
            % (name, where, _suggest(name, list(PRESETS)),
               ", ".join(sorted(PRESETS))))
    return name


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

class _UniqueKeyLoader(yaml.SafeLoader):
    """A SafeLoader that refuses a key given twice.

    ``SafeLoader`` silently keeps the last duplicate, which turns a copy-paste
    mistake into a run with a different setting and no warning.
    """

    def construct_mapping(self, node, deep=False):
        seen = set()
        for key_node, _ in node.value:
            if isinstance(key_node, yaml.ScalarNode):
                key = self.construct_object(key_node, deep=deep)
                if key in seen:
                    raise ConfigError("setting %r is given twice" % key)
                seen.add(key)
        return super().construct_mapping(node, deep=deep)


def load_run(path: Any) -> Dict[str, Any]:
    """Read a run file into its raw YAML mapping (no validation)."""
    try:
        with open(os.fspath(path), "r") as fh:
            data = yaml.load(fh, Loader=_UniqueKeyLoader)
    except OSError as exc:
        raise ConfigError("cannot read run file %r: %s" % (os.fspath(path), exc))
    except yaml.YAMLError as exc:
        raise ConfigError("run file %r is not valid YAML: %s"
                          % (os.fspath(path), exc))
    if data is None:
        raise ConfigError(
            "run file %r is empty; it would run the default configuration"
            % os.fspath(path))
    if not isinstance(data, Mapping):
        raise ConfigError(
            "run file %r must contain a mapping of sections, got %s"
            % (os.fspath(path), type(data).__name__))
    return dict(data)


def _material_entry(value: Any, where: str) -> Tuple[Optional[str], Dict[str, Any]]:
    """Split a ``material`` value into ``(preset name, explicit fields)``."""
    if isinstance(value, str):
        return _check_preset(value, where), {}
    if not isinstance(value, Mapping):
        raise ConfigError(
            "material: expected a preset name or a mapping, got %s (%s)"
            % (type(value).__name__, _show(value)))
    extra = dict(value)
    preset = extra.pop("preset", None)
    if preset is not None:
        preset = _check_preset(preset, where)
    return preset, extra


def _collect(data: Mapping[str, Any]) -> Tuple[Optional[str], Dict[str, Any]]:
    """Flatten a YAML mapping into ``(preset name, {dotted: raw value})``."""
    preset_name: Optional[str] = None
    settings: Dict[str, Any] = {}
    seen: Dict[str, str] = {}

    def add(dotted: str, value: Any) -> None:
        if dotted in settings:
            raise ConfigError("setting %r is given twice" % dotted)
        settings[dotted] = value

    for key, value in data.items():
        if not isinstance(key, str):
            raise ConfigError(
                "run file keys must be strings, got %s (%s)"
                % (type(key).__name__, _show(key)))

        if "." in key:
            section, field = key.split(".", 1)
            if (section, field) == ("material", "preset"):
                preset_name = _check_preset(value, "the run file")
                continue
            dotted = _check_setting_path(section, field, "the run file")
            add(dotted, value)
            continue

        if key == "material":
            preset, extra = _material_entry(value, "the run file")
            if preset is not None:
                if preset_name is not None and preset_name != preset:
                    raise ConfigError(
                        "material preset is given twice (%r and %r)"
                        % (preset_name, preset))
                preset_name = preset
            for field, item in extra.items():
                dotted = _check_setting_path("material", str(field),
                                             "the material section")
                add(dotted, item)
            continue

        if key in SECTIONS:
            if not SECTIONS[key]:
                if value not in (None, {}):
                    raise ConfigError(
                        "the %s section has no settings; %s"
                        % (key, _EMPTY_SECTION[key]))
                continue
            if not isinstance(value, Mapping):
                raise ConfigError(
                    "%s: expected a mapping of settings, got %s (%s)"
                    % (key, type(value).__name__, _show(value)))
            for field, item in value.items():
                dotted = _check_setting_path(key, str(field),
                                             "the %s section" % key)
                add(dotted, item)
            continue

        # A bare field name at the top level: the user forgot the section.
        if key in FIELD_SECTION:
            raise ConfigError(
                "top-level setting %r needs a section; write %r"
                % (key, "%s.%s" % (FIELD_SECTION[key], key)))
        raise ConfigError(
            "unknown section or setting %r in the run file%s; sections are: %s"
            % (key, _suggest(key, SECTION_ORDER), ", ".join(SECTION_ORDER)))
    return preset_name, settings


def _parse_override(item: Any) -> Tuple[str, Any]:
    """Parse one ``--set`` item: ``'key=value'`` or an already-split pair."""
    if isinstance(item, (tuple, list)):
        if len(item) != 2:
            raise ConfigError("--set expects KEY=VALUE, got %r" % (item,))
        return str(item[0]), item[1]
    if not isinstance(item, str) or "=" not in item:
        raise ConfigError("--set expects KEY=VALUE, got %r" % (item,))
    key, text = item.split("=", 1)
    key = key.strip()
    if not key:
        raise ConfigError("--set expects KEY=VALUE, got %r" % (item,))
    try:
        value = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ConfigError("--set %s: value %r is not valid YAML: %s"
                          % (key, text, exc))
    return key, value


def _add_override(preset_name: Optional[str], settings: Dict[str, Any],
                  key: str, value: Any) -> Optional[str]:
    if key == "material":
        return _check_preset(value, "--set")
    if key == "material.preset":
        return _check_preset(value, "--set")
    if "." not in key:
        if key in FIELD_SECTION:
            raise ConfigError(
                "--set %r needs its section; write --set %s=..."
                % (key, "%s.%s" % (FIELD_SECTION[key], key)))
        raise ConfigError(
            "unknown --set key %r%s" % (key, _suggest(key, DOTTED_FIELDS)))
    section, field = key.split(".", 1)
    dotted = _check_setting_path(section, field, "--set")
    # A list-valued setting is friendly on the command line: `--set
    # motion.compliant_dofs=tz,rz` is the same as `[tz, rz]`.
    if isinstance(value, str) and _FIELD_KIND[field] in ("str_tuple", "float_tuple"):
        value = [part.strip() for part in value.split(",") if part.strip()]
    settings[dotted] = value          # --set wins, in order
    return preset_name


def resolve(path: Any, overrides: Optional[Iterable[Any]] = None
            ) -> Tuple[Config, Dict[str, Any]]:
    """Resolve a run file into ``(Config, resolved dotted settings)``.

    ``overrides`` is an iterable of ``"key=value"`` strings or ``(key, value)``
    pairs, applied in order and after the file (``--set`` semantics).
    """
    return resolve_mapping(load_run(path), overrides=overrides)


def resolve_mapping(data: Mapping[str, Any],
                    overrides: Optional[Iterable[Any]] = None
                    ) -> Tuple[Config, Dict[str, Any]]:
    """Resolve an in-memory run mapping into ``(Config, resolved settings)."""
    preset_name, settings = _collect(data)
    for item in (overrides or ()):
        key, value = _parse_override(item)
        preset_name = _add_override(preset_name, settings, key, value)

    kwargs: Dict[str, Any] = {}
    if preset_name is not None:
        for field, value in PRESETS[preset_name].items():
            if field in _PRESET_META:
                continue
            kwargs[field] = coerce(field, value)
    for dotted, raw in settings.items():
        field = dotted.split(".", 1)[1]
        kwargs[field] = coerce(field, raw)

    try:
        config = Config().with_overrides(**kwargs)
    except (TypeError, ValueError) as exc:
        raise ConfigError(str(exc)) from exc
    return config, resolved_settings(config, preset_name)


def effective_initial_ceiling(config: Config) -> Dict[str, float]:
    """The cycle-1 ceiling of every motion, resolved to a number.

    A stored run has to pin the stroke it started at. The empty map means
    "whatever this tree's standard start is", and that default can move between
    releases; the per-motion values keep an old record readable under the tree
    that reads it.
    """
    return {name: float(config.initial_ceiling_for(name)) for name in ALL_DOFS}


def _setting_value(config: Config, section: str, field: str) -> Any:
    if (section, field) == ("motion", "initial_ceiling"):
        return effective_initial_ceiling(config)
    return getattr(config, field)


def resolved_settings(config: Config,
                      preset: Optional[str] = None) -> Dict[str, Any]:
    """Every Config field as a dotted key, plus the chosen material preset."""
    out: Dict[str, Any] = {}
    if preset is not None:
        out["material.preset"] = preset
    for section in SECTION_ORDER:
        for field in SECTIONS[section]:
            out["%s.%s" % (section, field)] = _setting_value(
                config, section, field)
    return out


# ---------------------------------------------------------------------------
# Serialisation
# ---------------------------------------------------------------------------

def _plain(value: Any) -> Any:
    """Convert tuples to lists so YAML/JSON emit a plain document."""
    if isinstance(value, tuple):
        return [_plain(item) for item in value]
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    return value


def dump_mapping(config: Config,
                 preset: Optional[str] = DEFAULT_PRESET) -> Dict[str, Any]:
    """The sectioned, fully explicit run mapping for ``config``."""
    doc: Dict[str, Any] = {}
    for section in SECTION_ORDER:
        fields = SECTIONS[section]
        if not fields:
            continue
        body: Dict[str, Any] = {}
        if section == "material" and preset is not None:
            _check_preset(preset, "dump_mapping")
            body["preset"] = preset
        for field in fields:
            body[field] = _plain(_setting_value(config, section, field))
        doc[section] = body
    return doc


def dump_yaml(config: Config, preset: Optional[str] = DEFAULT_PRESET) -> str:
    """Serialise ``config`` as a complete, re-loadable run file."""
    return yaml.safe_dump(dump_mapping(config, preset), sort_keys=False,
                          default_flow_style=False)


# ---------------------------------------------------------------------------
# Description (JSON schema / reference table)
# ---------------------------------------------------------------------------

def _default_of(field: dataclasses.Field) -> Any:
    if field.default is not dataclasses.MISSING:
        return _plain(field.default)
    if field.default_factory is not dataclasses.MISSING:
        return _plain(field.default_factory())
    return None


def describe() -> List[Dict[str, Any]]:
    """The JSON-ready schema: one entry per Config setting.

    Each entry holds the dotted ``name``, its ``type``, the ``default``, whether
    the default comes from the ``fibreflex40d`` preset, and a short ``help``
    where one exists.
    """
    fields = {field.name: field for field in dataclasses.fields(Config)}
    preset_fields = set(PRESETS[DEFAULT_PRESET]) - set(_PRESET_META)
    out: List[Dict[str, Any]] = []
    for section in SECTION_ORDER:
        for name in SECTIONS[section]:
            field = fields[name]
            out.append({
                "name": "%s.%s" % (section, name),
                "section": section,
                "type": _TYPE_LABEL[_FIELD_KIND[name]],
                "default": _default_of(field),
                "preset_sourced": name in preset_fields,
                "preset": DEFAULT_PRESET if name in preset_fields else None,
                "help": HELP.get(name, ""),
            })
    return out


def describe_json(indent: int = 2) -> str:
    """``describe()`` serialised as JSON."""
    return json.dumps(describe(), indent=indent)


def preset_info(name: str) -> Dict[str, Any]:
    """A preset's values plus its ``calibrated`` provenance flag."""
    _check_preset(name, "preset_info")
    return dict(PRESETS[name])


# ---------------------------------------------------------------------------
# Generated documentation
# ---------------------------------------------------------------------------

_DOC_EXAMPLE = """\
# A complete run: FiberFlex 40D, 7 mm tz stroke, 80 cycles.
mesh:
  cube_size_mm: 40.0
  n: 40
  filter_radius: 3.0
  beta_ramp: true
  beta_end_value: 16.0
  beta_start_fraction: 0.5
  beta_end_fraction: 0.95

material: fibreflex40d

motion:
  compliant_dofs: [tz]
  translation_load_mm: 7.0
  rotation_load_rad: 0.4
  load_steps_by_motion: {tz: 56}
  load_ramp: adaptive

optimise:
  n_cycles: 80
  move_limit: 0.2

solver:
  load_steps: 14
"""

_DOC_HEADER = """\
# Run configuration

A run is one YAML file. It resolves to a single `Config`; nothing about the
problem is hidden in command-line flags. The same dotted namespace is used in
the file, in `--set`, in `describe` and in this table.

Validate a file without starting a solve:

```bash
python3 -m flexure_to.cli check run.yaml
```

Run it:

```bash
python3 -m flexure_to.cli run run.yaml --out runs/control
```

Override one setting without editing the file (`--set` is repeatable and wins
over the file):

```bash
python3 -m flexure_to.cli run run.yaml --out runs/probe --set mesh.n=32 --set optimise.n_cycles=20
```

Settings may be written nested (`mesh: {n: 40}`) or as dotted keys
(`mesh.n: 40`). List values use YAML flow syntax
(`--set motion.compliant_dofs=[tx,tz]`), or bare commas for a tuple setting
(`--set motion.compliant_dofs=tx,tz`). A key that is omitted keeps its default
from the table below. Unknown keys, wrong types and values the configuration
rejects are errors; the message names the closest valid key. A value the
pipeline cannot honour is refused with the setting's name and the reason —
nothing is clamped silently, so a run file that validates runs the problem it
says it does.

The commands are `run`, `check`, `describe`, `export`, `view` and `doctor`. Exit codes
are stable: `0` success, `2` configuration error, `3` the solve failed, `4` the
export printability gate refused the artefact.

## Material presets

`material` names a preset instead of listing the material fields:

```yaml
material: fibreflex40d
```

or names one and overrides individual fields:

```yaml
material:
  preset: varioshore-foamed
  solid_E_mpa: 25.0
```

Explicit fields always win over the preset, in the file and on the command
line alike. A named preset is recorded provenance, not a silent default: a run
file written from a resolved configuration lists the preset and the values it
produced.

{PRESET_TABLE}
## Example run file

```yaml
{EXAMPLE}```

The `objective` section carries no settings: the objective is fixed, and the
linearity (force-shape) seam is implemented but not wired into the taped cycle,
so a run file that names it is refused rather than silently ignored.

The `export` section carries no solver settings: exporting is the
`export --run DIR` subcommand, which reads the run directory rather than a
setting in the file.

## Settings by section
"""

def _fmt_default(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return ""
    if isinstance(value, str):
        return "`%s`" % value
    if isinstance(value, list):
        return "`[%s]`" % ", ".join(_fmt_default(item).strip("`") for item in value)
    if isinstance(value, dict):
        if not value:
            return "`{}`"
        return "`{%s}`" % ", ".join(
            "%s: %s" % (key, _fmt_default(item).strip("`"))
            for key, item in value.items())
    return "`%s`" % value


def _preset_table() -> str:
    header = (
        "| Preset | Solid E (MPa) | Poisson | C20/C10 | C30/C10 | Void E (MPa) "
        "| Void Poisson | Blend top (MPa) | Calibrated | Note |\n"
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n"
    )
    rows = []
    for name in sorted(PRESETS):
        info = PRESETS[name]
        rows.append(
            "| `%s` | %g | %g | %g | %g | %g | %g | %g | %s | %s |"
            % (name, info["solid_E_mpa"], info["poissons_ratio"],
               info["yeoh_c20_ratio"], info["yeoh_c30_ratio"],
               info["void_E_mpa"], info["void_poissons_ratio"],
               info["void_blend_soft_E_mpa"],
               "yes" if info["calibrated"] else "**no**",
               info["description"]))
    return header + "\n".join(rows) + "\n"


def _section_table(section: str) -> str:
    rows = [entry for entry in describe() if entry["section"] == section]
    if not rows:
        note = _EMPTY_SECTION[section]
        note = note[0].upper() + note[1:]
        if not note.endswith("."):
            note += "."
        return "_No settings._ %s\n" % note
    lines = [
        "| Setting | Type | Default | From preset | Help |",
        "| --- | --- | --- | --- | --- |",
    ]
    for entry in rows:
        lines.append("| `%s` | %s | %s | %s | %s |"
                     % (entry["name"], entry["type"],
                        _fmt_default(entry["default"]),
                        "yes" if entry["preset_sourced"] else "",
                        entry["help"]))
    return "\n".join(lines) + "\n"


def write_docs(path: Any) -> str:
    """Write the generated reference document to ``path``; return the path."""
    example = _DOC_EXAMPLE
    parts = [_DOC_HEADER.replace("{PRESET_TABLE}", _preset_table())
             .replace("{EXAMPLE}", example)]
    for section in SECTION_ORDER:
        parts.append("### %s\n\n%s" % (section, _section_table(section)))
    text = "\n".join(parts).rstrip() + "\n"
    destination = os.fspath(path)
    parent = os.path.dirname(os.path.abspath(destination))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(destination, "w") as fh:
        fh.write(text)
    return destination
