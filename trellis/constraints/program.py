from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np
import open3d as o3d

from .base import ConstraintComponent, ConstraintResult, GeometryConstraint
from .common import mesh_empty
from .registry import build_constraint


@dataclass
class ProgramEntry:
    constraint: GeometryConstraint
    weight: float
    name: str


@dataclass
class ProgramFamily:
    name: str
    enabled_probability: float
    entries: List[ProgramEntry]


class ConstraintProgram(GeometryConstraint):
    family_group = "program"
    display_name = "Constraint Program"

    def __init__(
        self,
        families: Optional[Sequence[dict]] = None,
        *,
        positive_families: Optional[Sequence[dict]] = None,
        negative_families: Optional[Sequence[dict]] = None,
        coupled_families: Optional[Sequence[dict]] = None,
        require_any: bool = True,
        per_family_max_attempts: int = 3,
    ):
        if families is not None:
            self.families = self._build_families(families)
        else:
            self.families = self._build_legacy_families(
                positive_families=positive_families or [],
                negative_families=negative_families or [],
                coupled_families=coupled_families or [],
            )
        self.require_any = bool(require_any)
        self.per_family_max_attempts = max(1, int(per_family_max_attempts))

    def _build_entries(self, specs: Sequence[dict]) -> List[ProgramEntry]:
        out: List[ProgramEntry] = []
        for spec in specs:
            weight = float(spec.get("weight", 1.0))
            if weight <= 0.0:
                continue
            constraint = build_constraint({"name": spec["name"], "args": spec.get("args", {})})
            out.append(ProgramEntry(constraint=constraint, weight=weight, name=str(spec["name"])))
        return out

    def _build_families(self, specs: Sequence[dict]) -> List[ProgramFamily]:
        out: List[ProgramFamily] = []
        for spec in specs:
            family_name = str(spec.get("family", spec.get("name", ""))).strip().lower()
            if not family_name:
                raise ValueError(f"ConstraintProgram family missing name: {spec}")
            enabled_probability = float(spec.get("enabled_probability", spec.get("enabled_prob", 1.0)))
            entries = self._build_entries(spec.get("members", spec.get("constraints", [])))
            if not entries:
                continue
            out.append(
                ProgramFamily(
                    name=family_name,
                    enabled_probability=float(np.clip(enabled_probability, 0.0, 1.0)),
                    entries=entries,
                )
            )
        return out

    def _build_legacy_families(
        self,
        *,
        positive_families: Sequence[dict],
        negative_families: Sequence[dict],
        coupled_families: Sequence[dict],
    ) -> List[ProgramFamily]:
        legacy_specs = []
        if positive_families:
            legacy_specs.append({"family": "positive", "enabled_probability": 1.0, "members": list(positive_families)})
        if negative_families:
            legacy_specs.append({"family": "negative", "enabled_probability": 1.0, "members": list(negative_families)})
        if coupled_families:
            legacy_specs.append({"family": "coupled", "enabled_probability": 1.0, "members": list(coupled_families)})
        return self._build_families(legacy_specs)

    @staticmethod
    def _components_from_result(constraint: GeometryConstraint, result: ConstraintResult) -> List[ConstraintComponent]:
        if result.components:
            return list(result.components)
        if mesh_empty(result.mesh):
            return []
        return [
            ConstraintComponent(
                name=constraint.__class__.__name__,
                tag=constraint.constraint_tag,
                mesh=result.mesh,
                aux=result.aux or {},
            )
        ]

    @staticmethod
    def _weighted_permutation(entries: Sequence[ProgramEntry], rng: np.random.Generator) -> List[ProgramEntry]:
        pool = list(entries)
        ordered: List[ProgramEntry] = []
        while pool:
            weights = np.asarray([max(entry.weight, 1e-8) for entry in pool], dtype=np.float64)
            weights /= float(weights.sum())
            idx = int(rng.choice(len(pool), p=weights))
            ordered.append(pool.pop(idx))
        return ordered

    def _sample_enabled_families(self, rng: np.random.Generator) -> List[ProgramFamily]:
        enabled = [family for family in self.families if rng.random() < family.enabled_probability]
        if enabled or (not self.require_any) or (not self.families):
            return enabled
        weights = np.asarray([max(family.enabled_probability, 1e-8) for family in self.families], dtype=np.float64)
        weights /= float(weights.sum())
        chosen = int(rng.choice(len(self.families), p=weights))
        return [self.families[chosen]]

    def _sample_family(
        self,
        family: ProgramFamily,
        mesh: o3d.geometry.TriangleMesh,
        rng: np.random.Generator,
        context: Optional[dict],
    ) -> tuple[List[ConstraintComponent], Optional[dict]]:
        attempts_meta = []
        for entry in self._weighted_permutation(family.entries, rng):
            for attempt in range(self.per_family_max_attempts):
                result = entry.constraint.apply(mesh, rng=rng, context=context)
                components = self._components_from_result(entry.constraint, result)
                attempts_meta.append(
                    {
                        "member": entry.name,
                        "attempt": int(attempt + 1),
                        "empty": len(components) == 0,
                    }
                )
                if components:
                    return components, {
                        "family": family.name,
                        "member": entry.name,
                        "attempts": attempts_meta,
                    }
        return [], {
            "family": family.name,
            "member": None,
            "attempts": attempts_meta,
            "empty_reason": "all_members_empty",
        }

    def apply(
        self,
        mesh: o3d.geometry.TriangleMesh,
        rng: Optional[np.random.Generator] = None,
        context: Optional[dict] = None,
    ) -> ConstraintResult:
        rng = rng or np.random.default_rng()
        enabled_families = self._sample_enabled_families(rng)
        components: List[ConstraintComponent] = []
        family_choices: List[dict] = []
        for family in enabled_families:
            family_components, family_meta = self._sample_family(family, mesh, rng, context)
            if family_meta is not None:
                family_choices.append(family_meta)
            components.extend(family_components)
        if not components:
            return self._empty_result(
                {
                    "empty_reason": "program_selected_no_components",
                    "enabled_families": [family.name for family in enabled_families],
                    "family_choices": family_choices,
                }
            )
        return self._composite_result(
            components,
            {
                "enabled_families": [family.name for family in enabled_families],
                "family_choices": family_choices,
                "selected_members": [choice["member"] for choice in family_choices if choice.get("member")],
            },
        )
