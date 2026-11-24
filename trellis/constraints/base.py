from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
import open3d as o3d


@dataclass
class ConstraintComponent:
    name: str
    tag: str
    mesh: o3d.geometry.TriangleMesh
    aux: Dict | None = None


@dataclass
class ConstraintResult:
    mesh: o3d.geometry.TriangleMesh
    aux: Optional[dict] = None
    components: List[ConstraintComponent] = field(default_factory=list)


class GeometryConstraint(ABC):
    """Base interface for geometry constraints.

    `constraint_tag` is the coarse downstream routing signal used by Trellis2.
    Families may expose richer metadata in aux, but they currently compile down to:
    - "hull": positive geometric anchor
    - "avoidance": negative keep-out region
    - "touchable": bounded top/bottom touch region plus an outward no-cross zone
    """

    constraint_tag: str = "hull"
    family_group: str = "hull"
    display_name: str = "Geometry Constraint"

    @classmethod
    def gallery_variants(cls) -> Sequence[tuple[str, dict]]:
        return (("default", {}),)

    def _empty_result(self, aux: Optional[dict] = None) -> ConstraintResult:
        return ConstraintResult(mesh=o3d.geometry.TriangleMesh(), aux=aux or {}, components=[])

    def _single_component_result(
        self,
        mesh: o3d.geometry.TriangleMesh,
        aux: Optional[dict] = None,
        *,
        name: Optional[str] = None,
        tag: Optional[str] = None,
    ) -> ConstraintResult:
        component_name = str(name or self.__class__.__name__)
        component_tag = str(tag or self.constraint_tag).lower()
        component = ConstraintComponent(
            name=component_name,
            tag=component_tag,
            mesh=mesh,
            aux=dict(aux or {}),
        )
        return ConstraintResult(mesh=mesh, aux=dict(aux or {}), components=[component])

    def _merge_component_meshes(self, components: Sequence[ConstraintComponent]) -> o3d.geometry.TriangleMesh:
        from ..utils.render_utils import merge_meshes_o3d

        meshes = [component.mesh for component in components if component.mesh is not None and component.mesh.has_vertices()]
        if len(meshes) == 0:
            return o3d.geometry.TriangleMesh()
        return merge_meshes_o3d(meshes)

    def _composite_result(
        self,
        components: Sequence[ConstraintComponent],
        aux: Optional[dict] = None,
    ) -> ConstraintResult:
        component_list = list(components)
        merged = self._merge_component_meshes(component_list)
        return ConstraintResult(mesh=merged, aux=dict(aux or {}), components=component_list)

    @abstractmethod
    def apply(
        self,
        mesh: o3d.geometry.TriangleMesh,
        rng: Optional[np.random.Generator] = None,
        context: Optional[dict] = None,
    ) -> ConstraintResult:
        raise NotImplementedError
