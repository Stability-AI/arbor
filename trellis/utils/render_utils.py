import torch
import numpy as np
from tqdm import tqdm
import utils3d
from PIL import Image
import open3d as o3d

from ..representations import Octree, Gaussian, MeshExtractResult
from ..modules import sparse as sp
from .random_utils import sphere_hammersley_sequence


def mesh_o3d_to_representation(
    mesh: o3d.geometry.TriangleMesh,
    device='cuda',
    use_vertex_colors: bool = False,
    default_color=(0.7, 0.7, 0.7),
) -> MeshExtractResult:
    verts_np = np.asarray(mesh.vertices)
    faces_np = np.asarray(mesh.triangles)

    verts = torch.tensor(verts_np, dtype=torch.float32, device=device)
    faces = torch.tensor(faces_np, dtype=torch.long, device=device)

    vertex_attrs = None
    if use_vertex_colors:
        if mesh.has_vertex_colors() and len(mesh.vertex_colors) == len(mesh.vertices):
            colors_np = np.asarray(mesh.vertex_colors, dtype=np.float32)
        else:
            colors_np = np.full((verts_np.shape[0], 3), np.asarray(default_color, dtype=np.float32), dtype=np.float32)
        vertex_attrs = torch.tensor(colors_np, dtype=torch.float32, device=device)

    return MeshExtractResult(vertices=verts, faces=faces, vertex_attrs=vertex_attrs)


def render_mesh_o3d_snapshot(
    mesh: o3d.geometry.TriangleMesh,
    resolution: int = 512,
    mesh_channel: str = 'normal',
) -> torch.Tensor:
    """4-view snapshot of o3d mesh. Returns (3, 2*res, 2*res) float tensor in [0,1]."""
    use_vertex_colors = str(mesh_channel).lower() == 'color'
    repr_ = mesh_o3d_to_representation(mesh, use_vertex_colors=use_vertex_colors)
    result = render_snapshot(repr_, resolution=resolution, mesh_channel=mesh_channel)

    key = 'color' if use_vertex_colors else 'normal'
    if key not in result:
        key = 'normal' if 'normal' in result else next(iter(result.keys()))

    frames = result[key]
    image = torch.zeros(3, resolution * 2, resolution * 2)
    for j, f in enumerate(frames):
        r, c = j // 2, j % 2
        t = torch.from_numpy(f).permute(2, 0, 1).float() / 255.0
        image[:, r * resolution:(r + 1) * resolution, c * resolution:(c + 1) * resolution] = t
    return image


def render_mesh_o3d_to_video_frames(
    mesh: o3d.geometry.TriangleMesh,
    num_frames: int = 120,
    resolution: int = 512,
    mesh_channel: str = 'normal',
    **kwargs,
) -> list:
    """Render o3d mesh to list of video frames (H,W,3 uint8)."""
    use_vertex_colors = str(mesh_channel).lower() == 'color'
    repr_ = mesh_o3d_to_representation(mesh, use_vertex_colors=use_vertex_colors)
    video = render_video(
        repr_,
        num_frames=num_frames,
        resolution=resolution,
        verbose=False,
        mesh_channel=mesh_channel,
        **kwargs,
    )

    key = 'color' if use_vertex_colors else 'normal'
    if key not in video:
        key = 'normal' if 'normal' in video else next(iter(video.keys()))

    return [np.clip(f, 0, 255).astype(np.uint8) for f in video[key]]


def merge_meshes_o3d(meshes: list, preserve_vertex_colors: bool = False) -> o3d.geometry.TriangleMesh:
    if not meshes:
        return o3d.geometry.TriangleMesh()

    merged = o3d.geometry.TriangleMesh()
    all_verts, all_faces, all_colors = [], [], []
    voff = 0

    for m in meshes:
        v = np.asarray(m.vertices)
        f = np.asarray(m.triangles)
        if v.shape[0] == 0 or f.shape[0] == 0:
            continue

        all_verts.append(v)
        all_faces.append(f + voff)

        if preserve_vertex_colors:
            if m.has_vertex_colors() and len(m.vertex_colors) == len(m.vertices):
                c = np.asarray(m.vertex_colors, dtype=np.float64)
            else:
                c = np.full((v.shape[0], 3), 0.7, dtype=np.float64)
            all_colors.append(c)

        voff += len(v)

    if len(all_verts) == 0:
        return o3d.geometry.TriangleMesh()

    merged.vertices = o3d.utility.Vector3dVector(np.vstack(all_verts))
    merged.triangles = o3d.utility.Vector3iVector(np.vstack(all_faces))

    if preserve_vertex_colors and len(all_colors) > 0:
        merged.vertex_colors = o3d.utility.Vector3dVector(np.vstack(all_colors))

    return merged


def yaw_pitch_r_fov_to_extrinsics_intrinsics(yaws, pitchs, rs, fovs):
    is_list = isinstance(yaws, list)
    if not is_list:
        yaws = [yaws]
        pitchs = [pitchs]
    if not isinstance(rs, list):
        rs = [rs] * len(yaws)
    if not isinstance(fovs, list):
        fovs = [fovs] * len(yaws)
    extrinsics = []
    intrinsics = []
    for yaw, pitch, r, fov in zip(yaws, pitchs, rs, fovs):
        fov = torch.deg2rad(torch.tensor(float(fov))).cuda()
        yaw = torch.tensor(float(yaw)).cuda()
        pitch = torch.tensor(float(pitch)).cuda()
        orig = torch.tensor([
            torch.sin(yaw) * torch.cos(pitch),
            torch.cos(yaw) * torch.cos(pitch),
            torch.sin(pitch),
        ]).cuda() * r
        extr = utils3d.torch.extrinsics_look_at(orig, torch.tensor([0, 0, 0]).float().cuda(), torch.tensor([0, 0, 1]).float().cuda())
        intr = utils3d.torch.intrinsics_from_fov_xy(fov, fov)
        extrinsics.append(extr)
        intrinsics.append(intr)
    if not is_list:
        extrinsics = extrinsics[0]
        intrinsics = intrinsics[0]
    return extrinsics, intrinsics


def get_renderer(sample, **kwargs):
    # Import renderers lazily so training does not pay mesh-renderer JIT at startup.
    from ..renderers import GaussianRenderer, MeshRenderer, OctreeRenderer

    if isinstance(sample, Octree):
        renderer = OctreeRenderer()
        renderer.rendering_options.resolution = kwargs.get('resolution', 512)
        renderer.rendering_options.near = kwargs.get('near', 0.8)
        renderer.rendering_options.far = kwargs.get('far', 1.6)
        renderer.rendering_options.bg_color = kwargs.get('bg_color', (0, 0, 0))
        renderer.rendering_options.ssaa = kwargs.get('ssaa', 4)
        renderer.pipe.primitive = sample.primitive
    elif isinstance(sample, Gaussian):
        renderer = GaussianRenderer()
        renderer.rendering_options.resolution = kwargs.get('resolution', 512)
        renderer.rendering_options.near = kwargs.get('near', 0.8)
        renderer.rendering_options.far = kwargs.get('far', 1.6)
        renderer.rendering_options.bg_color = kwargs.get('bg_color', (0, 0, 0))
        renderer.rendering_options.ssaa = kwargs.get('ssaa', 1)
        renderer.pipe.kernel_size = kwargs.get('kernel_size', 0.1)
        renderer.pipe.use_mip_gaussian = True
    elif isinstance(sample, MeshExtractResult):
        renderer = MeshRenderer()
        renderer.rendering_options.resolution = kwargs.get('resolution', 512)
        renderer.rendering_options.near = kwargs.get('near', 1)
        renderer.rendering_options.far = kwargs.get('far', 100)
        renderer.rendering_options.bg_color = kwargs.get('bg_color', (0, 0, 0))
        renderer.rendering_options.ssaa = kwargs.get('ssaa', 4)
    else:
        raise ValueError(f'Unsupported sample type: {type(sample)}')
    return renderer


def render_frames(sample, extrinsics, intrinsics, options={}, colors_overwrite=None, verbose=True, **kwargs):
    renderer = get_renderer(sample, **options)
    rets = {}
    mesh_channel = str(kwargs.get('mesh_channel', 'normal')).lower()

    for j, (extr, intr) in tqdm(enumerate(zip(extrinsics, intrinsics)), desc='Rendering', disable=not verbose):
        if isinstance(sample, MeshExtractResult):
            if mesh_channel == 'color':
                res = renderer.render(sample, extr, intr, return_types=['mask', 'color'])
                color = res['color']
                if 'mask' in res:
                    color = color * res['mask'].unsqueeze(0).to(color.dtype)
                if 'color' not in rets:
                    rets['color'] = []
                rets['color'].append(np.clip(color.detach().cpu().numpy().transpose(1, 2, 0) * 255, 0, 255).astype(np.uint8))
            else:
                res = renderer.render(sample, extr, intr)
                normal = res['normal']
                if 'mask' in res:
                    normal = normal * res['mask'].unsqueeze(0).to(normal.dtype)
                if 'normal' not in rets:
                    rets['normal'] = []
                rets['normal'].append(np.clip(normal.detach().cpu().numpy().transpose(1, 2, 0) * 255, 0, 255).astype(np.uint8))
        else:
            res = renderer.render(sample, extr, intr, colors_overwrite=colors_overwrite)
            if 'color' not in rets:
                rets['color'] = []
            if 'depth' not in rets:
                rets['depth'] = []
            rets['color'].append(np.clip(res['color'].detach().cpu().numpy().transpose(1, 2, 0) * 255, 0, 255).astype(np.uint8))
            if 'percent_depth' in res:
                rets['depth'].append(res['percent_depth'].detach().cpu().numpy())
            elif 'depth' in res:
                rets['depth'].append(res['depth'].detach().cpu().numpy())
            else:
                rets['depth'].append(None)
    return rets


def render_video(sample, resolution=512, bg_color=(0, 0, 0), num_frames=300, r=2, fov=40, **kwargs):
    yaws = torch.linspace(0, 2 * 3.1415, num_frames)
    pitch = 0.25 + 0.5 * torch.sin(torch.linspace(0, 2 * 3.1415, num_frames))
    yaws = yaws.tolist()
    pitch = pitch.tolist()
    extrinsics, intrinsics = yaw_pitch_r_fov_to_extrinsics_intrinsics(yaws, pitch, r, fov)
    return render_frames(sample, extrinsics, intrinsics, {'resolution': resolution, 'bg_color': bg_color}, **kwargs)


def render_multiview(sample, resolution=512, nviews=30):
    r = 2
    fov = 40
    cams = [sphere_hammersley_sequence(i, nviews) for i in range(nviews)]
    yaws = [cam[0] for cam in cams]
    pitchs = [cam[1] for cam in cams]
    extrinsics, intrinsics = yaw_pitch_r_fov_to_extrinsics_intrinsics(yaws, pitchs, r, fov)
    res = render_frames(sample, extrinsics, intrinsics, {'resolution': resolution, 'bg_color': (0, 0, 0)})
    return res['color'], extrinsics, intrinsics


def render_snapshot(samples, resolution=512, bg_color=(0, 0, 0), offset=(-16 / 180 * np.pi, 20 / 180 * np.pi), r=10, fov=8, **kwargs):
    yaw = [0, np.pi / 2, np.pi, 3 * np.pi / 2]
    yaw_offset = offset[0]
    yaw = [y + yaw_offset for y in yaw]
    pitch = [offset[1] for _ in range(4)]
    extrinsics, intrinsics = yaw_pitch_r_fov_to_extrinsics_intrinsics(yaw, pitch, r, fov)
    return render_frames(samples, extrinsics, intrinsics, {'resolution': resolution, 'bg_color': bg_color}, **kwargs)
