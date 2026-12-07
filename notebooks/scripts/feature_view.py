"""Static pictures of a CAD part with each face colored by its machining feature (notebook 10).

The interactive 3D viewer of hoops_ai.insights only works while the notebook runs. These pictures are
drawn from the part's mesh with a small software renderer, so they stay in the saved notebook.
"""

import pathlib
from typing import Dict, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from hoops_ai.cadaccess import HOOPSLoader

_LIGHT = np.array([-0.35, 0.45, 0.82]) / np.linalg.norm([-0.35, 0.45, 0.82])
_EDGE_COLOR = np.array([0.25, 0.25, 0.25])


def face_triangles(cad_file: str, body: int = 0) -> list:
    """Triangles of each face of one body (the first by default), as a list of (n, 3, 3) arrays in face order."""
    mesh = HOOPSLoader().create_from_file(str(cad_file)).get_mesh(body)
    points = np.asarray(mesh.vertexCoordinatesArray(), dtype=float).reshape(-1, 3)
    counts = np.asarray(mesh.triangleCountPerFaceArray(), dtype=int)
    starts = np.concatenate([[0], np.cumsum(counts)])
    indices = np.concatenate([mesh.vertexIndicesPerTriangle(f) for f in range(len(counts))]).astype(int)
    triangles = points[indices].reshape(-1, 3, 3)
    return [triangles[starts[f]:starts[f + 1]] for f in range(len(counts))]


def _view_rotation(azimuth: float, elevation: float) -> np.ndarray:
    a, e = np.radians(azimuth), np.radians(elevation)
    rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    rx = np.array([[1, 0, 0], [0, np.cos(e), -np.sin(e)], [0, np.sin(e), np.cos(e)]])
    return rx @ rz


def render(triangles: list, face_colors: np.ndarray, size: int = 520, azimuth: float = 215, elevation: float = -60,
           supersample: int = 2) -> np.ndarray:
    """RGB image (size x size x 3, floats 0-1) of the faces with their colors, flat shading and face outlines."""
    all_tris = np.concatenate([t for t in triangles if len(t)])
    face_ids = np.concatenate([np.full(len(t), f) for f, t in enumerate(triangles) if len(t)])
    view = all_tris.reshape(-1, 3) @ _view_rotation(azimuth, elevation).T
    low, high = view.min(0), view.max(0)
    n = size * supersample
    scale = 0.9 * n / max(high[0] - low[0], high[1] - low[1])
    offset = n / 2 - scale * (low[:2] + high[:2]) / 2
    pix = view.copy()
    pix[:, :2] = pix[:, :2] * scale + offset
    pix[:, 1] = n - pix[:, 1]
    pix = pix.reshape(-1, 3, 3)

    normals = np.cross(all_tris[:, 1] - all_tris[:, 0], all_tris[:, 2] - all_tris[:, 0])
    normals = normals @ _view_rotation(azimuth, elevation).T
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    shade = 0.45 + 0.55 * np.abs(normals @ _LIGHT)

    depth = np.full((n, n), -np.inf)
    face_buffer = np.full((n, n), -1)
    image = np.ones((n, n, 3))
    for tri, face, light in zip(pix, face_ids, shade):
        x0, y0 = np.floor(tri[:, :2].min(0)).astype(int)
        x1, y1 = np.ceil(tri[:, :2].max(0)).astype(int)
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, n - 1), min(y1, n - 1)
        if x1 < x0 or y1 < y0:
            continue
        (ax, ay, az), (bx, by, bz), (cx, cy, cz) = tri
        area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
        if abs(area) < 1e-12:
            continue
        xs, ys = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        w0 = ((bx - xs) * (cy - ys) - (by - ys) * (cx - xs)) / area
        w1 = ((cx - xs) * (ay - ys) - (cy - ys) * (ax - xs)) / area
        w2 = 1 - w0 - w1
        inside = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
        z = w0 * az + w1 * bz + w2 * cz
        region = depth[y0:y1 + 1, x0:x1 + 1]
        closer = inside & (z > region)
        region[closer] = z[closer]
        face_buffer[y0:y1 + 1, x0:x1 + 1][closer] = face
        image[y0:y1 + 1, x0:x1 + 1][closer] = face_colors[face] * light

    edges = np.zeros((n, n), dtype=bool)
    edges[:, 1:] |= face_buffer[:, 1:] != face_buffer[:, :-1]
    edges[1:, :] |= face_buffer[1:, :] != face_buffer[:-1, :]
    image[edges] = _EDGE_COLOR
    return image.reshape(size, supersample, size, supersample, 3).mean(axis=(1, 3))


def show_feature_faces(cad_file: str, labelings: Dict[str, Sequence[int]], palette, names: Dict[int, str],
                       views: Optional[Dict[str, Tuple[float, float]]] = None, triangles: Optional[list] = None,
                       size: float = 4.2) -> None:
    """Draw the part once per labeling and view, side by side, with one legend.

    labelings maps a title to one feature label per face, for example {"Predicted": ..., "True labels": ...}.
    views maps a view name to (azimuth, elevation) angles in degrees; one view by default.
    Faces with label 0 ("Other face") are light gray.
    """
    triangles = triangles if triangles is not None else face_triangles(cad_file)
    views = views or {"": (215, -60)}
    panels = []
    for label_title, labels in labelings.items():
        for view_name, angles in views.items():
            title = ", ".join(part for part in (label_title, view_name) if part)
            panels.append((title, labels, angles))
    fig, axes = plt.subplots(1, len(panels), figsize=(size * len(panels) + 2.8, size), squeeze=False)
    for ax, (title, labels, (azimuth, elevation)) in zip(axes[0], panels):
        colors = np.array([palette.get_color(int(label)) for label in labels], dtype=float) / 255.0
        ax.imshow(render(triangles, colors, azimuth=azimuth, elevation=elevation))
        ax.set_title(title, fontsize=11)
        ax.set_axis_off()
    present = sorted({int(label) for labels in labelings.values() for label in labels})
    handles = [Patch(facecolor=np.asarray(palette.get_color(label)) / 255.0, edgecolor="0.4", label=names[label])
               for label in present]
    fig.legend(handles=handles, loc="center right", frameon=False, fontsize=9)
    fig.suptitle(pathlib.Path(cad_file).name, fontsize=12)
    fig.subplots_adjust(left=0.0, right=1 - 2.7 / fig.get_figwidth(), wspace=0.02, top=0.88, bottom=0.0)
    plt.show()
