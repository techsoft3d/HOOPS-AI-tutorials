"""Pictures of the data the HOOPS AI encoder extracts from a CAD part (notebook 02).

PartView draws one part from one camera with feature_view.render, and paints encoded values on it:
face colors, sampled points, edges and the face graph. Each method draws one picture, so a notebook
cell can show an encoded array with one call. Pictures stay in the saved notebook.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm
from matplotlib import colors as mcolors
from matplotlib.patches import Patch

from scripts.feature_view import face_triangles, render

DEFAULT_VIEW = (215, -60)
FACE_TYPE_COLORS = {"Plane": "#c9ced6", "Cylinder": "#e8833a", "Cone": "#3a9e5c", "Sphere": "#8a5cc2",
                    "Torus": "#d6455d", "BSpline": "#2a78d6", "Nurbs": "#2a78d6", "Extrusion": "#c2a03a",
                    "Revolution": "#3ab0c2"}
OTHER_COLOR = "#7f7f7f"
# Edge convexity codes of the encoder (cadaccess/hoops_exchange/topology_helper.py).
EDGE_CORNERS = {1: ("Concave", "#d6455d"), 2: ("Convex", "#2a78d6"), 3: ("Smooth", "#3a9e5c"), 0: ("Unknown", "#7f7f7f")}
_INK = "#1f3a5f"


def panels(count: int, title: str = "", height: float = 4.6) -> tuple:
    """A row of empty pictures, to fill with PartView methods."""
    fig, axes = plt.subplots(1, count, figsize=(4.3 * count, height), squeeze=False)
    if title:
        fig.suptitle(title, fontsize=13)
    return fig, list(axes[0])


def _rotation(azimuth: float, elevation: float) -> np.ndarray:
    a, e = np.radians(azimuth), np.radians(elevation)
    rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    rx = np.array([[1, 0, 0], [0, np.cos(e), -np.sin(e)], [0, np.sin(e), np.cos(e)]])
    return rx @ rz


def _value_colors(values: np.ndarray, cmap: str, log: bool) -> tuple:
    values = np.asarray(values, dtype=float)
    if log:
        positive = values[values > 0]
        norm = mcolors.LogNorm(vmin=positive.min(), vmax=positive.max())
        values = np.clip(values, positive.min(), None)
    else:
        norm = mcolors.Normalize(vmin=values.min(), vmax=values.max())
    scale = cm.ScalarMappable(norm=norm, cmap=cmap)
    return scale.to_rgba(values)[:, :3], scale


class PartView:
    """One camera on the first body of a CAD file.

    unit_scale converts the encoder's sampled points and edge points to the units of the part's mesh
    (pass brep.get_length_unit_scale()). Face centroids and areas are already in mesh units.
    """

    def __init__(self, cad_file, unit_scale: float = 1.0, view: tuple = DEFAULT_VIEW, size: int = 520) -> None:
        self.triangles = face_triangles(str(cad_file))
        self.unit_scale = unit_scale
        self.azimuth, self.elevation = view
        self.size = size
        self._rotation = _rotation(self.azimuth, self.elevation)
        rotated = np.concatenate([t for t in self.triangles if len(t)]).reshape(-1, 3) @ self._rotation.T
        low, high = rotated.min(0), rotated.max(0)
        # Same framing as feature_view.render, so points land on the drawn part.
        self._scale = 0.9 * size / max(high[0] - low[0], high[1] - low[1])
        self._offset = size / 2 - self._scale * (low[:2] + high[:2]) / 2
        self._tolerance = 0.01 * float(np.linalg.norm(high - low))
        self._depth = self._depth_buffer(rotated.reshape(-1, 3, 3))
        self._diagonal = float(np.linalg.norm(high - low))

    # --- Pictures --------------------------------------------------------------------------------
    def face_categories(self, names, title: str = "", ax=None, colors: dict | None = None, legend: bool = True):
        """Faces colored by a category name per face, for example the face type."""
        palette = {**FACE_TYPE_COLORS, **(colors or {})}
        ax = self._draw(ax, np.array([mcolors.to_rgb(palette.get(n, OTHER_COLOR)) for n in names]), title)
        if legend:
            present = list(dict.fromkeys(names))
            ax.legend(handles=[Patch(facecolor=palette.get(n, OTHER_COLOR), edgecolor="0.4", label=n) for n in present],
                      loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=3, frameon=False, fontsize=9)
        return ax

    def face_values(self, values, title: str = "", ax=None, cmap: str = "viridis", log: bool = False,
                    label: str = "", zero_label: str | None = None):
        """Faces colored by a number per face, with a color scale. zero_label paints zeros gray and names them."""
        values = np.asarray(values, dtype=float)
        face_colors, scale = _value_colors(values, cmap, log)
        if zero_label:
            face_colors[values == 0] = (0.88, 0.88, 0.88)
        ax = self._draw(ax, face_colors, title)
        ax.figure.colorbar(scale, ax=ax, shrink=0.6, label=label)
        if zero_label:
            ax.legend(handles=[Patch(facecolor=(0.88, 0.88, 0.88), edgecolor="0.6", label=zero_label)],
                      loc="lower left", frameon=False, fontsize=9)
        return ax

    def highlight(self, faces: dict, title: str = "", ax=None):
        """Faces in given colors, all others light gray. faces maps a label to (face indices, color)."""
        face_colors = np.full((len(self.triangles), 3), 0.85)
        for indices, color in faces.values():
            face_colors[list(indices)] = mcolors.to_rgb(color)
        ax = self._draw(ax, face_colors, title)
        ax.legend(handles=[Patch(facecolor=color, label=name) for name, (_, color) in faces.items()],
                  loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=3, frameon=False, fontsize=9)
        return ax

    def sampled_points(self, face_grids, title: str = "", ax=None):
        """The points sampled on every face: on the face, or on the surface but cut away (channel 6)."""
        points = face_grids[..., :3].reshape(-1, 3) * self.unit_scale
        on_face = face_grids[..., 6].reshape(-1) > 0.5
        xy, visible = self.project(points)
        ax = self._draw(ax, self._type_gray(), title, fade=0.35)
        ax.scatter(*xy[visible & on_face].T, s=7, c=_INK, label="On the face")
        ax.scatter(*xy[visible & ~on_face].T, s=7, c="#e8833a", label="On the surface, but cut away")
        ax.legend(loc="lower left", frameon=False, fontsize=9, markerscale=2)
        return ax

    def face_points(self, face_grids, face: int, title: str = "", ax=None):
        """The grid of one face: points on the face, and points on its surface that fall outside it (channel 6)."""
        face_colors = np.full((len(self.triangles), 3), 0.85)
        face_colors[face] = (0.98, 0.84, 0.70)
        ax = self._draw(ax, face_colors, title, fade=0.2)
        on_face = face_grids[face, :, 6] > 0.5
        xy, _ = self.project(face_grids[face, :, :3] * self.unit_scale)
        ax.scatter(*xy[on_face].T, s=14, c=_INK, zorder=3, label="On the face")
        ax.scatter(*xy[~on_face].T, s=14, c="#e8833a", zorder=3, label="Outside the face")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=2, frameon=False, fontsize=9, markerscale=1.5)
        return ax

    def face_grid(self, face_grids, face: int, title: str = "", ax=None):
        """The points of one face, with an arrow for the direction the surface faces there (channels 3 to 5)."""
        face_colors = np.full((len(self.triangles), 3), 0.85)
        face_colors[face] = (0.98, 0.84, 0.70)
        ax = self._draw(ax, face_colors, title, fade=0.2)
        keep = face_grids[face, :, 6] > 0.5  # points on the face only
        points = face_grids[face, keep, :3] * self.unit_scale
        tips = points + 0.06 * self._diagonal * face_grids[face, keep, 3:6]
        (start, visible), (end, _) = self.project(points), self.project(tips)
        for (x0, y0), (x1, y1) in zip(start[visible], end[visible]):
            ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", color=_INK, lw=0.9))
        ax.scatter(*start[visible].T, s=10, c=_INK, zorder=3)
        return ax

    def edges(self, edge_grids, convexities, title: str = "", ax=None, lw: float = 1.4):
        """The edges seen from this side, colored by the corner they make: concave, convex or smooth."""
        ax = self._draw(ax, np.full((len(self.triangles), 3), 0.9), title, fade=0.3)
        points = edge_grids[..., :3] * self.unit_scale
        for edge_points, code in zip(points, convexities):
            xy, visible = self.project(edge_points)
            if visible.mean() >= 0.5:
                ax.plot(*xy.T, color=EDGE_CORNERS.get(int(code), EDGE_CORNERS[0])[1], lw=lw)
        present = [code for code in EDGE_CORNERS if (np.asarray(convexities) == code).any()]
        ax.legend(handles=[Patch(facecolor=EDGE_CORNERS[c][1], label=EDGE_CORNERS[c][0]) for c in present],
                  loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=3, frameon=False, fontsize=9)
        return ax

    def graph(self, face_graph, face_centroids, node_values, title: str = "", ax=None, label: str = ""):
        """The face graph drawn on the part: one node per face, one link per shared edge."""
        xy, visible = self.project(self._node_positions(face_centroids))
        node_colors, scale = _value_colors(node_values, "plasma", log=False)
        ax = self._draw(ax, self._type_gray(), title, fade=0.55)
        for source, target in face_graph.edges():
            both = visible[source] and visible[target]
            ax.plot(*xy[[source, target]].T, color=_INK, lw=0.9 if both else 0.5, alpha=0.8 if both else 0.25)
        ax.scatter(*xy[~visible].T, s=28, c=node_colors[~visible], alpha=0.35, linewidths=0)
        ax.scatter(*xy[visible].T, s=70, c=node_colors[visible], edgecolors=_INK, linewidths=0.6, zorder=3)
        ax.figure.colorbar(scale, ax=ax, shrink=0.6, label=label)
        return ax

    # --- Helpers -------------------------------------------------------------------------------------
    def visible_faces(self, face_centroids) -> np.ndarray:
        """Whether each face can be seen from this camera."""
        return self.project(self._node_positions(face_centroids))[1]

    def project(self, points) -> tuple:
        """Pixel coordinates (n, 2) of 3D points in mesh units, and whether each point is visible."""
        rotated = np.asarray(points, dtype=float).reshape(-1, 3) @ self._rotation.T
        pixels = self._to_pixels(rotated.copy())
        columns = np.clip(pixels[:, 0].astype(int), 0, self.size - 1)
        rows = np.clip(pixels[:, 1].astype(int), 0, self.size - 1)
        visible = rotated[:, 2] >= self._depth[rows, columns] - self._tolerance
        return pixels - 0.5, visible

    def _node_positions(self, face_centroids) -> np.ndarray:
        """A point on each face, near its center (the centroid of a curved face can lie off the face)."""
        positions = []
        for center, tris in zip(face_centroids, self.triangles):
            centers = tris.mean(axis=1)
            positions.append(centers[np.linalg.norm(centers - center, axis=1).argmin()])
        return np.array(positions)

    def _type_gray(self) -> np.ndarray:
        return np.full((len(self.triangles), 3), 0.8)

    def _draw(self, ax, face_colors: np.ndarray, title: str, fade: float = 0.0):
        if ax is None:
            _, ax = plt.subplots(figsize=(7, 5.5))
        picture = render(self.triangles, np.asarray(face_colors, dtype=float), size=self.size,
                         azimuth=self.azimuth, elevation=self.elevation)
        ax.imshow(1 - (1 - fade) * (1 - picture))
        ax.set_title(title, fontsize=11)
        ax.set_axis_off()
        return ax

    def _to_pixels(self, rotated: np.ndarray) -> np.ndarray:
        pixels = rotated[:, :2] * self._scale + self._offset
        pixels[:, 1] = self.size - pixels[:, 1]
        return pixels

    def _depth_buffer(self, rotated_tris: np.ndarray) -> np.ndarray:
        n = self.size
        depth = np.full((n, n), -np.inf)
        for tri in rotated_tris:
            pix = self._to_pixels(tri.copy())
            x0, y0 = np.maximum(np.floor(pix.min(0)).astype(int), 0)
            x1, y1 = np.minimum(np.ceil(pix.max(0)).astype(int), n - 1)
            if x1 < x0 or y1 < y0:
                continue
            (ax, ay), (bx, by), (cx, cy) = pix
            area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
            if abs(area) < 1e-12:
                continue
            xs, ys = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
            w0 = ((bx - xs) * (cy - ys) - (by - ys) * (cx - xs)) / area
            w1 = ((cx - xs) * (ay - ys) - (cy - ys) * (ax - xs)) / area
            w2 = 1 - w0 - w1
            inside = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
            z = w0 * tri[0, 2] + w1 * tri[1, 2] + w2 * tri[2, 2]
            region = depth[y0:y1 + 1, x0:x1 + 1]
            closer = inside & (z > region)
            region[closer] = z[closer]
        return depth
