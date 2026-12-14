"""Deterministic grid geometry and classical image analysis for Kolam designs.

Generated designs use the boundary of a forest of connected dot cells. This
supported family has closed, nonintersecting loops and encloses every dot.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
from collections import defaultdict

import cv2
import numpy as np

MAX_GRID = 16
SPACING = 48
MARGIN = 48


def _edge(a, b):
    return tuple(sorted((tuple(a), tuple(b))))


def _vertices_for_cell(r, c):
    return [(c, r), (c + 1, r), (c + 1, r + 1), (c, r + 1)]


def _boundary_edges(cells):
    edges = set()
    for r, c in cells:
        v = _vertices_for_cell(r, c)
        for i in range(4):
            edge = _edge(v[i], v[(i + 1) % 4])
            if edge in edges:
                edges.remove(edge)
            else:
                edges.add(edge)
    return edges


def _trace(edges):
    neighbors = defaultdict(list)
    for a, b in edges:
        neighbors[a].append(b)
        neighbors[b].append(a)
    if any(len(v) != 2 for v in neighbors.values()):
        raise ValueError("Boundary has a branch or open end")
    start = min(neighbors)
    path = [start]
    previous, current = None, start
    while True:
        choices = neighbors[current]
        nxt = choices[0] if choices[0] != previous else choices[1]
        if nxt == start:
            break
        if len(path) > len(edges):
            raise ValueError("Boundary does not form one loop")
        path.append(nxt)
        previous, current = current, nxt
    if len(path) != len(edges):
        raise ValueError("Boundary contains multiple loops")
    return path


def _inset(path, amount=.12):
    """Inset a simple orthogonal polygon so adjacent loops cannot share strokes."""
    area = sum(path[i][0] * path[(i + 1) % len(path)][1] -
               path[(i + 1) % len(path)][0] * path[i][1] for i in range(len(path)))
    sign = 1 if area > 0 else -1
    shifted = []
    for i, point in enumerate(path):
        a, b = point, path[(i + 1) % len(path)]
        dx, dy = b[0] - a[0], b[1] - a[1]
        length = math.hypot(dx, dy)
        shifted.append(((a[0] - sign * dy / length * amount,
                         a[1] + sign * dx / length * amount),
                        (b[0] - sign * dy / length * amount,
                         b[1] + sign * dx / length * amount)))
    result = []
    for i in range(len(path)):
        previous, current = shifted[i - 1], shifted[i]
        if previous[0][0] == previous[1][0]:
            result.append((previous[0][0], current[0][1]))
        else:
            result.append((current[0][0], previous[0][1]))
    return result


def _decorate(path, rows, cols, symmetry, complexity, seed):
    """Add deterministic inward notches while preserving the loop topology."""
    if complexity <= 0:
        return path
    area = sum(path[i][0] * path[(i + 1) % len(path)][1] -
               path[(i + 1) % len(path)][0] * path[i][1] for i in range(len(path)))
    sign = 1 if area > 0 else -1
    result = []
    for i, a in enumerate(path):
        b = path[(i + 1) % len(path)]
        result.append(a)
        def clean(p):
            return tuple(round(v, 4) for v in p)
        edge = _edge(clean(a), clean(b))
        reflected = _edge(clean(_transform(a, rows, cols, symmetry)),
                          clean(_transform(b, rows, cols, symmetry)))
        key = repr((min(edge, reflected), seed)).encode()
        value = int.from_bytes(hashlib.sha256(key).digest()[:8], 'big') / 2**64
        if value >= complexity * .6:
            continue
        dx, dy = b[0] - a[0], b[1] - a[1]
        depth = .08 + .1 * value
        nx, ny = -sign * dy * depth, sign * dx * depth
        result.extend([(a[0] + dx * .25, a[1] + dy * .25),
                       (a[0] + dx * .25 + nx, a[1] + dy * .25 + ny),
                       (a[0] + dx * .75 + nx, a[1] + dy * .75 + ny),
                       (a[0] + dx * .75, a[1] + dy * .75)])
    return result


def _transform(point, rows, cols, symmetry):
    x, y = point
    if symmetry == "vertical":
        return (cols - x, y)
    if symmetry == "horizontal":
        return (x, rows - y)
    if symmetry == "rotational":
        return (cols - x, rows - y)
    return point


def _cell_transform(cell, rows, cols, symmetry):
    r, c = cell
    if symmetry == "vertical":
        return (r, cols - 1 - c)
    if symmetry == "horizontal":
        return (rows - 1 - r, c)
    if symmetry == "rotational":
        return (rows - 1 - r, cols - 1 - c)
    return cell


def generate(rows, cols, symmetry="none", complexity=0.65, seed=None, loops="multiple"):
    if not (isinstance(rows, int) and isinstance(cols, int) and 2 <= rows <= MAX_GRID and 2 <= cols <= MAX_GRID):
        raise ValueError("Rows and columns must be integers from 2 to 16")
    if symmetry not in {"none", "vertical", "horizontal", "rotational"}:
        raise ValueError("Unsupported symmetry")
    if loops not in {"single", "multiple"}:
        raise ValueError("loops must be single or multiple")
    if not isinstance(complexity, (int, float)) or not 0 <= complexity <= 1:
        raise ValueError("complexity must be between 0 and 1")
    rng = random.Random(seed)
    cells = [(r, c) for r in range(rows) for c in range(cols)]
    parent = {cell: cell for cell in cells}

    def find(cell):
        while parent[cell] != cell:
            parent[cell] = parent[parent[cell]]
            cell = parent[cell]
        return cell

    candidates = []
    for r, c in cells:
        for dr, dc in ((1, 0), (0, 1)):
            other = (r + dr, c + dc)
            if other in parent:
                candidates.append(_edge((r, c), other))
    rng.shuffle(candidates)
    used = set()
    target_merges = rows * cols - 1 if loops == "single" else round((rows * cols - 1) * complexity)
    merges = 0
    for candidate in candidates:
        if candidate in used:
            continue
        a, b = candidate
        mirror = _edge(_cell_transform(a, rows, cols, symmetry), _cell_transform(b, rows, cols, symmetry))
        orbit = {candidate, mirror}
        used.update(orbit)
        if merges + len(orbit) > target_merges:
            continue
        # Check the complete orbit before modifying the forest.
        roots = {cell: find(cell) for edge in orbit for cell in edge}
        temp = dict.fromkeys(set(roots.values()))
        def root(x):
            while temp[x] is not None:
                x = temp[x]
            return x
        valid = True
        for x, y in orbit:
            rx, ry = root(roots[x]), root(roots[y])
            if rx == ry:
                valid = False
                break
            temp[ry] = rx
        if valid:
            before = parent.copy()
            for x, y in orbit:
                parent[find(y)] = find(x)
            trial_groups = defaultdict(set)
            for cell in cells:
                trial_groups[find(cell)].add(cell)
            bad_corner = False
            for group in trial_groups.values():
                try:
                    _trace(_boundary_edges(group))
                except ValueError:
                    bad_corner = True
                    break
            if bad_corner:
                parent = before
            else:
                merges += len(orbit)
        if merges == target_merges:
            break
    groups = defaultdict(set)
    for cell in cells:
        groups[find(cell)].add(cell)
    if loops == "single":
        groups = {(0, 0): set(cells)}
    shapes = []
    for r, c in cells:
        shapes.append({"type": "dot", "x": MARGIN + c * SPACING, "y": MARGIN + r * SPACING})
    for group in sorted(groups.values(), key=lambda g: min(g)):
        path = _decorate(_inset(_trace(_boundary_edges(group))), rows, cols, symmetry, complexity, seed)
        points = [{"x": round(MARGIN + (x - .5) * SPACING), "y": round(MARGIN + (y - .5) * SPACING)} for x, y in path]
        shapes.append({"type": "path", "points": points, "closed": True, "color": "#ffffff", "width": 3})
    design = {"kolam_name": f"Generated {rows}×{cols} Kolam", "grid_size": [rows, cols],
              "backgroundColor": "#101019", "shapes": shapes,
              "engine": {"rule": "cell-forest-boundary", "symmetry": symmetry, "seed": seed}}
    report = validate_generated(design)
    if not report["valid"]:
        raise RuntimeError("Generator produced an invalid design: " + ", ".join(report["violations"]))
    design["engine"]["fingerprint"] = report["fingerprint"]
    return design


def _segments(path, allow_open=False):
    points = [(p["x"], p["y"]) for p in path.get("points", [])]
    if len(points) < (2 if allow_open else 3) or (not allow_open and not path.get("closed")):
        return []
    count = len(points) if path.get("closed") else len(points) - 1
    return [_edge(points[i], points[(i + 1) % len(points)]) for i in range(count)]


def validate_generated(design):
    violations = []
    grid = design.get("grid_size", [])
    if len(grid) != 2 or any(type(n) is not int or n < 2 or n > MAX_GRID for n in grid):
        return {"valid": False, "violations": ["Invalid grid"], "fingerprint": None}
    rows, cols = grid
    shapes = design.get("shapes", [])
    dots = {(s.get("x"), s.get("y")) for s in shapes if s.get("type") == "dot"}
    expected = {(MARGIN + c * SPACING, MARGIN + r * SPACING) for r in range(rows) for c in range(cols)}
    if dots != expected:
        violations.append("Dots do not match the grid")
    paths = [s for s in shapes if s.get("type") == "path"]
    edges = []
    vertex_owners = defaultdict(set)
    for path_index, path in enumerate(paths):
        seg = _segments(path)
        if not seg:
            violations.append("Open or short path")
        edges.extend(seg)
        for a, b in seg:
            vertex_owners[a].add(path_index)
            vertex_owners[b].add(path_index)
    if len(edges) != len(set(edges)):
        violations.append("Overlapping strokes")
    if any(len(owners) > 1 for owners in vertex_owners.values()):
        violations.append("Loops share a vertex")
    # Closed polylines must have no zero edges, crossings or shared vertices.
    for i, (a, b) in enumerate(edges):
        if a == b or (a[0] != b[0] and a[1] != b[1]):
            violations.append("Nonorthogonal or zero stroke")
        for c, d in edges[i + 1:]:
            if a[0] == b[0] == c[0] == d[0]:
                if max(min(a[1], b[1]), min(c[1], d[1])) < min(max(a[1], b[1]), max(c[1], d[1])):
                    violations.append("Overlapping strokes")
            elif a[1] == b[1] == c[1] == d[1]:
                if max(min(a[0], b[0]), min(c[0], d[0])) < min(max(a[0], b[0]), max(c[0], d[0])):
                    violations.append("Overlapping strokes")
            elif a[0] == b[0] and c[1] == d[1]:
                cross = (a[0], c[1])
                if min(c[0], d[0]) <= cross[0] <= max(c[0], d[0]) and min(a[1], b[1]) <= cross[1] <= max(a[1], b[1]) and cross not in {a, b} & {c, d}:
                    violations.append("Crossing strokes")
            elif a[1] == b[1] and c[0] == d[0]:
                cross = (c[0], a[1])
                if min(a[0], b[0]) <= cross[0] <= max(a[0], b[0]) and min(c[1], d[1]) <= cross[1] <= max(c[1], d[1]) and cross not in {a, b} & {c, d}:
                    violations.append("Crossing strokes")
    polygons = [np.array([(p["x"], p["y"]) for p in path["points"]], np.float32) for path in paths if _segments(path)]
    for dot in expected:
        if sum(cv2.pointPolygonTest(poly, dot, False) > 0 for poly in polygons) != 1:
            violations.append("A dot is not enclosed exactly once")
            break
    symmetry = design.get("engine", {}).get("symmetry", "none")
    if symmetry != "none":
        cx, cy = MARGIN + (cols - 1) * SPACING / 2, MARGIN + (rows - 1) * SPACING / 2
        def mirror(p):
            x, y = p
            if symmetry == "vertical": return (2 * cx - x, y)
            if symmetry == "horizontal": return (x, 2 * cy - y)
            return (2 * cx - x, 2 * cy - y)
        mirrored = {_edge(mirror(a), mirror(b)) for a, b in edges}
        if mirrored != set(edges):
            violations.append("Requested symmetry is broken")
    fingerprint = hashlib.sha256(json.dumps(sorted(edges), separators=(",", ":")).encode()).hexdigest()[:20]
    return {"valid": not violations, "violations": sorted(set(violations)), "fingerprint": fingerprint,
            "dot_count": len(dots), "loops": len(paths), "symmetry": symmetry,
            "complexity": round(len(edges) / (rows * cols * 4), 3)}


def recognize_image(image_bytes):
    array = np.frombuffer(image_bytes, np.uint8)
    image = cv2.imdecode(array, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Unsupported or damaged image")
    height, width = image.shape[:2]
    if height * width > 12_000_000:
        raise ValueError("Image exceeds 12 megapixels")
    scale = min(1, 1200 / max(height, width))
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    smooth = cv2.GaussianBlur(gray, (5, 5), 0)
    # Adaptive threshold tolerates uneven illumination; choose minority foreground.
    binary = cv2.adaptiveThreshold(smooth, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY, 41, 7)
    if np.mean(binary > 0) > .5:
        binary = cv2.bitwise_not(binary)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(binary)
    h, w = binary.shape
    min_area = max(5, h * w * .000015)
    max_area = h * w * .004
    dots = []
    dot_labels = set()
    for label in range(1, count):
        x, y, bw, bh, area = stats[label]
        if not min_area <= area <= max_area or min(bw, bh) < 3:
            continue
        aspect = min(bw, bh) / max(bw, bh)
        fill = area / (bw * bh)
        if aspect >= .65 and fill >= .45:
            cx, cy = centroids[label]
            dots.append({"type": "dot", "x": round(float(cx), 1), "y": round(float(cy), 1)})
            dot_labels.add(label)
    line_mask = binary.copy()
    for label in dot_labels:
        line_mask[labels == label] = 0
    contours, _ = cv2.findContours(line_mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    paths = []
    for contour in contours:
        if cv2.arcLength(contour, True) < min(h, w) * .04:
            continue
        approx = cv2.approxPolyDP(contour, max(1, .003 * cv2.arcLength(contour, True)), True)
        points = [{"x": int(p[0][0]), "y": int(p[0][1])} for p in approx]
        if len(points) >= 3:
            paths.append({"type": "path", "points": points, "closed": True, "color": "#ffffff", "width": 2})
    paths.sort(key=lambda p: len(p["points"]), reverse=True)
    paths = paths[:100]
    points = np.array([(d['x'], d['y']) for d in dots], np.float64)
    rotation_degrees = None
    spacing = None
    if 4 <= len(points) <= 500:
        deltas = points[:, None, :] - points[None, :, :]
        distances = np.linalg.norm(deltas, axis=2)
        np.fill_diagonal(distances, np.inf)
        spacing = float(np.median(np.min(distances, axis=1)))
        near = (distances >= spacing * .75) & (distances <= spacing * 1.25)
        angles = np.arctan2(deltas[:, :, 1][near], deltas[:, :, 0][near])
        if len(angles):
            theta = math.atan2(float(np.sin(4 * angles).mean()),
                               float(np.cos(4 * angles).mean())) / 4
            rotation_degrees = round(math.degrees(theta), 2)
            centered = points - points.mean(axis=0)
            ca, sa = math.cos(theta), math.sin(theta)
            points = centered @ np.array([[ca, -sa], [sa, ca]])
    xs = sorted(points[:, 0]) if len(points) else []
    ys = sorted(points[:, 1]) if len(points) else []
    def count_bands(values):
        if not values:
            return 0
        tolerance = max(5, (spacing or 20) * .35)
        bands = 1
        last = values[0]
        for value in values[1:]:
            if value - last > tolerance:
                bands += 1
            last = value
        return bands
    grid = [count_bands(ys), count_bands(xs)] if len(dots) >= 4 else None
    report = {"classification": "dot-grid Kolam candidate" if grid else "unclassified drawing",
              "confidence": None, "confidence_status": "unavailable until calibrated against an annotated dataset",
              "dot_count": len(dots), "grid": grid,
              "estimated_rotation_degrees": rotation_degrees,
              "symmetry": "undetermined", "loops": None, "complexity": len(paths),
              "validity": "unverified", "limitations": ["Contours are visual approximations; topology and Kolam type are not verified from photographs."]}
    return {"kolam_name": "Recognized Kolam", "backgroundColor": "black", "shapes": dots + paths,
            "analysis": report, "image_size": [w, h]}


def reconstruct(design):
    """Restore missing unit boundary edges by a known declared reflection symmetry."""
    report = validate_generated(design)
    grid = design.get("grid_size", [])
    symmetry = design.get("engine", {}).get("symmetry", "none")
    if len(grid) != 2 or symmetry == "none":
        raise ValueError("Reconstruction requires a grid and declared symmetry")
    rows, cols = grid
    edges = set()
    for path in design.get("shapes", []):
        if path.get("type") == "path":
            edges.update(_segments(path, allow_open=True))
    cx, cy = MARGIN + (cols - 1) * SPACING / 2, MARGIN + (rows - 1) * SPACING / 2
    def mirror(p):
        x, y = p
        if symmetry == "vertical": return (2 * cx - x, y)
        if symmetry == "horizontal": return (x, 2 * cy - y)
        return (2 * cx - x, 2 * cy - y)
    suggestions = sorted({_edge(mirror(a), mirror(b)) for a, b in edges} - edges)
    return {"suggestions": [{"start": {"x": a[0], "y": a[1]}, "end": {"x": b[0], "y": b[1]}} for a, b in suggestions],
            "basis": "declared symmetry", "current_validity": report["valid"]}
