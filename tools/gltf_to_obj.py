"""Convert a glTF car (e.g. a Sketchfab download) to .obj + .mtl for the renderer.

    pip install trimesh pillow
    python3 tools/gltf_to_obj.py models/porsche_911_turbo_s_992/scene.gltf models/car.obj

The renderer's .obj reader only knows positions, normals, faces and usemtl
names, and picks each part's surface from its material NAME (car_material in
src/car_scene.rs). glTF instead describes materials with physical numbers
(base color, metallic, roughness, transparency). This script reads those
numbers once and puts a category in front of every material name:

    glass_   see-through (alpha blended or KHR_materials_transmission)
    chrome_  bright metal, very smooth
    tire_    the tires
    paint_   the body paint (the car's largest smooth colored material)
    gloss_   other smooth parts: clear-coated with their own color (black trim)
    matte_   rough parts (interior, carpet, brake discs)

Small see-through decals with textures (badges, labels) are left out: they
are drawn a hair above the surface, which a ray tracer turns into flicker.
Every node's transform (position, rotation, scale) is applied, so the .obj
is the car exactly as it is assembled in the glTF scene. Y stays up.
"""
import os
import re
import sys

import numpy as np
import trimesh


def avg_texture_color(material):
    """Average color of the base-color texture (as linear values), or None."""
    img = getattr(material, "baseColorTexture", None)
    if img is None:
        return None
    a = np.asarray(img.convert("RGB"), dtype=np.float64) / 255.0
    return (a.reshape(-1, 3).mean(axis=0)) ** 2.2  # sRGB -> roughly linear


def classify(name, m, triangles, paint_name):
    """Pick a category from the glTF material's numbers (and its name)."""
    lname = name.lower()
    base = np.array(m.baseColorFactor if m.baseColorFactor is not None else [255, 255, 255, 255], dtype=float)
    if base.max() > 1.0:
        base = base / 255.0
    alpha = base[3] if len(base) > 3 else 1.0
    metal = m.metallicFactor if m.metallicFactor is not None else 1.0
    rough = m.roughnessFactor if m.roughnessFactor is not None else 1.0
    blended = str(getattr(m, "alphaMode", "OPAQUE")).upper() == "BLEND"
    textured = getattr(m, "baseColorTexture", None) is not None
    if blended and textured:
        return None  # decal: skip
    if blended or alpha < 0.9 or "glass" in lname:
        if "surr" in lname:  # the black frame around the glass
            return "gloss"
        return "glass"
    if "tire" in lname or "tyre" in lname:
        return "tire"
    if name == paint_name:
        return "paint"
    if metal > 0.5 and rough < 0.15 and base[:3].max() > 0.4:
        return "chrome"
    if rough >= 0.5 or any(w in lname for w in ("leather", "carpet", "alcantara", "int", "seat")):
        return "matte"
    return "gloss"


def find_paint(materials_tris):
    """The body paint: the material with the most triangles among smooth,
    non-black, non-transparent, untextured ones."""
    best, best_n = None, 0
    for name, (m, n) in materials_tris.items():
        base = np.array(m.baseColorFactor if m.baseColorFactor is not None else [255] * 4, dtype=float)
        if base.max() > 1.0:
            base /= 255.0
        rough = m.roughnessFactor if m.roughnessFactor is not None else 1.0
        if getattr(m, "baseColorTexture", None) is None and base[:3].max() > 0.15 and rough < 0.3 and n > best_n \
                and str(getattr(m, "alphaMode", "OPAQUE")).upper() != "BLEND" and "glass" not in name.lower():
            best, best_n = name, n
    return best


def main(src, dst):
    scene = trimesh.load(src, force="scene")
    parts = []  # (material name, material, mesh in world space)
    for node in scene.graph.nodes_geometry:
        transform, geom_name = scene.graph[node]
        geom = scene.geometry[geom_name]
        if not isinstance(geom, trimesh.Trimesh) or len(geom.faces) == 0:
            continue
        mesh = geom.copy()
        mesh.apply_transform(transform)
        mat = getattr(mesh.visual, "material", None)
        name = getattr(mat, "name", None) or "unnamed"
        parts.append((name, mat, mesh))

    tris = {}
    for name, mat, mesh in parts:
        prev = tris.get(name, (mat, 0))
        tris[name] = (mat, prev[1] + len(mesh.faces))
    paint_name = find_paint(tris)
    print(f"body paint material: {paint_name}")

    safe = lambda s: re.sub(r"[^A-Za-z0-9_]+", "_", s)[:60]
    categories = {name: classify(name, mat, n, paint_name) for name, (mat, n) in tris.items()}
    mtl_name = os.path.splitext(os.path.basename(dst))[0] + ".mtl"
    out = [f"# Converted from {os.path.basename(src)} by tools/gltf_to_obj.py", f"mtllib {mtl_name}"]
    mtl = ["# Kd = glTF base color (times the average of its texture, if any)"]
    written = set()
    v_off = 0
    kept = skipped = 0
    for i, (name, mat, mesh) in enumerate(parts):
        cat = categories[name]
        if cat is None:
            skipped += len(mesh.faces)
            continue
        label = f"{cat}_{safe(name)}"
        if label not in written:
            base = np.array(mat.baseColorFactor if mat.baseColorFactor is not None else [255] * 4, dtype=float)
            if base.max() > 1.0:
                base /= 255.0
            kd = base[:3]
            tex = avg_texture_color(mat)
            if tex is not None:
                kd = kd * tex
            mtl.append(f"newmtl {label}\nKd {kd[0]:.4f} {kd[1]:.4f} {kd[2]:.4f}")
            written.add(label)
        out.append(f"o part_{i}")
        out.append(f"usemtl {label}")
        out.extend(f"v {x:.5f} {y:.5f} {z:.5f}" for x, y, z in mesh.vertices)
        out.extend(f"vn {x:.4f} {y:.4f} {z:.4f}" for x, y, z in mesh.vertex_normals)
        for a, b, c in mesh.faces + v_off + 1:
            out.append(f"f {a}//{a} {b}//{b} {c}//{c}")
        v_off += len(mesh.vertices)
        kept += len(mesh.faces)
    with open(dst, "w") as f:
        f.write("\n".join(out) + "\n")
    with open(os.path.join(os.path.dirname(dst) or ".", mtl_name), "w") as f:
        f.write("\n".join(mtl) + "\n")
    print(f"wrote {dst}: {kept} triangles ({skipped} decal triangles skipped)")
    for name, (mat, n) in sorted(tris.items(), key=lambda kv: -kv[1][1]):
        print(f"  {str(categories[name]):6s} {n:7d}  {name}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 tools/gltf_to_obj.py scene.gltf out.obj")
    main(sys.argv[1], sys.argv[2])
