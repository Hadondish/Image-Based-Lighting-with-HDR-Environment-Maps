// Simplified Wavefront .obj reader.
//
// Supported lines:
//   v  x y z            vertex position
//   vn x y z            vertex normal
//   f  a b c            triangle; each corner can be  v,  v//vn,  v/vt/vn  or  v/vt
//   o name / g name     starts a new named object (used to give each object
//                       its own material, e.g. vase / table / backdrop)
//   usemtl name         NEW: the faces that follow use this material
//   mtllib file.mtl     NEW: read the diffuse colors (Kd) of the materials
// Ignored: vt (texture coords), s, comments, blank lines.
//
// Car models are split into parts by usemtl (paint, glass, tires, chrome...),
// so a group is "an object name + a material name", and `to_single_mesh`
// turns the whole model into ONE mesh where each triangle keeps its material.
//
// Indices in .obj are 1-based; negative indices count back from the end.
// Faces with more than 3 corners are split into a fan of triangles, so a
// quad still loads, even though the assignment only needs triangles.
// Corners without a normal get a computed one: smooth vertex normals when the
// file has no `vn` lines at all, otherwise the face's flat normal.

use crate::material::Material;
use crate::vec3::Color;
use crate::polymesh::{face_normal, smooth_vertex_normals, PolyMesh, Triangle};
use crate::vec3::Vec3;
use std::collections::HashMap;
use std::path::Path;

/// Everything read from an .obj file, before being turned into PolyMeshes.
#[derive(Debug, Clone)]
pub struct ObjModel {
    pub vertices: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    /// Named groups of triangles, in file order.
    pub objects: Vec<ObjObject>,
    /// .mtl files named by `mtllib` lines.
    pub mtllibs: Vec<String>,
    /// Diffuse color (Kd) of each material, read from the .mtl files.
    pub mtl_colors: HashMap<String, Color>,
}

#[derive(Debug, Clone)]
pub struct ObjObject {
    pub name: String,
    /// The `usemtl` name in effect for these faces ("" if none).
    pub material: String,
    pub triangles: Vec<Triangle>,
}

impl ObjModel {
    pub fn triangle_count(&self) -> usize {
        self.objects.iter().map(|o| o.triangles.len()).sum()
    }

    /// The whole file as one mesh with one material.
    pub fn to_mesh(&self, material: Material) -> PolyMesh {
        let all: Vec<Triangle> = self.objects.iter().flat_map(|o| o.triangles.clone()).collect();
        PolyMesh::new(self.vertices.clone(), self.normals.clone(), all, material)
    }

    /// One mesh per named object. `material_for` picks a material from the
    /// object's name. Each mesh only keeps the vertices/normals it uses.
    pub fn to_meshes(&self, material_for: impl Fn(&str) -> Material) -> Vec<(String, PolyMesh)> {
        self.objects
            .iter()
            .filter(|o| !o.triangles.is_empty())
            .map(|o| {
                let mut v_map = HashMap::new();
                let mut n_map = HashMap::new();
                let (mut vs, mut ns) = (Vec::new(), Vec::new());
                let tris = o
                    .triangles
                    .iter()
                    .map(|t| Triangle {
                        v: t.v.map(|i| *v_map.entry(i).or_insert_with(|| { vs.push(self.vertices[i]); vs.len() - 1 })),
                        n: t.n.map(|i| *n_map.entry(i).or_insert_with(|| { ns.push(self.normals[i]); ns.len() - 1 })),
                    })
                    .collect();
                (o.name.clone(), PolyMesh::new(vs, ns, tris, material_for(&o.name)))
            })
            .collect()
    }

    /// The whole model as ONE mesh (one BVH), each triangle keeping the
    /// material of its `usemtl` group. Much faster to trace than one mesh per
    /// material, because a ray searches one tree instead of dozens.
    pub fn to_single_mesh(&self, material_for: impl Fn(&str, Option<Color>) -> Material) -> PolyMesh {
        let names: Vec<String> = self.material_names().into_iter().map(|(n, _)| n).collect();
        let materials: Vec<Material> = names.iter().map(|n| material_for(n, self.mtl_colors.get(n).copied())).collect();
        let mut tris = Vec::new();
        let mut per_tri = Vec::new();
        for o in &self.objects {
            if let Some(m) = names.iter().position(|n| *n == o.material) {
                tris.extend(o.triangles.iter().copied());
                per_tri.extend(std::iter::repeat(m as u16).take(o.triangles.len()));
            }
        }
        PolyMesh::new(self.vertices.clone(), self.normals.clone(), tris, materials[0])
            .with_triangle_materials(materials, per_tri)
    }

    /// Every distinct `usemtl` name with its triangle count, in file order.
    pub fn material_names(&self) -> Vec<(String, usize)> {
        let mut out: Vec<(String, usize)> = Vec::new();
        for o in &self.objects {
            match out.iter_mut().find(|(n, _)| *n == o.material) {
                Some(entry) => entry.1 += o.triangles.len(),
                None => out.push((o.material.clone(), o.triangles.len())),
            }
        }
        out.retain(|(_, count)| *count > 0);
        out
    }

}

/// Read and parse an .obj file from disk.
pub fn load_obj<P: AsRef<Path>>(path: P) -> Result<ObjModel, String> {
    let path = path.as_ref();
    let text = std::fs::read_to_string(path).map_err(|e| format!("can't read {}: {e}", path.display()))?;
    let mut model = parse_obj(&text)?;
    // .mtl files are named relative to the .obj file's folder.
    let folder = path.parent().unwrap_or(Path::new("."));
    for lib in model.mtllibs.clone() {
        match std::fs::read_to_string(folder.join(&lib)) {
            Ok(mtl) => model.mtl_colors.extend(parse_mtl_colors(&mtl)),
            Err(_) => eprintln!("  note: {lib} not found next to {}; using default colors", path.display()),
        }
    }
    Ok(model)
}

/// The diffuse color (Kd line) of every material in a .mtl file.
pub fn parse_mtl_colors(text: &str) -> HashMap<String, Color> {
    let mut colors = HashMap::new();
    let mut current: Option<String> = None;
    for raw in text.lines() {
        let line = raw.split('#').next().unwrap_or("").trim();
        let mut parts = line.split_whitespace();
        match parts.next() {
            Some("newmtl") => current = Some(parts.collect::<Vec<_>>().join(" ")),
            Some("Kd") => {
                let nums: Vec<f64> = parts.filter_map(|p| p.parse().ok()).collect();
                if let (Some(name), [r, g, b, ..]) = (&current, nums.as_slice()) {
                    colors.insert(name.clone(), Color::new(*r, *g, *b));
                }
            }
            _ => {}
        }
    }
    colors
}

/// One face corner as read: vertex index, optional normal index (0-based).
type Corner = (usize, Option<usize>);

/// Parse .obj text.
pub fn parse_obj(text: &str) -> Result<ObjModel, String> {
    let mut vertices = Vec::new();
    let mut normals = Vec::new();
    // Faces are kept raw until all lines are read, because a face may refer to
    // vertices and normals by negative (relative) indices.
    // Groups of faces: (object name, material name, faces).
    let mut objects: Vec<(String, String, Vec<[Corner; 3]>)> = vec![("default".to_string(), String::new(), Vec::new())];
    let mut mtllibs = Vec::new();

    for (line_no, raw) in text.lines().enumerate() {
        let line_no = line_no + 1;
        let line = raw.split('#').next().unwrap_or("").trim();
        let mut parts = line.split_whitespace();
        let Some(keyword) = parts.next() else { continue };
        let rest: Vec<&str> = parts.collect();

        match keyword {
            "v" => vertices.push(parse_vec3(&rest, line_no)?),
            "vn" => normals.push(parse_vec3(&rest, line_no)?),
            "f" => {
                if rest.len() < 3 {
                    return Err(format!("line {line_no}: a face needs at least 3 corners"));
                }
                let corners = rest
                    .iter()
                    .map(|c| parse_corner(c, vertices.len(), normals.len(), line_no))
                    .collect::<Result<Vec<Corner>, String>>()?;
                // Fan triangulation: (0,1,2), (0,2,3), ... (a triangle gives just one).
                for k in 1..corners.len() - 1 {
                    objects.last_mut().unwrap().2.push([corners[0], corners[k], corners[k + 1]]);
                }
            }
            "o" | "g" => {
                let name = if rest.is_empty() { "unnamed".to_string() } else { rest.join(" ") };
                let mtl = objects.last().unwrap().1.clone(); // material carries on
                start_group(&mut objects, name, mtl);
            }
            "usemtl" => {
                let obj = objects.last().unwrap().0.clone();
                start_group(&mut objects, obj, rest.join(" "));
            }
            "mtllib" => mtllibs.push(rest.join(" ")),
            // vt, s, l, ... are not needed.
            _ => {}
        }
    }

    if vertices.is_empty() {
        return Err("file has no vertices".to_string());
    }

    // Fill in missing normals.
    let file_has_normals = !normals.is_empty();
    let smooth_start = normals.len();
    if !file_has_normals {
        // Some files repeat a vertex at the same position along seams (the
        // teapot's patches do). Average normals by POSITION, not by index, so
        // the duplicates share one normal and the seam doesn't show as a crease.
        let mut first_at = HashMap::new();
        let canon: Vec<usize> = vertices
            .iter()
            .enumerate()
            .map(|(i, p)| *first_at.entry(position_key(*p)).or_insert(i))
            .collect();
        let all_faces: Vec<[usize; 3]> = objects
            .iter()
            .flat_map(|(_, _, faces)| faces.iter().map(|f| [canon[f[0].0], canon[f[1].0], canon[f[2].0]]))
            .collect();
        let by_position = smooth_vertex_normals(&vertices, &all_faces);
        normals.extend(canon.iter().map(|&c| by_position[c]));
    }

    let mut out_objects = Vec::new();
    for (name, material, faces) in objects {
        let mut triangles = Vec::with_capacity(faces.len());
        for f in faces {
            let v = [f[0].0, f[1].0, f[2].0];
            let n = if !file_has_normals {
                v.map(|i| smooth_start + i) // the generated per-vertex normals
            } else if f.iter().all(|c| c.1.is_some()) {
                f.map(|c| c.1.unwrap())
            } else {
                normals.push(face_normal(vertices[v[0]], vertices[v[1]], vertices[v[2]]));
                let i = normals.len() - 1;
                [i, i, i]
            };
            triangles.push(Triangle { v, n });
        }
        out_objects.push(ObjObject { name, material, triangles });
    }

    Ok(ObjModel {
        vertices,
        normals,
        objects: out_objects,
        mtllibs,
        mtl_colors: HashMap::new(),
    })
}

/// Start a new group of faces, or rename the current one if it has no faces yet.
fn start_group(objects: &mut Vec<(String, String, Vec<[Corner; 3]>)>, name: String, mtl: String) {
    let last = objects.last_mut().unwrap();
    if last.2.is_empty() {
        last.0 = name;
        last.1 = mtl;
    } else {
        objects.push((name, mtl, Vec::new()));
    }
}

/// Round a position to a grid so nearly identical vertices compare equal.
fn position_key(p: Vec3) -> (i64, i64, i64) {
    let q = |c: f64| (c * 1e6).round() as i64;
    (q(p.x), q(p.y), q(p.z))
}

fn parse_vec3(parts: &[&str], line_no: usize) -> Result<Vec3, String> {
    if parts.len() < 3 {
        return Err(format!("line {line_no}: expected 3 numbers"));
    }
    let num = |s: &str| s.parse::<f64>().map_err(|_| format!("line {line_no}: '{s}' is not a number"));
    Ok(Vec3::new(num(parts[0])?, num(parts[1])?, num(parts[2])?))
}

/// Turn a 1-based (or negative) .obj index into a 0-based one.
fn resolve(token: &str, count: usize, what: &str, line_no: usize) -> Result<usize, String> {
    let i: i64 = token.parse().map_err(|_| format!("line {line_no}: bad {what} index '{token}'"))?;
    let idx = if i > 0 {
        i - 1
    } else if i < 0 {
        count as i64 + i
    } else {
        return Err(format!("line {line_no}: {what} index 0 is not allowed (obj is 1-based)"));
    };
    if idx < 0 || idx as usize >= count {
        return Err(format!("line {line_no}: {what} index {i} out of range (have {count})"));
    }
    Ok(idx as usize)
}

/// Parse one face corner: "v", "v/vt", "v//vn" or "v/vt/vn".
fn parse_corner(token: &str, n_vertices: usize, n_normals: usize, line_no: usize) -> Result<Corner, String> {
    let mut fields = token.split('/');
    let v = resolve(fields.next().unwrap_or(""), n_vertices, "vertex", line_no)?;
    let _vt = fields.next(); // texture coordinate: not used yet
    let n = match fields.next() {
        Some(s) if !s.is_empty() => Some(resolve(s, n_normals, "normal", line_no)?),
        _ => None,
    };
    Ok((v, n))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vec3::Color;

    fn grey() -> Material {
        Material::lambert(Color::new(0.5, 0.5, 0.5))
    }

    const TRI_WITH_NORMALS: &str = "\
# one triangle with explicit normals
v 0 0 0
v 1 0 0
v 0 1 0
vn 0 0 1
f 1//1 2//1 3//1
";

    #[test]
    fn reads_vertices_normals_and_faces() {
        let m = parse_obj(TRI_WITH_NORMALS).unwrap();
        assert_eq!(m.vertices.len(), 3);
        assert_eq!(m.vertices[1], Vec3::new(1.0, 0.0, 0.0));
        assert_eq!(m.normals, vec![Vec3::new(0.0, 0.0, 1.0)]);
        assert_eq!(m.triangle_count(), 1);
        assert_eq!(m.objects[0].triangles[0], Triangle { v: [0, 1, 2], n: [0, 0, 0] });
    }

    #[test]
    fn all_corner_formats() {
        let text = "v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvn 0 0 1\n\
                    f 1/1/1 2/1/1 3/1/1\nf 1//1 2//1 3//1\nf 1 2 3\nf 1/1 2/1 3/1\n";
        let m = parse_obj(text).unwrap();
        assert_eq!(m.triangle_count(), 4);
        // The last two faces had no normals, so each got a computed flat one.
        assert_eq!(m.normals.len(), 3);
        let t = &m.objects[0].triangles;
        assert_eq!(t[0].n, [0, 0, 0]);
        assert_eq!(m.normals[t[2].n[0]], Vec3::new(0.0, 0.0, 1.0));
    }

    #[test]
    fn negative_indices_count_from_the_end() {
        let text = "v 0 0 0\nv 1 0 0\nv 0 1 0\nf -3 -2 -1\n";
        let m = parse_obj(text).unwrap();
        assert_eq!(m.objects[0].triangles[0].v, [0, 1, 2]);
    }

    #[test]
    fn quad_is_split_into_two_triangles() {
        let text = "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf 1 2 3 4\n";
        let m = parse_obj(text).unwrap();
        let t = &m.objects[0].triangles;
        assert_eq!(t.len(), 2);
        assert_eq!(t[0].v, [0, 1, 2]);
        assert_eq!(t[1].v, [0, 2, 3]);
    }

    #[test]
    fn no_vn_lines_gives_smooth_vertex_normals() {
        // Two triangles folded along the x axis: the shared edge's normals are averaged.
        let text = "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nf 1 2 3\nf 1 4 2\n";
        let m = parse_obj(text).unwrap();
        assert_eq!(m.normals.len(), m.vertices.len()); // one per vertex
        let shared = m.normals[0];
        let expected = (Vec3::new(0.0, 0.0, 1.0) + Vec3::new(0.0, 1.0, 0.0)).normalize();
        assert!((shared - expected).length() < 1e-9);
    }

    #[test]
    fn duplicate_seam_vertices_share_one_normal() {
        // Same fold as above, but vertex 1 is duplicated (vertex 5) for the
        // second face, like a seam between patches. Both copies must get the
        // averaged normal, not each face's own normal.
        let text = "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nv 0 0 0\nf 1 2 3\nf 5 4 2\n";
        let m = parse_obj(text).unwrap();
        let expected = (Vec3::new(0.0, 0.0, 1.0) + Vec3::new(0.0, 1.0, 0.0)).normalize();
        assert!((m.normals[0] - expected).length() < 1e-9);
        assert!((m.normals[4] - expected).length() < 1e-9);
    }

    #[test]
    fn objects_split_by_name() {
        let text = "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 5 5 5\n\
                    o Vase\nf 1 2 3\no Table\nf 2 3 4\nf 1 2 4\n";
        let m = parse_obj(text).unwrap();
        let names: Vec<&str> = m.objects.iter().map(|o| o.name.as_str()).collect();
        assert_eq!(names, ["Vase", "Table"]);
        let meshes = m.to_meshes(|_| grey());
        assert_eq!(meshes[0].1.triangle_count(), 1);
        assert_eq!(meshes[1].1.triangle_count(), 2);
        // Table's own mesh only keeps the 4 vertices its two faces use.
        assert_eq!(meshes[1].1.vertices.len(), 4);
    }

    #[test]
    fn usemtl_groups_faces_by_material() {
        let text = "mtllib car.mtl\no Body\nv 0 0 0\nv 1 0 0\nv 0 1 0\nv 1 1 0\n\
                    usemtl Paint\nf 1 2 3\nusemtl Glass\nf 2 4 3\no Door\nusemtl Paint\nf 1 2 4\n";
        let model = parse_obj(text).unwrap();
        assert_eq!(model.mtllibs, vec!["car.mtl".to_string()]);
        assert_eq!(model.material_names(), vec![("Paint".to_string(), 2), ("Glass".to_string(), 1)]);
        let mesh = model.to_single_mesh(|_, _| grey());
        assert_eq!(mesh.triangle_count(), 3); // all faces in one mesh
    }

    #[test]
    fn mtl_colors_are_read() {
        let colors = parse_mtl_colors("newmtl Paint\nKd 0.8 0.1 0.05\nnewmtl Tire\nKa 1 1 1\nKd 0.02 0.02 0.02\n");
        assert_eq!(colors["Paint"], Color::new(0.8, 0.1, 0.05));
        assert_eq!(colors["Tire"], Color::new(0.02, 0.02, 0.02));
    }

    #[test]
    fn comments_blank_lines_and_unknown_lines_are_ignored() {
        let text = "# header\n\nmtllib scene.mtl\nv 0 0 0 # trailing comment\nv 1 0 0\nv 0 1 0\nusemtl red\ns 1\nf 1 2 3\n";
        assert_eq!(parse_obj(text).unwrap().triangle_count(), 1);
    }

    #[test]
    fn bad_input_reports_the_line() {
        let err = parse_obj("v 0 0 0\nv 1 0 0\nf 1 2 9\n").unwrap_err();
        assert!(err.contains("line 3"), "{err}");
        let err = parse_obj("v 0 zero 0\n").unwrap_err();
        assert!(err.contains("line 1"), "{err}");
        assert!(parse_obj("v 0 0 0\nf 0 1 1\n").is_err()); // index 0 is invalid
    }

    #[test]
    fn loaded_triangle_renders_as_a_hit() {
        use crate::ray::Ray;
        use crate::shape::Shape;
        let mesh = parse_obj(TRI_WITH_NORMALS).unwrap().to_mesh(grey());
        let ray = Ray::new(Vec3::new(0.2, 0.2, 3.0), Vec3::new(0.0, 0.0, -1.0));
        let hit = mesh.hit(&ray, 1e-6, f64::INFINITY).unwrap();
        assert!((hit.t - 3.0).abs() < 1e-9);
        assert!((hit.normal - Vec3::new(0.0, 0.0, 1.0)).length() < 1e-9);
    }
}