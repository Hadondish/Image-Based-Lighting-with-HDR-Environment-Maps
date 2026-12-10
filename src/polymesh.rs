
use crate::material::Material;
use crate::ray::Ray;
use crate::shape::Shape;
use crate::transform::Transform;
use crate::vec3::Vec3;

// Rays closer to parallel than this (relative to the triangle) are misses.
const PARALLEL_EPS: f64 = 1e-12;

// One triangle: indices of its 3 vertices and of the normal at each corner.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Triangle {
    pub v: [usize; 3],
    pub n: [usize; 3],
}

// A triangle with its indices looked up: the actual positions and normals.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TriangleData {
    pub p: [Vec3; 3],
    pub n: [Vec3; 3],
}

#[derive(Debug, Clone)]
pub struct PolyMesh {
    pub vertices: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    pub triangles: Vec<Triangle>,
    pub transform: Transform,
    pub material: Material,
    // Axis-aligned bounding box (min, max) in object space, for a quick reject.
    bounds: (Vec3, Vec3),
}

impl PolyMesh {
    // Build a mesh from indexed data. Panics on an out-of-range index.
    pub fn new(
        vertices: Vec<Vec3>,
        normals: Vec<Vec3>,
        triangles: Vec<Triangle>,
        material: Material,
    ) -> Self {
        for (i, tri) in triangles.iter().enumerate() {
            for k in 0..3 {
                assert!(tri.v[k] < vertices.len(), "triangle {i}: vertex index {} out of range", tri.v[k]);
                assert!(tri.n[k] < normals.len(), "triangle {i}: normal index {} out of range", tri.n[k]);
            }
        }
        let bounds = bounding_box(&vertices);
        Self {
            vertices,
            normals: normals.into_iter().map(|n| n.normalize()).collect(),
            triangles,
            transform: Transform::identity(),
            material,
            bounds,
        }
    }

    // Hard edges: every triangle gets its own face normal at all 3 corners,
    // so shared vertices end up with several normals.
    pub fn flat(vertices: Vec<Vec3>, faces: &[[usize; 3]], material: Material) -> Self {
        let mut normals = Vec::with_capacity(faces.len());
        let mut triangles = Vec::with_capacity(faces.len());
        for (i, f) in faces.iter().enumerate() {
            normals.push(face_normal(vertices[f[0]], vertices[f[1]], vertices[f[2]]));
            triangles.push(Triangle { v: *f, n: [i, i, i] });
        }
        Self::new(vertices, normals, triangles, material)
    }

    // Smooth edges: one averaged normal per vertex, shared by every triangle
    // that touches it (normal index = vertex index).
    pub fn smooth(vertices: Vec<Vec3>, faces: &[[usize; 3]], material: Material) -> Self {
        let normals = smooth_vertex_normals(&vertices, faces);
        let triangles = faces.iter().map(|f| Triangle { v: *f, n: *f }).collect();
        Self::new(vertices, normals, triangles, material)
    }

    // Place the mesh in the world (translate / rotate / scale).
    pub fn with_transform(mut self, transform: Transform) -> Self {
        self.transform = transform;
        self
    }

    pub fn triangle_count(&self) -> usize {
        self.triangles.len()
    }

    // Fetch the positions and normals of triangle `i`.
    pub fn triangle(&self, i: usize) -> TriangleData {
        let tri = &self.triangles[i];
        TriangleData {
            p: tri.v.map(|k| self.vertices[k]),
            n: tri.n.map(|k| self.normals[k]),
        }
    }

    // Iterate over every triangle's positions and normals.
    #[allow(dead_code)] // used by tests; handy for later stages
    pub fn iter_triangles(&self) -> impl Iterator<Item = TriangleData> + '_ {
        (0..self.triangles.len()).map(move |i| self.triangle(i))
    }

    // Per-triangle hit: returns (t, interpolated normal) for triangle `i`.
    pub fn hit_triangle(&self, i: usize, ray: &Ray, t_min: f64, t_max: f64) -> Option<(f64, Vec3)> {
        let tri = self.triangle(i);
        let (t, u, v) = intersect_triangle(ray, tri.p, t_min, t_max)?;
        let w = 1.0 - u - v;
        let blended = tri.n[0] * w + tri.n[1] * u + tri.n[2] * v;
        let normal = if blended.length() > 1e-12 {
            blended.normalize()
        } else {
            face_normal(tri.p[0], tri.p[1], tri.p[2]) // corner normals cancelled out
        };
        Some((t, normal))
    }
}

impl Shape for PolyMesh {
    fn transform(&self) -> &Transform {
        &self.transform
    }

    fn material(&self) -> &Material {
        &self.material
    }

    // Whole-mesh hit: linear search over every triangle, keep the nearest.
    fn local_intersect(&self, ray: &Ray, t_min: f64, t_max: f64) -> Option<(f64, Vec3)> {
        // Skip all triangles if the ray misses the bounding box.
        if !ray_hits_box(ray, self.bounds, t_min, t_max) {
            return None;
        }
        let mut closest = None;
        let mut t_max = t_max;
        for i in 0..self.triangles.len() {
            if let Some((t, n)) = self.hit_triangle(i, ray, t_min, t_max) {
                t_max = t; // later triangles must be closer than this
                closest = Some((t, n));
            }
        }
        closest
    }
}



// Equation O + tD = (1 - u - v) P0 + u P1 + v P2  for t, u, v.
// The ray hits inside the triangle when u >= 0, v >= 0 and u + v <= 1.
// Returns (t, u, v).
pub fn intersect_triangle(ray: &Ray, p: [Vec3; 3], t_min: f64, t_max: f64) -> Option<(f64, f64, f64)> {
    let d = ray.direction();
    let e1 = p[1] - p[0];
    let e2 = p[2] - p[0];
    let pvec = d.cross(e2);
    let det = e1.dot(pvec);
    // det near 0: the ray runs parallel to the triangle's plane.
    let scale = e1.length() * e2.length() * d.length();
    if det.abs() <= PARALLEL_EPS * scale {
        return None;
    }
    let inv_det = 1.0 / det;

    let tvec = ray.origin() - p[0];
    let u = tvec.dot(pvec) * inv_det;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let qvec = tvec.cross(e1);
    let v = d.dot(qvec) * inv_det;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = e2.dot(qvec) * inv_det;
    if t <= t_min || t >= t_max {
        return None;
    }
    Some((t, u, v))
}

// Unit normal of a triangle, from the right-hand rule on (p1 - p0) x (p2 - p0).
pub fn face_normal(p0: Vec3, p1: Vec3, p2: Vec3) -> Vec3 {
    (p1 - p0).cross(p2 - p0).normalize()
}

/// Smooth vertex normals: each vertex gets the sum of the (area-weighted)
/// normals of every face that touches it, normalized. Bigger faces count more.
pub fn smooth_vertex_normals(vertices: &[Vec3], faces: &[[usize; 3]]) -> Vec<Vec3> {
    let mut sums = vec![Vec3::new(0.0, 0.0, 0.0); vertices.len()];
    for f in faces {
        // Unnormalized cross product: its length is twice the face area.
        let n = (vertices[f[1]] - vertices[f[0]]).cross(vertices[f[2]] - vertices[f[0]]);
        for &k in f {
            sums[k] = sums[k] + n;
        }
    }
    sums.into_iter()
        .map(|s| if s.length() > 0.0 { s.normalize() } else { Vec3::new(0.0, 1.0, 0.0) })
        .collect()
}

fn bounding_box(vertices: &[Vec3]) -> (Vec3, Vec3) {
    let inf = f64::INFINITY;
    let mut lo = Vec3::new(inf, inf, inf);
    let mut hi = Vec3::new(-inf, -inf, -inf);
    for p in vertices {
        lo = Vec3::new(lo.x.min(p.x), lo.y.min(p.y), lo.z.min(p.z));
        hi = Vec3::new(hi.x.max(p.x), hi.y.max(p.y), hi.z.max(p.z));
    }
    // Pad a little so perfectly flat meshes still have a box with thickness.
    let pad = Vec3::new(1e-6, 1e-6, 1e-6);
    (lo - pad, hi + pad)
}

// Slab test: does the ray pass through the box anywhere in (t_min, t_max)?
fn ray_hits_box(ray: &Ray, (lo, hi): (Vec3, Vec3), t_min: f64, t_max: f64) -> bool {
    let o = ray.origin();
    let d = ray.direction();
    let mut t0 = t_min;
    let mut t1 = t_max;
    for (o, d, lo, hi) in [(o.x, d.x, lo.x, hi.x), (o.y, d.y, lo.y, hi.y), (o.z, d.z, lo.z, hi.z)] {
        if d == 0.0 {
            if o < lo || o > hi {
                return false;
            }
            continue;
        }
        let (mut a, mut b) = ((lo - o) / d, (hi - o) / d);
        if a > b {
            std::mem::swap(&mut a, &mut b);
        }
        t0 = t0.max(a);
        t1 = t1.min(b);
        if t0 > t1 {
            return false;
        }
    }
    true
}

// Square pyramid test
// every edge is hard, 4 normals
pub fn pyramid(material: Material) -> PolyMesh {
    let vertices = vec![
        Vec3::new(-1.0, 0.0, -1.0), // 0 back-left
        Vec3::new(1.0, 0.0, -1.0),  // 1 back-right
        Vec3::new(1.0, 0.0, 1.0),   // 2 front-right
        Vec3::new(-1.0, 0.0, 1.0),  // 3 front-left
        Vec3::new(0.0, 1.5, 0.0),   // 4 
    ];
    // Counter-clockwise when seen from outside, so face normals point out.
    let faces = [
        [3, 2, 4], // front
        [2, 1, 4], // right
        [1, 0, 4], // back
        [0, 3, 4], // left
        [0, 1, 2], // base (two triangles, facing down)
        [0, 2, 3],
    ];
    PolyMesh::flat(vertices, &faces, material)
}

// Dome
pub fn dome(rings: usize, segments: usize, smooth: bool, material: Material) -> PolyMesh {
    assert!(rings >= 1 && segments >= 3);
    let mut vertices = vec![Vec3::new(0.0, 1.0, 0.0)]; // top
    for r in 1..=rings {
        let phi = (r as f64 / rings as f64) * std::f64::consts::FRAC_PI_2; // 0 = top, 90 deg = rim
        for s in 0..segments {
            let theta = s as f64 / segments as f64 * std::f64::consts::TAU;
            vertices.push(Vec3::new(phi.sin() * theta.cos(), phi.cos(), -phi.sin() * theta.sin()));
        }
    }
    let ring_start = |r: usize| 1 + (r - 1) * segments;
    let mut faces = Vec::new();
    for s in 0..segments {
        let next = (s + 1) % segments;
        faces.push([0, ring_start(1) + s, ring_start(1) + next]);
    }
    for r in 1..rings {
        let (a, b) = (ring_start(r), ring_start(r + 1));
        for s in 0..segments {
            let next = (s + 1) % segments;
            faces.push([a + s, b + s, b + next]);
            faces.push([a + s, b + next, a + next]);
        }
    }
    if smooth {
        PolyMesh::smooth(vertices, &faces, material)
    } else {
        PolyMesh::flat(vertices, &faces, material)
    }
}