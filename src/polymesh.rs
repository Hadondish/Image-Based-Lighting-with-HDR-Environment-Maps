//! PolyMesh: a triangle mesh stored with the INDEXED method.
//!
//! Instead of storing three full positions per triangle (which repeats every
//! shared corner), the mesh keeps one list of unique vertices and one list of
//! normals. Each triangle just stores indices into those lists:
//!
//!   vertices:  [p0, p1, p2, p3, ...]        positions, each stored once
//!   normals:   [n0, n1, n2, ...]            vertex normals, each stored once
//!   triangles: [ { v: [0, 1, 2], n: [0, 0, 0] },  ... ]
//!                    ^ which 3 vertices    ^ which normal at each corner
//!
//! A triangle has its own normal index for each of its 3 corners, separate
//! from the vertex index. That is what lets ONE vertex have SEVERAL normals:
//! the apex of a pyramid is shared by 4 faces, and each face can point a
//! different normal at it (hard edges). When neighboring triangles point the
//! same averaged normal at a shared vertex, the surface shades smoothly.
//!
//! Hit testing: the whole-mesh hit loops over every triangle (linear search)
//! and calls the per-triangle hit, keeping the nearest. Each triangle uses the
//! Moller-Trumbore test, which returns t and the barycentric weights (u, v).
//! The shading normal is the weighted average of the 3 corner normals:
//!
//!   n = normalize( (1 - u - v) * n0  +  u * n1  +  v * n2 )

use crate::material::Material;
use crate::ray::Ray;
use crate::shape::Shape;
use crate::transform::Transform;
use crate::vec3::Vec3;

/// Rays closer to parallel than this (relative to the triangle) are misses.
const PARALLEL_EPS: f64 = 1e-12;

/// One triangle: indices of its 3 vertices and of the normal at each corner.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Triangle {
    pub v: [usize; 3],
    pub n: [usize; 3],
}

/// A triangle with its indices looked up: the actual positions and normals.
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
    /// Axis-aligned bounding box (min, max) in object space, for a quick reject.
    bounds: (Vec3, Vec3),
    /// Final project: the BVH nodes; node 0 is the root.
    bvh: Vec<BvhNode>,
    /// Triangle numbers in BVH order: each leaf owns a run of this list.
    bvh_order: Vec<u32>,
    /// true: search the BVH. false: test every triangle (Stage 3 linear search).
    pub use_bvh: bool,
    /// Final project: an optional material per triangle (an index into
    /// `part_materials`), so a whole car is ONE mesh with one BVH.
    /// Empty: every triangle uses `material`.
    tri_material: Vec<u16>,
    part_materials: Vec<Material>,
}

// Final project: a bounding volume hierarchy (BVH; Kay and Kajiya 1986).
// A car is hundreds of thousands of triangles, and image-based lighting
// traces many rays per pixel, so testing every triangle for every ray is far
// too slow. The BVH is a binary tree of boxes: the root box holds the whole
// mesh, each node splits its triangles into two halves (at the middle
// triangle along the box's longest side), and leaves hold at most a few
// triangles. A ray that misses a box skips everything inside it, so a hit
// costs about log2(triangles) box tests instead of one test per triangle.
//
// One node. A leaf (count > 0) owns triangles bvh_order[first .. first+count].
// An inner node (count == 0) has its two children at bvh[first] and bvh[first+1].
#[derive(Debug, Clone, Copy)]
struct BvhNode {
    lo: Vec3,
    hi: Vec3,
    first: u32,
    count: u32,
}

/// Leaves hold at most this many triangles.
const BVH_LEAF_SIZE: usize = 4;

impl PolyMesh {
    /// Build a mesh from indexed data. Panics on an out-of-range index.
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
        let (bvh, bvh_order) = build_bvh(&vertices, &triangles);
        Self {
            vertices,
            normals: normals.into_iter().map(|n| n.normalize()).collect(),
            triangles,
            transform: Transform::identity(),
            material,
            bounds,
            bvh,
            bvh_order,
            use_bvh: true,
            tri_material: Vec::new(),
            part_materials: Vec::new(),
        }
    }

    /// Hard edges: every triangle gets its own face normal at all 3 corners,
    /// so shared vertices end up with several normals.
    pub fn flat(vertices: Vec<Vec3>, faces: &[[usize; 3]], material: Material) -> Self {
        let mut normals = Vec::with_capacity(faces.len());
        let mut triangles = Vec::with_capacity(faces.len());
        for (i, f) in faces.iter().enumerate() {
            normals.push(face_normal(vertices[f[0]], vertices[f[1]], vertices[f[2]]));
            triangles.push(Triangle { v: *f, n: [i, i, i] });
        }
        Self::new(vertices, normals, triangles, material)
    }

    /// Smooth edges: one averaged normal per vertex, shared by every triangle
    /// that touches it (normal index = vertex index).
    pub fn smooth(vertices: Vec<Vec3>, faces: &[[usize; 3]], material: Material) -> Self {
        let normals = smooth_vertex_normals(&vertices, faces);
        let triangles = faces.iter().map(|f| Triangle { v: *f, n: *f }).collect();
        Self::new(vertices, normals, triangles, material)
    }

    /// Place the mesh in the world (translate / rotate / scale).
    /// Give each triangle its own material: `per_triangle[i]` indexes `materials`.
    pub fn with_triangle_materials(mut self, materials: Vec<Material>, per_triangle: Vec<u16>) -> Self {
        assert_eq!(per_triangle.len(), self.triangles.len(), "one material index per triangle");
        assert!(per_triangle.iter().all(|&m| (m as usize) < materials.len()), "material index out of range");
        self.part_materials = materials;
        self.tri_material = per_triangle;
        self
    }

    pub fn with_transform(mut self, transform: Transform) -> Self {
        self.transform = transform;
        self
    }

    pub fn triangle_count(&self) -> usize {
        self.triangles.len()
    }

    /// Fetch the positions and normals of triangle `i`.
    pub fn triangle(&self, i: usize) -> TriangleData {
        let tri = &self.triangles[i];
        TriangleData {
            p: tri.v.map(|k| self.vertices[k]),
            n: tri.n.map(|k| self.normals[k]),
        }
    }

    /// Iterate over every triangle's positions and normals.
    #[allow(dead_code)] // used by tests; handy for later stages
    pub fn iter_triangles(&self) -> impl Iterator<Item = TriangleData> + '_ {
        (0..self.triangles.len()).map(move |i| self.triangle(i))
    }

    /// Per-triangle hit: returns (t, interpolated normal) for triangle `i`.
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

    /// Whole-mesh hit: through the BVH, or by linear search.
    fn local_intersect(&self, ray: &Ray, t_min: f64, t_max: f64) -> Option<(f64, Vec3)> {
        self.local_intersect_part(ray, t_min, t_max).map(|(t, n, _)| (t, n))
    }

    /// Same, but also says WHICH triangle was hit, so part_material can
    /// look up that triangle's own material.
    fn local_intersect_part(&self, ray: &Ray, t_min: f64, t_max: f64) -> Option<(f64, Vec3, usize)> {
        if self.use_bvh {
            self.intersect_bvh_part(ray, t_min, t_max)
        } else {
            self.intersect_linear_part(ray, t_min, t_max)
        }
    }

    fn part_material(&self, triangle: usize) -> Material {
        match self.tri_material.get(triangle) {
            Some(&m) => self.part_materials[m as usize],
            None => self.material,
        }
    }
}

impl PolyMesh {
    /// Stage 3: linear search over every triangle, keep the nearest.
    pub fn intersect_linear(&self, ray: &Ray, t_min: f64, t_max: f64) -> Option<(f64, Vec3)> {
        self.intersect_linear_part(ray, t_min, t_max).map(|(t, n, _)| (t, n))
    }

    /// BVH search (below), without the triangle number.
    pub fn intersect_bvh(&self, ray: &Ray, t_min: f64, t_max: f64) -> Option<(f64, Vec3)> {
        self.intersect_bvh_part(ray, t_min, t_max).map(|(t, n, _)| (t, n))
    }

    /// Linear search that also returns the triangle number.
    fn intersect_linear_part(&self, ray: &Ray, t_min: f64, t_max: f64) -> Option<(f64, Vec3, usize)> {
        // Cheap early-out: skip all triangles if the ray misses the bounding box.
        if !ray_hits_box(ray, self.bounds, t_min, t_max) {
            return None;
        }
        let mut closest = None;
        let mut t_max = t_max;
        for i in 0..self.triangles.len() {
            if let Some((t, n)) = self.hit_triangle(i, ray, t_min, t_max) {
                t_max = t; // later triangles must be closer than this
                closest = Some((t, n, i));
            }
        }
        closest
    }

    /// BVH search: walk the tree from the root. A box the ray misses (or only
    /// reaches beyond the closest hit found so far) is skipped with everything
    /// inside it. The nearer child is visited first, so a close hit is found
    /// early and shrinks t_max, which then rules out more of the farther boxes.
    fn intersect_bvh_part(&self, ray: &Ray, t_min: f64, t_max: f64) -> Option<(f64, Vec3, usize)> {
        if self.bvh.is_empty() {
            return None;
        }
        let o = ray.origin();
        let d = ray.direction();
        let inv = Vec3::new(1.0 / d.x, 1.0 / d.y, 1.0 / d.z);
        let root = &self.bvh[0];
        slab_test(o, inv, root.lo, root.hi, t_min, t_max)?;
        let mut closest = None;
        let mut t_max = t_max;
        let mut stack = [0u32; 64]; // nodes still to visit (their boxes were hit)
        let mut top = 1;
        while top > 0 {
            top -= 1;
            let node = &self.bvh[stack[top] as usize];
            if node.count > 0 {
                // Leaf: test its few triangles.
                let first = node.first as usize;
                for &tri in &self.bvh_order[first..first + node.count as usize] {
                    if let Some((t, n)) = self.hit_triangle(tri as usize, ray, t_min, t_max) {
                        t_max = t;
                        closest = Some((t, n, tri as usize));
                    }
                }
            } else {
                // Inner node: queue the children whose boxes the ray hits.
                let (a, b) = (node.first, node.first + 1);
                let ta = { let n = &self.bvh[a as usize]; slab_test(o, inv, n.lo, n.hi, t_min, t_max) };
                let tb = { let n = &self.bvh[b as usize]; slab_test(o, inv, n.lo, n.hi, t_min, t_max) };
                match (ta, tb) {
                    // Push the farther one first, so the nearer one is popped next.
                    (Some(ta), Some(tb)) => {
                        let (near, far) = if ta <= tb { (a, b) } else { (b, a) };
                        stack[top] = far;
                        stack[top + 1] = near;
                        top += 2;
                    }
                    (Some(_), None) => { stack[top] = a; top += 1; }
                    (None, Some(_)) => { stack[top] = b; top += 1; }
                    (None, None) => {}
                }
            }
        }
        closest
    }

    /// Number of BVH nodes (printed when a model loads).
    pub fn bvh_node_count(&self) -> usize {
        self.bvh.len()
    }
}

/// Ray-box test with a precomputed 1/direction (the slab method): the ray is
/// inside the box between the largest of the three entry distances and the
/// smallest of the three exit distances. Returns the entry distance, or None.
fn slab_test(o: Vec3, inv: Vec3, lo: Vec3, hi: Vec3, t_min: f64, t_max: f64) -> Option<f64> {
    let (mut t0, mut t1) = (t_min, t_max);
    for (o, inv, lo, hi) in [(o.x, inv.x, lo.x, hi.x), (o.y, inv.y, lo.y, hi.y), (o.z, inv.z, lo.z, hi.z)] {
        let (a, b) = ((lo - o) * inv, (hi - o) * inv);
        // f64::min/max ignore a NaN (0 * infinity for a ray lying in a slab face).
        t0 = t0.max(a.min(b));
        t1 = t1.min(a.max(b));
        if t0 > t1 {
            return None;
        }
    }
    Some(t0)
}

fn axis(v: Vec3, a: usize) -> f64 {
    match a {
        0 => v.x,
        1 => v.y,
        _ => v.z,
    }
}

/// Build the BVH by median split: start with all triangles in one leaf, then
/// while a leaf has too many, split it at the middle triangle center along the
/// longest side of the box around the centers.
fn build_bvh(vertices: &[Vec3], triangles: &[Triangle]) -> (Vec<BvhNode>, Vec<u32>) {
    if triangles.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let corners = |t: &Triangle| t.v.map(|k| vertices[k]);
    let centers: Vec<Vec3> = triangles
        .iter()
        .map(|t| {
            let p = corners(t);
            (p[0] + p[1] + p[2]) * (1.0 / 3.0)
        })
        .collect();
    let box_of = |ids: &[u32]| {
        let pts: Vec<Vec3> = ids.iter().flat_map(|&i| corners(&triangles[i as usize])).collect();
        bounding_box(&pts)
    };

    let mut order: Vec<u32> = (0..triangles.len() as u32).collect();
    let (lo, hi) = box_of(&order);
    let mut nodes = vec![BvhNode { lo, hi, first: 0, count: order.len() as u32 }];
    let mut todo = vec![0usize];
    while let Some(ni) = todo.pop() {
        let (first, count) = (nodes[ni].first as usize, nodes[ni].count as usize);
        if count <= BVH_LEAF_SIZE {
            continue;
        }
        // Longest side of the box around the triangle centers.
        let ids = &mut order[first..first + count];
        let center_pts: Vec<Vec3> = ids.iter().map(|&i| centers[i as usize]).collect();
        let (clo, chi) = bounding_box(&center_pts);
        let ext = chi - clo;
        let a = if ext.x >= ext.y && ext.x >= ext.z { 0 } else if ext.y >= ext.z { 1 } else { 2 };
        if axis(ext, a) < 1e-9 {
            continue; // all centers in one spot: can't split, stays a leaf
        }
        // Median split: the smaller half of the centers goes left.
        let mid = count / 2;
        ids.select_nth_unstable_by(mid, |&i, &j| axis(centers[i as usize], a).total_cmp(&axis(centers[j as usize], a)));
        let (left_lo, left_hi) = box_of(&ids[..mid]);
        let (right_lo, right_hi) = box_of(&ids[mid..]);
        let left = nodes.len();
        nodes.push(BvhNode { lo: left_lo, hi: left_hi, first: first as u32, count: mid as u32 });
        nodes.push(BvhNode { lo: right_lo, hi: right_hi, first: (first + mid) as u32, count: (count - mid) as u32 });
        nodes[ni].first = left as u32;
        nodes[ni].count = 0;
        todo.push(left);
        todo.push(left + 1);
    }
    (nodes, order)
}

/// Moller-Trumbore ray/triangle test.
///
/// Solves  O + tD = (1 - u - v) P0 + u P1 + v P2  for t, u, v.
/// The ray hits inside the triangle when u >= 0, v >= 0 and u + v <= 1.
/// Returns (t, u, v).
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

/// Unit normal of a triangle, from the right-hand rule on (p1 - p0) x (p2 - p0).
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

/// Slab test: does the ray pass through the box anywhere in (t_min, t_max)?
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

// --- hard-coded test meshes (Step 3) ----------------------------------------

/// Square pyramid: base 2 x 2 on y = 0, apex at height 1.5. Flat normals, so
/// every edge is hard and the apex has 4 different normals.
pub fn pyramid(material: Material) -> PolyMesh {
    let vertices = vec![
        Vec3::new(-1.0, 0.0, -1.0), // 0 back-left
        Vec3::new(1.0, 0.0, -1.0),  // 1 back-right
        Vec3::new(1.0, 0.0, 1.0),   // 2 front-right
        Vec3::new(-1.0, 0.0, 1.0),  // 3 front-left
        Vec3::new(0.0, 1.5, 0.0),   // 4 apex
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

/// A dome made of connected triangles: rings of vertices on a hemisphere,
/// joined into a triangle strip. `smooth` picks averaged vertex normals
/// (smooth edges) or face normals (faceted).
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vec3::Color;

    const EPS: f64 = 1e-9;

    fn grey() -> Material {
        Material::lambert(Color::new(0.5, 0.5, 0.5))
    }

    fn close(a: Vec3, b: Vec3, eps: f64) -> bool {
        (a.x - b.x).abs() < eps && (a.y - b.y).abs() < eps && (a.z - b.z).abs() < eps
    }

    /// Right triangle in the z = 0 plane: (0,0,0), (1,0,0), (0,1,0).
    fn unit_tri() -> [Vec3; 3] {
        [Vec3::new(0.0, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0)]
    }

    fn toward_neg_z(x: f64, y: f64) -> Ray {
        Ray::new(Vec3::new(x, y, 5.0), Vec3::new(0.0, 0.0, -1.0))
    }

    #[test]
    fn each_triangle_keeps_its_own_material() {
        // Two triangles side by side, red on the left, blue on the right.
        let red = Material::lambert(Color::new(1.0, 0.0, 0.0));
        let blue = Material::lambert(Color::new(0.0, 0.0, 1.0));
        let v = vec![
            Vec3::new(-2.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 0.0), Vec3::new(-1.0, 1.0, 0.0),
            Vec3::new(0.0, 0.0, 0.0), Vec3::new(2.0, 0.0, 0.0), Vec3::new(1.0, 1.0, 0.0),
        ];
        let mesh = PolyMesh::flat(v, &[[0, 1, 2], [3, 4, 5]], red).with_triangle_materials(vec![red, blue], vec![0, 1]);
        let hit_at = |x: f64| mesh.hit(&Ray::new(Vec3::new(x, 0.3, 5.0), Vec3::new(0.0, 0.0, -1.0)), 1e-6, f64::INFINITY).unwrap();
        assert_eq!(hit_at(-1.0).material, red);
        assert_eq!(hit_at(1.0).material, blue);
    }

    #[test]
    fn bvh_finds_exactly_what_brute_force_finds() {
        // A detailed dome hit by many random rays: the BVH must report the
        // same nearest hit as testing every triangle.
        let mesh = dome(30, 60, true, Material::lambert(Color::new(0.5, 0.5, 0.5)));
        assert!(mesh.bvh_node_count() > 100);
        let mut rng = crate::sampling::Rng::new(3);
        let mut hits = 0;
        for _ in 0..5000 {
            let o = Vec3::new(rng.next_f64() * 6.0 - 3.0, rng.next_f64() * 6.0 - 3.0, rng.next_f64() * 6.0 - 3.0);
            let target = Vec3::new(rng.next_f64() * 2.0 - 1.0, rng.next_f64(), rng.next_f64() * 2.0 - 1.0);
            let ray = Ray::new(o, (target - o).normalize());
            match (mesh.intersect_bvh(&ray, 1e-6, f64::INFINITY), mesh.intersect_linear(&ray, 1e-6, f64::INFINITY)) {
                (Some((ta, na)), Some((tb, nb))) => {
                    assert!((ta - tb).abs() < 1e-9 && (na - nb).length() < 1e-9);
                    hits += 1;
                }
                (None, None) => {}
                _ => panic!("BVH and brute force disagree"),
            }
        }
        assert!(hits > 1000);
    }

    #[test]
    fn triangle_hit_known_answer() {
        // Straight down -Z at (0.25, 0.25): hits z = 0 at t = 5, u = v = 0.25.
        let (t, u, v) = intersect_triangle(&toward_neg_z(0.25, 0.25), unit_tri(), 1e-6, f64::INFINITY).unwrap();
        assert!((t - 5.0).abs() < EPS);
        assert!((u - 0.25).abs() < EPS && (v - 0.25).abs() < EPS);
    }

    #[test]
    fn barycentrics_rebuild_the_hit_point() {
        let tri = [Vec3::new(-1.0, 2.0, -3.0), Vec3::new(4.0, 0.5, -2.0), Vec3::new(0.5, 5.0, -4.0)];
        let target = tri[0] * 0.2 + tri[1] * 0.5 + tri[2] * 0.3;
        let origin = Vec3::new(1.0, 1.0, 10.0);
        let ray = Ray::new(origin, (target - origin).normalize());
        let (t, u, v) = intersect_triangle(&ray, tri, 1e-6, f64::INFINITY).unwrap();
        assert!(close(ray.at(t), target, 1e-9));
        assert!((u - 0.5).abs() < 1e-9 && (v - 0.3).abs() < 1e-9);
    }

    #[test]
    fn misses_outside_triangle_and_behind_ray() {
        let tri = unit_tri();
        assert!(intersect_triangle(&toward_neg_z(0.8, 0.8), tri, 1e-6, f64::INFINITY).is_none()); // u+v > 1
        assert!(intersect_triangle(&toward_neg_z(-0.1, 0.5), tri, 1e-6, f64::INFINITY).is_none()); // u < 0
        let away = Ray::new(Vec3::new(0.25, 0.25, 5.0), Vec3::new(0.0, 0.0, 1.0));
        assert!(intersect_triangle(&away, tri, 1e-6, f64::INFINITY).is_none());
    }

    #[test]
    fn parallel_ray_misses() {
        let ray = Ray::new(Vec3::new(-1.0, 0.2, 0.0), Vec3::new(1.0, 0.0, 0.0));
        assert!(intersect_triangle(&ray, unit_tri(), 1e-6, f64::INFINITY).is_none());
    }

    #[test]
    fn hits_from_either_side() {
        let from_below = Ray::new(Vec3::new(0.25, 0.25, -5.0), Vec3::new(0.0, 0.0, 1.0));
        assert!(intersect_triangle(&from_below, unit_tri(), 1e-6, f64::INFINITY).is_some());
    }

    #[test]
    fn pyramid_apex_has_four_normals() {
        let p = pyramid(grey());
        assert_eq!(p.vertices.len(), 5);
        assert_eq!(p.triangle_count(), 6);
        // Collect every normal used at the apex (vertex 4).
        let mut apex_normals = Vec::new();
        for tri in &p.triangles {
            for k in 0..3 {
                if tri.v[k] == 4 {
                    apex_normals.push(p.normals[tri.n[k]]);
                }
            }
        }
        assert_eq!(apex_normals.len(), 4);
        for i in 0..4 {
            for j in i + 1..4 {
                assert!(!close(apex_normals[i], apex_normals[j], 1e-6), "apex normals should differ");
            }
        }
    }

    #[test]
    fn iterate_triangles_fetches_vertices_and_normals() {
        let p = pyramid(grey());
        let all: Vec<TriangleData> = p.iter_triangles().collect();
        assert_eq!(all.len(), 6);
        // Front face is vertices 3, 2, 4.
        assert_eq!(all[0].p, [p.vertices[3], p.vertices[2], p.vertices[4]]);
        // Flat shading: all 3 corner normals of a face are the same.
        assert_eq!(all[0].n[0], all[0].n[1]);
        assert_eq!(all[0].n[1], all[0].n[2]);
    }

    #[test]
    fn pyramid_face_normals_point_outward() {
        let p = pyramid(grey());
        let center = Vec3::new(0.0, 0.5, 0.0);
        for tri in p.iter_triangles() {
            let centroid = (tri.p[0] + tri.p[1] + tri.p[2]) * (1.0 / 3.0);
            assert!(tri.n[0].dot(centroid - center) > 0.0);
        }
    }

    #[test]
    fn mesh_hit_picks_nearest_triangle() {
        // Two parallel triangles, z = 0 and z = -2. A ray from z = 5 must hit z = 0 first.
        let vertices = vec![
            Vec3::new(-1.0, -1.0, -2.0), Vec3::new(1.0, -1.0, -2.0), Vec3::new(0.0, 1.0, -2.0),
            Vec3::new(-1.0, -1.0, 0.0), Vec3::new(1.0, -1.0, 0.0), Vec3::new(0.0, 1.0, 0.0),
        ];
        let mesh = PolyMesh::flat(vertices, &[[0, 1, 2], [3, 4, 5]], grey());
        let hit = mesh.hit(&toward_neg_z(0.0, 0.0), 1e-6, f64::INFINITY).unwrap();
        assert!((hit.t - 5.0).abs() < EPS);
        assert!(close(hit.point, Vec3::new(0.0, 0.0, 0.0), EPS));
    }

    #[test]
    fn normal_is_weighted_average_of_corner_normals() {
        // Corner normals tilted three different ways. At a corner the normal
        // must equal that corner's normal; at the centroid, their average.
        let vertices = unit_tri().to_vec();
        let normals = vec![
            Vec3::new(-1.0, 0.0, 1.0).normalize(),
            Vec3::new(1.0, 0.0, 1.0).normalize(),
            Vec3::new(0.0, 1.0, 1.0).normalize(),
        ];
        let mesh = PolyMesh::new(vertices, normals.clone(), vec![Triangle { v: [0, 1, 2], n: [0, 1, 2] }], grey());

        let near_corner1 = mesh.hit_triangle(0, &toward_neg_z(1.0 - 1e-9, 1e-10), 1e-6, f64::INFINITY).unwrap().1;
        assert!(close(near_corner1, normals[1], 1e-6));

        let c = 1.0 / 3.0;
        let at_centroid = mesh.hit_triangle(0, &toward_neg_z(c, c), 1e-6, f64::INFINITY).unwrap().1;
        let expected = (normals[0] + normals[1] + normals[2]).normalize();
        assert!(close(at_centroid, expected, 1e-9));
    }

    #[test]
    fn smooth_dome_shares_normals_flat_dome_does_not() {
        let smooth = dome(3, 8, true, grey());
        let flat = dome(3, 8, false, grey());
        assert_eq!(smooth.normals.len(), smooth.vertices.len()); // one normal per vertex
        assert_eq!(flat.normals.len(), flat.triangle_count()); // one normal per face
        // A smooth dome's vertex normals point straight out from the center (it's a hemisphere).
        let top = smooth.normals[0];
        assert!(close(top, Vec3::new(0.0, 1.0, 0.0), 1e-9));
    }

    #[test]
    fn bounding_box_rejects_far_rays_but_keeps_hits() {
        let mesh = pyramid(grey());
        let miss = Ray::new(Vec3::new(10.0, 10.0, 10.0), Vec3::new(0.0, 0.0, -1.0));
        assert!(mesh.hit(&miss, 1e-6, f64::INFINITY).is_none());
        let down = Ray::new(Vec3::new(0.0, 5.0, 0.0), Vec3::new(0.0, -1.0, 0.0));
        let hit = mesh.hit(&down, 1e-6, f64::INFINITY).unwrap();
        assert!((hit.t - 3.5).abs() < 1e-9); // apex at y = 1.5
    }

    #[test]
    fn transform_moves_the_mesh() {
        let mesh = pyramid(grey()).with_transform(Transform::new(
            Vec3::new(5.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(2.0, 2.0, 2.0),
        ));
        let down = Ray::new(Vec3::new(5.0, 10.0, 0.0), Vec3::new(0.0, -1.0, 0.0));
        let hit = mesh.hit(&down, 1e-6, f64::INFINITY).unwrap();
        assert!((hit.t - 7.0).abs() < 1e-9); // apex scaled to y = 3
    }

    #[test]
    #[should_panic]
    fn bad_index_panics() {
        PolyMesh::flat(vec![Vec3::new(0.0, 0.0, 0.0)], &[[0, 1, 2]], grey());
    }
}