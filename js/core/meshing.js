/*
 * 网格提取与后处理工具（TSDF / IMLS 共用）
 *
 * - Marching Tetrahedra：把体素标量场提取为带顶点颜色的三角网格
 * - Laplacian / Taubin 平滑：Taubin 平滑不会像 Laplacian 那样明显收缩
 * - 连通域过滤：去掉离群的碎小面片
 * - 顶点法线与法线平滑
 *
 * 无 DOM / WebGL 依赖，可在 Node 中测试。
 */

const CUBE_CORNERS = [
  [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
  [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
];

// 6 个四面体（共享 0-6 主对角线），保证相邻立方体剖分一致
const TETS = [
  [0, 1, 2, 6],
  [0, 2, 3, 6],
  [0, 3, 7, 6],
  [0, 7, 4, 6],
  [0, 4, 5, 6],
  [0, 5, 1, 6],
];

/**
 * 从体素标量场提取三角网格。
 *
 * volume = { tsdf, weight, color:[r,g,b], dims:[nx,ny,nz], origin, voxel }
 * opts.background: 若为数值，则把 weight<=0 的体素视为该正距离背景，
 *                  用于 IMLS 的 background SDF（闭合开放表面）；为 null 时
 *                  只处理 8 个角都已知的立方体（经典 TSDF 行为）。
 */
export function marchingTetrahedra(volume, emit, yieldFn, check, opts = {}) {
  const { tsdf, weight, color, dims, origin, voxel } = volume;
  const background = opts.background == null ? null : opts.background;
  const [nx, ny, nz] = dims;
  const nxny = nx * ny;
  const totalVox = nx * ny * nz;

  const positions = [];
  const colors = [];
  const indices = [];
  const vertexMap = new Map();

  const cornerWorld = (i, j, k) => [
    origin[0] + i * voxel,
    origin[1] + j * voxel,
    origin[2] + k * voxel,
  ];

  const addVertex = (g0, g1, v0, v1, c0, c1) => {
    const key = g0 < g1 ? g0 * totalVox + g1 : g1 * totalVox + g0;
    const existing = vertexMap.get(key);
    if (existing !== undefined) return existing;
    const t = v0 / (v0 - v1);

    const i0 = g0 % nx, j0 = ((g0 / nx) | 0) % ny, k0 = (g0 / nxny) | 0;
    const i1 = g1 % nx, j1 = ((g1 / nx) | 0) % ny, k1 = (g1 / nxny) | 0;
    const p0 = cornerWorld(i0, j0, k0);
    const p1 = cornerWorld(i1, j1, k1);
    const idx = positions.length / 3;
    positions.push(
      p0[0] + (p1[0] - p0[0]) * t,
      p0[1] + (p1[1] - p0[1]) * t,
      p0[2] + (p1[2] - p0[2]) * t,
    );
    colors.push(
      (color[0][g0] + (color[0][g1] - color[0][g0]) * t) / 255,
      (color[1][g0] + (color[1][g1] - color[1][g0]) * t) / 255,
      (color[2][g0] + (color[2][g1] - color[2][g0]) * t) / 255,
    );
    vertexMap.set(key, idx);
    return idx;
  };

  const emitTri = (a, b, c, insideCentroid, outsideCentroid) => {
    if (a === b || b === c || a === c) return;
    const ax = positions[a * 3], ay = positions[a * 3 + 1], az = positions[a * 3 + 2];
    const bx = positions[b * 3], by = positions[b * 3 + 1], bz = positions[b * 3 + 2];
    const cx = positions[c * 3], cy = positions[c * 3 + 1], cz = positions[c * 3 + 2];
    const ux = bx - ax, uy = by - ay, uz = bz - az;
    const vx = cx - ax, vy = cy - ay, vz = cz - az;
    const nx0 = uy * vz - uz * vy;
    const ny0 = uz * vx - ux * vz;
    const nz0 = ux * vy - uy * vx;
    const dirx = outsideCentroid[0] - insideCentroid[0];
    const diry = outsideCentroid[1] - insideCentroid[1];
    const dirz = outsideCentroid[2] - insideCentroid[2];
    if (nx0 * dirx + ny0 * diry + nz0 * dirz < 0) {
      indices.push(a, c, b);
    } else {
      indices.push(a, b, c);
    }
  };

  const vals = new Float64Array(8);
  const gids = new Int32Array(8);

  for (let k = 0; k < nz - 1; k++) {
    if ((k & 15) === 0) {
      if (check) check();
      if (emit) emit('mesh', `Marching Tetrahedra ${Math.round((k / (nz - 1)) * 100)}%`,
        0.82 + 0.15 * (k / Math.max(1, nz - 1)));
    }
    for (let j = 0; j < ny - 1; j++) {
      const baseJ = k * nxny + j * nx;
      for (let i = 0; i < nx - 1; i++) {
        const base = baseJ + i;
        let anyPos = false, anyNeg = false;
        let missing = false;
        for (let c = 0; c < 8; c++) {
          const [dx, dy, dz] = CUBE_CORNERS[c];
          const g = base + dx + dy * nx + dz * nxny;
          gids[c] = g;
          if (!(weight[g] > 0)) {
            if (background == null) { missing = true; break; }
            vals[c] = background;
            anyPos = true;
            continue;
          }
          const v = tsdf[g];
          vals[c] = v;
          if (v < 0) anyNeg = true; else anyPos = true;
        }
        if (missing || !anyNeg || !anyPos) continue;

        for (let ti = 0; ti < TETS.length; ti++) {
          const tet = TETS[ti];
          const inside = [];
          const outside = [];
          for (let c = 0; c < 4; c++) {
            if (vals[tet[c]] < 0) inside.push(c);
            else outside.push(c);
          }
          if (!inside.length || !outside.length) continue;

          const inCentroid = [0, 0, 0];
          for (const c of inside) {
            const g = gids[tet[c]];
            inCentroid[0] += origin[0] + (g % nx) * voxel;
            inCentroid[1] += origin[1] + (((g / nx) | 0) % ny) * voxel;
            inCentroid[2] += origin[2] + ((g / nxny) | 0) * voxel;
          }
          inCentroid[0] /= inside.length; inCentroid[1] /= inside.length; inCentroid[2] /= inside.length;

          const outCentroid = [0, 0, 0];
          for (const c of outside) {
            const g = gids[tet[c]];
            outCentroid[0] += origin[0] + (g % nx) * voxel;
            outCentroid[1] += origin[1] + (((g / nx) | 0) % ny) * voxel;
            outCentroid[2] += origin[2] + ((g / nxny) | 0) * voxel;
          }
          outCentroid[0] /= outside.length; outCentroid[1] /= outside.length; outCentroid[2] /= outside.length;

          const edgeVertex = (a, b) => {
            const ga = gids[tet[a]], gb = gids[tet[b]];
            return addVertex(ga, gb, vals[tet[a]], vals[tet[b]],
              [color[0][ga], color[1][ga], color[2][ga]],
              [color[0][gb], color[1][gb], color[2][gb]]);
          };

          if (inside.length === 1) {
            const iv = inside[0];
            const v0 = edgeVertex(iv, outside[0]);
            const v1 = edgeVertex(iv, outside[1]);
            const v2 = edgeVertex(iv, outside[2]);
            emitTri(v0, v1, v2, inCentroid, outCentroid);
          } else if (inside.length === 3) {
            const ov = outside[0];
            const v0 = edgeVertex(ov, inside[0]);
            const v1 = edgeVertex(ov, inside[1]);
            const v2 = edgeVertex(ov, inside[2]);
            emitTri(v0, v1, v2, inCentroid, outCentroid);
          } else {
            const i0 = inside[0], i1 = inside[1];
            const o0 = outside[0], o1 = outside[1];
            const a = edgeVertex(i0, o0);
            const b = edgeVertex(i0, o1);
            const c = edgeVertex(i1, o1);
            const d = edgeVertex(i1, o0);
            emitTri(a, b, c, inCentroid, outCentroid);
            emitTri(a, c, d, inCentroid, outCentroid);
          }
        }
      }
    }
  }

  return {
    positions: new Float32Array(positions),
    colors: new Float32Array(colors),
    indices: new Uint32Array(indices),
  };
}

function laplacianStep(positions, indices, lambda) {
  const vcount = positions.length / 3;
  const sums = new Float32Array(vcount * 3);
  const counts = new Uint32Array(vcount);
  for (let i = 0; i < indices.length; i += 3) {
    const a = indices[i], b = indices[i + 1], c = indices[i + 2];
    for (const [u, v] of [[a, b], [b, c], [c, a]]) {
      sums[u * 3] += positions[v * 3];
      sums[u * 3 + 1] += positions[v * 3 + 1];
      sums[u * 3 + 2] += positions[v * 3 + 2];
      counts[u]++;
    }
  }
  for (let v = 0; v < vcount; v++) {
    if (!counts[v]) continue;
    const inv = 1 / counts[v];
    positions[v * 3] += lambda * (sums[v * 3] * inv - positions[v * 3]);
    positions[v * 3 + 1] += lambda * (sums[v * 3 + 1] * inv - positions[v * 3 + 1]);
    positions[v * 3 + 2] += lambda * (sums[v * 3 + 2] * inv - positions[v * 3 + 2]);
  }
}

/** 经典 Laplacian 平滑（会轻微收缩） */
export function smoothMesh(positions, indices, iterations = 1, lambda = 0.35) {
  const out = Float32Array.from(positions);
  for (let it = 0; it < iterations; it++) laplacianStep(out, indices, lambda);
  return out;
}

/** Taubin 平滑：λ/μ 交替，去除高频噪声但几乎不收缩体积 */
export function taubinSmooth(positions, indices, iterations = 2, lambda = 0.5, mu = -0.53) {
  const out = Float32Array.from(positions);
  for (let it = 0; it < iterations; it++) {
    laplacianStep(out, indices, lambda);
    laplacianStep(out, indices, mu);
  }
  return out;
}

/** 顶点法线（面积加权），与 Three.js computeVertexNormals 的约定一致 */
export function computeNormals(positions, indices) {
  const normals = new Float32Array(positions.length);
  for (let i = 0; i < indices.length; i += 3) {
    const a = indices[i] * 3, b = indices[i + 1] * 3, c = indices[i + 2] * 3;
    const ux = positions[b] - positions[a];
    const uy = positions[b + 1] - positions[a + 1];
    const uz = positions[b + 2] - positions[a + 2];
    const vx = positions[c] - positions[a];
    const vy = positions[c + 1] - positions[a + 1];
    const vz = positions[c + 2] - positions[a + 2];
    const nx = uy * vz - uz * vy;
    const ny = uz * vx - ux * vz;
    const nz = ux * vy - uy * vx;
    for (const d of [a, b, c]) {
      normals[d] += nx;
      normals[d + 1] += ny;
      normals[d + 2] += nz;
    }
  }
  for (let i = 0; i < normals.length; i += 3) {
    const n = Math.hypot(normals[i], normals[i + 1], normals[i + 2]) || 1;
    normals[i] /= n;
    normals[i + 1] /= n;
    normals[i + 2] /= n;
  }
  return normals;
}

/** 顶点法线邻域平均（用于平滑着色） */
export function smoothNormals(normals, indices, iterations = 1, lambda = 0.5) {
  const vcount = normals.length / 3;
  let src = Float32Array.from(normals);
  for (let it = 0; it < iterations; it++) {
    const out = Float32Array.from(src);
    const sums = new Float32Array(vcount * 3);
    const counts = new Uint32Array(vcount);
    for (let i = 0; i < indices.length; i += 3) {
      const a = indices[i], b = indices[i + 1], c = indices[i + 2];
      for (const [u, v] of [[a, b], [b, c], [c, a]]) {
        sums[u * 3] += src[v * 3];
        sums[u * 3 + 1] += src[v * 3 + 1];
        sums[u * 3 + 2] += src[v * 3 + 2];
        counts[u]++;
      }
    }
    for (let v = 0; v < vcount; v++) {
      if (!counts[v]) continue;
      const inv = 1 / counts[v];
      const nx = src[v * 3] * (1 - lambda) + sums[v * 3] * inv * lambda;
      const ny = src[v * 3 + 1] * (1 - lambda) + sums[v * 3 + 1] * inv * lambda;
      const nz = src[v * 3 + 2] * (1 - lambda) + sums[v * 3 + 2] * inv * lambda;
      const len = Math.hypot(nx, ny, nz) || 1;
      out[v * 3] = nx / len;
      out[v * 3 + 1] = ny / len;
      out[v * 3 + 2] = nz / len;
    }
    src = out;
  }
  return src;
}

/**
 * 按顶点连通性过滤小面片（离群块）。返回重映射后的网格。
 * minFraction: 小于最大连通域该比例的面片被丢弃；minTriangles: 绝对下限。
 */
export function filterComponents(mesh, minFraction = 0.002, minTriangles = 32) {
  const { positions, colors, indices } = mesh;
  const vcount = positions.length / 3;
  const triCount = indices.length / 3;
  if (triCount === 0) return mesh;

  const parent = new Int32Array(vcount);
  for (let i = 0; i < vcount; i++) parent[i] = i;
  const find = (a) => {
    let r = a;
    while (parent[r] !== r) r = parent[r];
    while (parent[a] !== r) { const p = parent[a]; parent[a] = r; a = p; }
    return r;
  };
  const union = (a, b) => {
    const ra = find(a), rb = find(b);
    if (ra !== rb) parent[rb] = ra;
  };
  for (let i = 0; i < indices.length; i += 3) {
    union(indices[i], indices[i + 1]);
    union(indices[i + 1], indices[i + 2]);
  }
  const counts = new Uint32Array(vcount);
  for (let i = 0; i < indices.length; i += 3) counts[find(indices[i])]++;
  let maxCount = 0;
  for (let i = 0; i < vcount; i++) if (find(i) === i) maxCount = Math.max(maxCount, counts[i]);
  const threshold = Math.max(minTriangles, Math.floor(maxCount * minFraction));

  const kept = [];
  let keptTriangles = 0;
  for (let i = 0; i < indices.length; i += 3) {
    if (counts[find(indices[i])] < threshold) continue;
    kept.push(indices[i], indices[i + 1], indices[i + 2]);
    keptTriangles++;
  }
  if (keptTriangles === triCount) return mesh;
  if (!keptTriangles) return mesh;

  const remap = new Int32Array(vcount).fill(-1);
  const newPos = [];
  const newCol = [];
  const newIdx = new Uint32Array(kept.length);
  for (let k = 0; k < kept.length; k++) {
    const v = kept[k];
    if (remap[v] < 0) {
      remap[v] = newPos.length / 3;
      newPos.push(positions[v * 3], positions[v * 3 + 1], positions[v * 3 + 2]);
      newCol.push(colors[v * 3], colors[v * 3 + 1], colors[v * 3 + 2]);
    }
    newIdx[k] = remap[v];
  }
  return {
    positions: new Float32Array(newPos),
    colors: new Float32Array(newCol),
    indices: newIdx,
  };
}
