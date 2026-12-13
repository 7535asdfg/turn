/*
 * IMLS-Splatting 稠密重建（纯 JS 版）
 *
 * 参考论文：IMLS-Splatting: Efficient Mesh Reconstruction from Multi-view
 * Images via Point Representation (ACM TOG 2025)。
 *
 * 浏览器端的实现映射：
 *   1. 多视角平面扫描深度图 → 带法向/颜色的稠密点云（对应论文的 3DGS 初始化）
 *   2. splatting-based IMLS：把每个点的带符号平面距离、颜色“泼溅”到
 *      影响半径内的网格顶点，得到连续 SDF 与纹理场（Eq.1 / Eq.2）
 *   3. background SDF：未覆盖区域填入正距离，把开放表面闭合为水密表面
 *   4. Marching Tetrahedra 提取网格，顶点颜色来自纹理场
 *   5. coarse-to-fine：在已提取表面上重采样点云并提升网格分辨率，
 *      可选多视图光度/census 一致性沿法向精化点位置
 *
 * 与论文的差异：论文使用可微光栅化 + MLP 着色做端到端梯度优化；
 * 纯 JS 版改为“splat → 网格 → 重采样 → 多视图一致性精化”的迭代近似，
 * 无需 CUDA / WebGPU，可直接在浏览器和 Node 中运行。
 */

import { sampleRGBNearest } from './image.js';
import { percentile, jacobiEigen } from './mathx.js';
import { popcount32 } from './orb.js';
import {
  marchingTetrahedra, taubinSmooth, computeNormals, smoothNormals, filterComponents,
} from './meshing.js?v=20261212d';

export const IMLS_QUALITY = {
  fast: {
    grid: 128, rounds: 2, step: 16, radius: 1.15, refine: false,
    taubin: 1, maxPoints: 140000, visMin: 1, compFrac: 0.02,
  },
  standard: {
    grid: 128, rounds: 2, step: 24, radius: 1.15, refine: true,
    taubin: 2, maxPoints: 220000, visMin: 1, compFrac: 0.02,
  },
  high: {
    grid: 160, rounds: 2, step: 24, radius: 1.15, refine: true,
    taubin: 2, maxPoints: 300000, visMin: 1, compFrac: 0.02,
  },
};

const BACKGROUND_RADIUS = 1.0;
const SPLAT_CUTOFF = 1e-4;
const MIN_WEIGHT = 1e-3;

// 深度图经过左右一致性检查后较稀疏，投影点落在空洞时允许在 5x5 邻域内找有效深度，
// 避免把真实表面误判为不可见而只保留“半张皮”。
function depthVisibleNear(map, u, v, dz, voxel) {
  const ui = Math.round(u), vi = Math.round(v);
  for (let dy = -2; dy <= 2; dy++) {
    const y = vi + dy;
    if (y < 0 || y >= map.h) continue;
    for (let dx = -2; dx <= 2; dx++) {
      const x = ui + dx;
      if (x < 0 || x >= map.w) continue;
      const d = map.depth[y * map.w + x];
      if (d > 0 && dz <= d * 1.06 + voxel * 1.5) return true;
    }
  }
  return false;
}

function cameraCenter(cam) {
  const R = cam.R, t = cam.t;
  return [
    -(R[0] * t[0] + R[3] * t[1] + R[6] * t[2]),
    -(R[1] * t[0] + R[4] * t[1] + R[7] * t[2]),
    -(R[2] * t[0] + R[5] * t[1] + R[8] * t[2]),
  ];
}

function backproject(cam, x, y, z) {
  const xc = ((x - cam.cx) / cam.fx) * z;
  const yc = ((y - cam.cy) / cam.fy) * z;
  const dx = xc - cam.t[0];
  const dy = yc - cam.t[1];
  const dz = z - cam.t[2];
  const R = cam.R;
  return [
    R[0] * dx + R[3] * dy + R[6] * dz,
    R[1] * dx + R[4] * dy + R[7] * dz,
    R[2] * dx + R[5] * dy + R[8] * dz,
  ];
}

function depthNormal(map, x, y, z) {
  const { w, h, depth, cam } = map;
  const margin = 2;
  if (x < margin || y < margin || x >= w - margin || y >= h - margin) return null;

  const idx = y * w + x;
  const zL = depth[idx - 1], zR = depth[idx + 1];
  const zU = depth[idx - w], zD = depth[idx + w];
  const validL = zL > 0 && Math.abs(zL - z) / z < 0.08;
  const validR = zR > 0 && Math.abs(zR - z) / z < 0.08;
  const validU = zU > 0 && Math.abs(zU - z) / z < 0.08;
  const validD = zD > 0 && Math.abs(zD - z) / z < 0.08;

  const xc = ((x - cam.cx) / cam.fx) * z;
  const yc = ((y - cam.cy) / cam.fy) * z;

  let ux, uy, uz, vx, vy, vz;
  if (validL && validR) {
    const a = backprojectCam(cam, x - 1, y, zL);
    const b = backprojectCam(cam, x + 1, y, zR);
    ux = b[0] - a[0]; uy = b[1] - a[1]; uz = b[2] - a[2];
  } else if (validR) {
    const b = backprojectCam(cam, x + 1, y, zR);
    ux = b[0] - xc; uy = b[1] - yc; uz = b[2] - z;
  } else if (validL) {
    const a = backprojectCam(cam, x - 1, y, zL);
    ux = xc - a[0]; uy = yc - a[1]; uz = z - a[2];
  } else {
    return null;
  }

  if (validU && validD) {
    const a = backprojectCam(cam, x, y - 1, zU);
    const b = backprojectCam(cam, x, y + 1, zD);
    vx = b[0] - a[0]; vy = b[1] - a[1]; vz = b[2] - a[2];
  } else if (validD) {
    const b = backprojectCam(cam, x, y + 1, zD);
    vx = b[0] - xc; vy = b[1] - yc; vz = b[2] - z;
  } else if (validU) {
    const a = backprojectCam(cam, x, y - 1, zU);
    vx = xc - a[0]; vy = yc - a[1]; vz = z - a[2];
  } else {
    return null;
  }

  let nx = uy * vz - uz * vy;
  let ny = uz * vx - ux * vz;
  let nz = ux * vy - uy * vx;
  const len = Math.hypot(nx, ny, nz);
  if (!(len > 1e-12)) return null;
  nx /= len; ny /= len; nz /= len;

  // 法向朝向相机（相机空间原点）
  if (nx * xc + ny * yc + nz * z > 0) {
    nx = -nx; ny = -ny; nz = -nz;
  }

  const R = cam.R;
  return [
    R[0] * nx + R[3] * ny + R[6] * nz,
    R[1] * nx + R[4] * ny + R[7] * nz,
    R[2] * nx + R[5] * ny + R[8] * nz,
  ];
}

function backprojectCam(cam, x, y, z) {
  return [
    ((x - cam.cx) / cam.fx) * z,
    ((y - cam.cy) / cam.fy) * z,
    z,
  ];
}

function robustBounds(points) {
  const xs = [], ys = [], zs = [];
  const step = Math.max(1, Math.floor(points.length / 120000));
  for (let i = 0; i < points.length; i += step) {
    xs.push(points[i][0]); ys.push(points[i][1]); zs.push(points[i][2]);
  }
  if (!xs.length) return null;
  const lo = [percentile(xs, 0.005), percentile(ys, 0.005), percentile(zs, 0.005)];
  const hi = [percentile(xs, 0.995), percentile(ys, 0.995), percentile(zs, 0.995)];
  const ext = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
  const maxExt = Math.max(...ext) || 1;
  const minExt = maxExt * 0.06;
  for (let a = 0; a < 3; a++) {
    if (ext[a] < minExt) {
      const c = (lo[a] + hi[a]) * 0.5;
      lo[a] = c - minExt / 2;
      hi[a] = c + minExt / 2;
    }
  }
  for (let a = 0; a < 3; a++) {
    const pad = Math.max((hi[a] - lo[a]) * 0.1, maxExt * 0.06);
    lo[a] -= pad;
    hi[a] += pad;
  }
  return { lo, hi };
}

/**
 * 从深度图生成带法向/颜色的点云，并按体素降采样（对应论文的 3DGS 点初始化）。
 */
function filterRawPoints(raw, radius, minViews = 2) {
  if (raw.length < 64) return raw;
  const cell = radius;
  const buckets = new Map();
  const keyOf = (ix, iy, iz) => `${ix},${iy},${iz}`;
  for (let i = 0; i < raw.length; i++) {
    const p = raw[i].p;
    const key = keyOf(Math.floor(p[0] / cell), Math.floor(p[1] / cell), Math.floor(p[2] / cell));
    let list = buckets.get(key);
    if (!list) { list = []; buckets.set(key, list); }
    list.push(i);
  }
  const r2 = radius * radius;
  const out = [];
  for (let i = 0; i < raw.length; i++) {
    const p = raw[i].p;
    const ix = Math.floor(p[0] / cell);
    const iy = Math.floor(p[1] / cell);
    const iz = Math.floor(p[2] / cell);
    let views = 0;
    const seen = new Set();
    for (let dx = -1; dx <= 1 && views < minViews; dx++) {
      for (let dy = -1; dy <= 1 && views < minViews; dy++) {
        for (let dz = -1; dz <= 1 && views < minViews; dz++) {
          const list = buckets.get(keyOf(ix + dx, iy + dy, iz + dz));
          if (!list) continue;
          for (const j of list) {
            if (j === i) continue;
            const q = raw[j].p;
            const ddx = q[0] - p[0], ddy = q[1] - p[1], ddz = q[2] - p[2];
            if (ddx * ddx + ddy * ddy + ddz * ddz > r2) continue;
            if (raw[j].vi !== raw[i].vi) {
              seen.add(raw[j].vi);
              views = seen.size;
              if (views >= minViews) break;
            }
          }
          if (views >= minViews) break;
        }
        if (views >= minViews) break;
      }
    }
    if (views >= minViews) out.push(raw[i]);
  }
  return out;
}

function buildPointCloud(maps, works, cfg, emit, check) {
  let raw = [];
  for (let vi = 0; vi < maps.length; vi++) {
    const map = maps[vi];
    const { w, h, depth, cam } = map;
    const work = works[map.refIdx];
    if (!work) continue;
    const rgba = work.rgba;
    const cost = map.cost;
    const conf = map.confidence;
    const viewCenter = cameraCenter(cam);
    for (let y = 2; y < h - 2; y++) {
      for (let x = 2; x < w - 2; x++) {
        const idx = y * w + x;
        const z = depth[idx];
        if (!(z > 0)) continue;
        const n = depthNormal(map, x, y, z) || [0, 0, 0];
        const p = backproject(cam, x, y, z);
        const col = sampleRGBNearest(rgba, w, h, x, y);
        if (!col) continue;
        const c = cost ? cost[idx] : 0;
        const cf = conf ? conf[idx] : 0;
        const wgt = Math.max(0.05, Math.min(1.2, 1.1 - c * 1.4)) *
          (1 + Math.min(0.5, cf * 5));
        raw.push({ p, n, c: col, w: wgt, v: viewCenter, vi });
      }
    }
  }
  if (!raw.length) return null;
  emit('imls', `点云初始化 · ${raw.length.toLocaleString()} 个深度点`, 0.02);

  const positions = raw.map((q) => q.p);
  const bounds = robustBounds(positions);
  const ext = [
    bounds.hi[0] - bounds.lo[0],
    bounds.hi[1] - bounds.lo[1],
    bounds.hi[2] - bounds.lo[2],
  ];
  const maxExt = Math.max(...ext);
  const baseVoxel = maxExt / Math.max(16, cfg.grid - 1);

  const multiView = filterRawPoints(raw, baseVoxel * 2.0, 2);
  if (multiView.length >= 128) {
    emit('imls', `多视图一致性过滤 · ${raw.length.toLocaleString()} → ${multiView.length.toLocaleString()} 个点`, 0.03);
    raw = multiView;
  }

  let cell = baseVoxel * 0.5;
  let cloud = null;
  for (let attempt = 0; attempt < 5; attempt++) {
    cloud = voxelDownsample(raw, bounds, cell, 4096);
    if (cloud.count <= cfg.maxPoints) break;
    cell *= 1.35;
  }
  emit('imls', `点云法向重估（PCA）· ${cloud.count.toLocaleString()} 个点`, 0.04);
  cloud.normals = estimateNormalsPCA(cloud, baseVoxel * 2.5, check);
  return { cloud, bounds };
}

function voxelDownsample(raw, bounds, cell, stride) {
  const map = new Map();
  const lo = bounds.lo;
  for (const q of raw) {
    const ix = Math.floor((q.p[0] - lo[0]) / cell);
    const iy = Math.floor((q.p[1] - lo[1]) / cell);
    const iz = Math.floor((q.p[2] - lo[2]) / cell);
    if (ix < 0 || iy < 0 || iz < 0 || ix >= stride || iy >= stride || iz >= stride) continue;
    const key = (ix * stride + iy) * stride + iz;
    let acc = map.get(key);
    if (!acc) {
      acc = {
        px: 0, py: 0, pz: 0, nx: 0, ny: 0, nz: 0,
        vx: 0, vy: 0, vz: 0,
        cr: 0, cg: 0, cb: 0, w: 0,
      };
      map.set(key, acc);
    }
    const w = q.w;
    acc.px += q.p[0] * w; acc.py += q.p[1] * w; acc.pz += q.p[2] * w;
    acc.nx += q.n[0] * w; acc.ny += q.n[1] * w; acc.nz += q.n[2] * w;
    acc.vx += q.v[0] * w; acc.vy += q.v[1] * w; acc.vz += q.v[2] * w;
    acc.cr += q.c[0] * w; acc.cg += q.c[1] * w; acc.cb += q.c[2] * w;
    acc.w += w;
  }

  const positions = new Float32Array(map.size * 3);
  const normals = new Float32Array(map.size * 3);
  const views = new Float32Array(map.size * 3);
  const colors = new Float32Array(map.size * 3);
  let count = 0;
  for (const acc of map.values()) {
    if (!(acc.w > 1e-6)) continue;
    const inv = 1 / acc.w;
    let nx = acc.nx * inv, ny = acc.ny * inv, nz = acc.nz * inv;
    const len = Math.hypot(nx, ny, nz) || 1;
    nx /= len; ny /= len; nz /= len;
    const o = count * 3;
    positions[o] = acc.px * inv;
    positions[o + 1] = acc.py * inv;
    positions[o + 2] = acc.pz * inv;
    normals[o] = nx; normals[o + 1] = ny; normals[o + 2] = nz;
    views[o] = acc.vx * inv; views[o + 1] = acc.vy * inv; views[o + 2] = acc.vz * inv;
    colors[o] = acc.cr * inv; colors[o + 1] = acc.cg * inv; colors[o + 2] = acc.cb * inv;
    count++;
  }
  return {
    count,
    positions: positions.subarray(0, count * 3),
    normals: normals.subarray(0, count * 3),
    views: views.subarray(0, count * 3),
    colors: colors.subarray(0, count * 3),
  };
}

/**
 * 深度图逐像素差分法向对深度量化噪声非常敏感（实测 2px 差分可带来 ~30° 误差）。
 * 这里用点云局部邻域 PCA 重新估算法向，邻域半径取 2.5~3 个体素，
 * 可把噪声平均掉；法向朝向用深度法向的平均观察方向校正。
 */
function estimateNormalsPCA(cloud, radius, check) {
  const n = cloud.count;
  const pos = cloud.positions;
  if (n < 8) return cloud.normals;
  const cell = radius;
  const buckets = new Map();
  const keyOf = (ix, iy, iz) => `${ix},${iy},${iz}`;
  for (let i = 0; i < n; i++) {
    const ix = Math.floor(pos[i * 3] / cell);
    const iy = Math.floor(pos[i * 3 + 1] / cell);
    const iz = Math.floor(pos[i * 3 + 2] / cell);
    const key = keyOf(ix, iy, iz);
    let list = buckets.get(key);
    if (!list) { list = []; buckets.set(key, list); }
    list.push(i);
  }

  const out = new Float32Array(n * 3);
  const r2 = radius * radius;
  const src = cloud.normals;
  const view = cloud.views;
  for (let i = 0; i < n; i++) {
    if ((i & 2047) === 0) check();
    const px = pos[i * 3], py = pos[i * 3 + 1], pz = pos[i * 3 + 2];
    const ix = Math.floor(px / cell);
    const iy = Math.floor(py / cell);
    const iz = Math.floor(pz / cell);
    let cnt = 0, sx = 0, sy = 0, sz = 0;
    for (let dx = -1; dx <= 1; dx++) {
      for (let dy = -1; dy <= 1; dy++) {
        for (let dz = -1; dz <= 1; dz++) {
          const list = buckets.get(keyOf(ix + dx, iy + dy, iz + dz));
          if (!list) continue;
          for (const j of list) {
            const qx = pos[j * 3] - px, qy = pos[j * 3 + 1] - py, qz = pos[j * 3 + 2] - pz;
            if (qx * qx + qy * qy + qz * qz > r2) continue;
            sx += qx; sy += qy; sz += qz; cnt++;
          }
        }
      }
    }
    let nx = src[i * 3], ny = src[i * 3 + 1], nz = src[i * 3 + 2];
    if (cnt >= 8) {
      const mx = sx / cnt, my = sy / cnt, mz = sz / cnt;
      let xx = 0, xy = 0, xz = 0, yy = 0, yz = 0, zz = 0;
      for (let dx = -1; dx <= 1; dx++) {
        for (let dy = -1; dy <= 1; dy++) {
          for (let dz = -1; dz <= 1; dz++) {
            const list = buckets.get(keyOf(ix + dx, iy + dy, iz + dz));
            if (!list) continue;
            for (const j of list) {
              const qx = pos[j * 3] - px, qy = pos[j * 3 + 1] - py, qz = pos[j * 3 + 2] - pz;
              if (qx * qx + qy * qy + qz * qz > r2) continue;
              const ax = qx - mx, ay = qy - my, az = qz - mz;
              xx += ax * ax; xy += ax * ay; xz += ax * az;
              yy += ay * ay; yz += ay * az; zz += az * az;
            }
          }
        }
      }
      const cov = new Float64Array([xx, xy, xz, xy, yy, yz, xz, yz, zz]);
      const { values, vectors } = jacobiEigen(cov, 3);
      let k = 0;
      for (let e = 1; e < 3; e++) if (values[e] < values[k]) k = e;
      nx = vectors[k]; ny = vectors[3 + k]; nz = vectors[6 + k];
    }
    const nl = Math.hypot(nx, ny, nz) || 1;
    nx /= nl; ny /= nl; nz /= nl;
    let ox = view ? view[i * 3] - px : src[i * 3];
    let oy = view ? view[i * 3 + 1] - py : src[i * 3 + 1];
    let oz = view ? view[i * 3 + 2] - pz : src[i * 3 + 2];
    if (nx * ox + ny * oy + nz * oz < 0) { nx = -nx; ny = -ny; nz = -nz; }
    out[i * 3] = nx; out[i * 3 + 1] = ny; out[i * 3 + 2] = nz;
  }
  return out;
}

/**
 * Splatting-based IMLS：点云 → SDF / 颜色（纹理）网格。
 * Eq.1: F(q) = Σθ·⟨q-p,n⟩ / Σθ ; Eq.2: C(q) = Σθ·c / Σθ
 */
function splatIMLS(cloud, bounds, gridRes, radiusScale, emit, yieldFn, check) {
  const ext = [
    bounds.hi[0] - bounds.lo[0],
    bounds.hi[1] - bounds.lo[1],
    bounds.hi[2] - bounds.lo[2],
  ];
  const maxExt = Math.max(...ext);
  let voxel = maxExt / Math.max(8, gridRes - 1);
  let dims = ext.map((e) => Math.max(4, Math.ceil(e / voxel) + 1));
  while (dims[0] * dims[1] * dims[2] > 5_000_000) {
    voxel *= 1.05;
    dims = ext.map((e) => Math.max(4, Math.ceil(e / voxel) + 1));
  }
  const [nx, ny, nz] = dims;
  const nxny = nx * ny;
  const total = nx * ny * nz;
  const origin = [bounds.lo[0], bounds.lo[1], bounds.lo[2]];

  const wsum = new Float32Array(total);
  const sdfNum = new Float32Array(total);
  const cr = new Float32Array(total);
  const cg = new Float32Array(total);
  const cb = new Float32Array(total);
  const hits = new Uint16Array(total);

  const r = voxel * radiusScale;
  const invR2 = 1 / (r * r);
  const support = 2 * r;
  const p = cloud.positions, n = cloud.normals, c = cloud.colors;
  const count = cloud.count;

  for (let pi = 0; pi < count; pi++) {
    if ((pi & 4095) === 0) {
      check();
      emit('imls', `IMLS splatting ${Math.round((pi / count) * 100)}%`, 0.1 + 0.35 * (pi / count));
    }
    const o = pi * 3;
    const px = p[o], py = p[o + 1], pz = p[o + 2];
    const nx0 = n[o], ny0 = n[o + 1], nz0 = n[o + 2];
    const pr = c[o], pg = c[o + 1], pb = c[o + 2];

    const i0 = Math.max(0, Math.floor((px - support - origin[0]) / voxel));
    const i1 = Math.min(nx - 1, Math.ceil((px + support - origin[0]) / voxel));
    const j0 = Math.max(0, Math.floor((py - support - origin[1]) / voxel));
    const j1 = Math.min(ny - 1, Math.ceil((py + support - origin[1]) / voxel));
    const k0 = Math.max(0, Math.floor((pz - support - origin[2]) / voxel));
    const k1 = Math.min(nz - 1, Math.ceil((pz + support - origin[2]) / voxel));

    for (let k = k0; k <= k1; k++) {
      const qz = origin[2] + k * voxel;
      const dz = qz - pz;
      const dz2 = dz * dz;
      const baseK = k * nxny;
      for (let j = j0; j <= j1; j++) {
        const qy = origin[1] + j * voxel;
        const dy = qy - py;
        const dyz2 = dz2 + dy * dy;
        if (dyz2 > support * support) continue;
        const baseJ = baseK + j * nx;
        for (let i = i0; i <= i1; i++) {
          const qx = origin[0] + i * voxel;
          const dx = qx - px;
          const d2 = dyz2 + dx * dx;
          if (d2 > support * support) continue;
          const theta = Math.exp(-d2 * invR2);
          if (theta < SPLAT_CUTOFF) continue;
          const idx = baseJ + i;
          const proj = dx * nx0 + dy * ny0 + dz * nz0;
          wsum[idx] += theta;
          sdfNum[idx] += theta * proj;
          cr[idx] += theta * pr;
          cg[idx] += theta * pg;
          cb[idx] += theta * pb;
          if (hits[idx] < 65535) hits[idx]++;
        }
      }
    }
  }

  check();
  const known = new Uint8Array(total);
  const tsdf = new Float32Array(total);
  const bg = voxel * BACKGROUND_RADIUS;
  for (let idx = 0; idx < total; idx++) {
    const w = wsum[idx];
    if (w > MIN_WEIGHT && hits[idx] >= 2) {
      known[idx] = 1;
      const inv = 1 / w;
      let v = sdfNum[idx] * inv;
      const lim = voxel * 4;
      if (v > lim) v = lim; else if (v < -lim) v = -lim;
      tsdf[idx] = v;
      cr[idx] *= inv / 255;
      cg[idx] *= inv / 255;
      cb[idx] *= inv / 255;
    } else {
      tsdf[idx] = bg;
    }
  }

  // 把已覆盖顶点的颜色向外传播 2 层，供 background SDF 的表面插值使用
  const addList = [];
  for (let pass = 0; pass < 2; pass++) {
    addList.length = 0;
    for (let k = 1; k < nz - 1; k++) {
      for (let j = 1; j < ny - 1; j++) {
        const base = k * nxny + j * nx;
        for (let i = 1; i < nx - 1; i++) {
          const idx = base + i;
          if (known[idx]) continue;
          let cnt = 0, sr = 0, sg = 0, sb = 0;
          const nbrs = [idx + 1, idx - 1, idx + nx, idx - nx, idx + nxny, idx - nxny];
          for (const q of nbrs) {
            if (!known[q]) continue;
            cnt++; sr += cr[q]; sg += cg[q]; sb += cb[q];
          }
          if (cnt < 2) continue;
          addList.push(idx, sr / cnt, sg / cnt, sb / cnt);
        }
      }
    }
    if (!addList.length) break;
    for (let a = 0; a < addList.length; a += 4) {
      const idx = addList[a];
      cr[idx] = addList[a + 1];
      cg[idx] = addList[a + 2];
      cb[idx] = addList[a + 3];
      known[idx] = 2;
    }
  }
  // 其余未覆盖顶点使用中性色（只会出现在远离表面的背景体素）
  const r255 = new Float32Array(total);
  const g255 = new Float32Array(total);
  const b255 = new Float32Array(total);
  for (let idx = 0; idx < total; idx++) {
    if (known[idx]) {
      r255[idx] = cr[idx] * 255;
      g255[idx] = cg[idx] * 255;
      b255[idx] = cb[idx] * 255;
    } else {
      r255[idx] = 210; g255[idx] = 214; b255[idx] = 224;
    }
  }

  return {
    tsdf,
    weight: known,
    color: [r255, g255, b255],
    dims,
    origin,
    voxel,
    bounds,
    background: bg,
  };
}

function extractMesh(volume, emit, yieldFn, check) {
  const raw = marchingTetrahedra(volume, emit, yieldFn, check, {
    background: volume.background,
  });
  if (raw.indices.length < 30) return raw;
  const filtered = filterComponents(raw, 0.004, 40);
  return filtered;
}

/**
 * 在当前网格表面重采样点云：只保留从训练视图可见的三角形，
 * 用三角形重心作为新点，颜色/法向取顶点平均（论文 Sec.3.6）。
 */
function resampleFromMesh(mesh, maps, works, nextVoxel, maxPoints, emit, check) {
  const { positions, colors, indices } = mesh;
  const vnormals = computeNormals(positions, indices);
  const triCount = indices.length / 3;
  const mapViews = maps.map((map) => {
    const work = works[map.refIdx];
    return { map, work };
  }).filter((v) => v.work);

  const allPos = [];
  const allNrm = [];
  const allCol = [];
  const step = Math.max(1, Math.ceil(triCount / maxPoints));

  for (let t = 0; t < triCount; t += step) {
    if ((t & 8191) === 0) {
      check();
      emit('imls', `表面重采样 ${Math.round((t / triCount) * 100)}%`, 0.6 + 0.08 * (t / triCount));
    }
    const a = indices[t * 3], b = indices[t * 3 + 1], c = indices[t * 3 + 2];
    const ax = positions[a * 3], ay = positions[a * 3 + 1], az = positions[a * 3 + 2];
    const bx = positions[b * 3], by = positions[b * 3 + 1], bz = positions[b * 3 + 2];
    const cx = positions[c * 3], cy = positions[c * 3 + 1], cz = positions[c * 3 + 2];
    const px = (ax + bx + cx) / 3, py = (ay + by + cy) / 3, pz = (az + bz + cz) / 3;

    let nx = vnormals[a * 3] + vnormals[b * 3] + vnormals[c * 3];
    let ny = vnormals[a * 3 + 1] + vnormals[b * 3 + 1] + vnormals[c * 3 + 1];
    let nz = vnormals[a * 3 + 2] + vnormals[b * 3 + 2] + vnormals[c * 3 + 2];
    let nl = Math.hypot(nx, ny, nz);
    if (nl < 1e-6) {
      const ux = bx - ax, uy = by - ay, uz = bz - az;
      const vx = cx - ax, vy = cy - ay, vz = cz - az;
      nx = uy * vz - uz * vy; ny = uz * vx - ux * vz; nz = ux * vy - uy * vx;
      nl = Math.hypot(nx, ny, nz) || 1;
    }
    nx /= nl; ny /= nl; nz /= nl;

    let visible = false;
    for (const { map, work } of mapViews) {
      const cam = map.cam;
      const dx = cam.R[0] * px + cam.R[1] * py + cam.R[2] * pz + cam.t[0];
      const dy = cam.R[3] * px + cam.R[4] * py + cam.R[5] * pz + cam.t[1];
      const dz = cam.R[6] * px + cam.R[7] * py + cam.R[8] * pz + cam.t[2];
      if (dz <= 1e-9) continue;
      const u = cam.fx * (dx / dz) + cam.cx;
      const v = cam.fy * (dy / dz) + cam.cy;
      if (u < 2 || v < 2 || u >= map.w - 2 || v >= map.h - 2) continue;

      const ctr = cameraCenter(cam);
      const vx = ctr[0] - px, vy = ctr[1] - py, vz = ctr[2] - pz;
      const vl = Math.hypot(vx, vy, vz) || 1;
      if ((nx * vx + ny * vy + nz * vz) / vl < 0.02) continue;

      if (depthVisibleNear(map, u, v, dz, nextVoxel)) visible = true;
      if (visible) break;
    }
    if (!visible) continue;

    allPos.push(px, py, pz);
    allNrm.push(nx, ny, nz);
    allCol.push(
      (colors[a * 3] + colors[b * 3] + colors[c * 3]) / 3,
      (colors[a * 3 + 1] + colors[b * 3 + 1] + colors[c * 3 + 1]) / 3,
      (colors[a * 3 + 2] + colors[b * 3 + 2] + colors[c * 3 + 2]) / 3,
    );
  }

  if (allPos.length < 300) {
    // 可见性判断过于严格时退化为全部三角形
    for (let t = 0; t < triCount; t += step) {
      const a = indices[t * 3], b = indices[t * 3 + 1], c = indices[t * 3 + 2];
      allPos.push(
        (positions[a * 3] + positions[b * 3] + positions[c * 3]) / 3,
        (positions[a * 3 + 1] + positions[b * 3 + 1] + positions[c * 3 + 1]) / 3,
        (positions[a * 3 + 2] + positions[b * 3 + 2] + positions[c * 3 + 2]) / 3,
      );
      allNrm.push(
        vnormals[a * 3] + vnormals[b * 3] + vnormals[c * 3],
        vnormals[a * 3 + 1] + vnormals[b * 3 + 1] + vnormals[c * 3 + 1],
        vnormals[a * 3 + 2] + vnormals[b * 3 + 2] + vnormals[c * 3 + 2],
      );
      allCol.push(
        (colors[a * 3] + colors[b * 3] + colors[c * 3]) / 3,
        (colors[a * 3 + 1] + colors[b * 3 + 1] + colors[c * 3 + 1]) / 3,
        (colors[a * 3 + 2] + colors[b * 3 + 2] + colors[c * 3 + 2]) / 3,
      );
    }
  }

  const n = allPos.length / 3;
  const cloud = {
    count: n,
    positions: new Float32Array(allPos),
    normals: new Float32Array(allNrm),
    colors: new Float32Array(allCol),
  };
  for (let i = 0; i < cloud.normals.length; i += 3) {
    const l = Math.hypot(cloud.normals[i], cloud.normals[i + 1], cloud.normals[i + 2]) || 1;
    cloud.normals[i] /= l;
    cloud.normals[i + 1] /= l;
    cloud.normals[i + 2] /= l;
  }
  // 网格顶点色是 0..1；点云颜色统一为 0..255，供下一轮 splat 使用
  for (let i = 0; i < cloud.colors.length; i++) cloud.colors[i] *= 255;
  return cloud;
}

/**
 * 多视图一致性精化：沿法向 ±0.75 体素搜索，使 Census 描述子的
 * 跨视图 Hamming 距离最小。对应论文用可微渲染损失优化点位置的思想。
 */
function refinePointCloud(cloud, maps, works, voxel, emit, check) {
  const views = maps.map((map) => ({
    map,
    work: works[map.refIdx],
  })).filter((v) => v.work);
  if (views.length < 2) return cloud;

  const { positions, normals } = cloud;
  const count = cloud.count;
  const offsets = [-0.75, -0.375, 0, 0.375, 0.75];
  const censusVals = new Array(offsets.length);
  const costs = new Float64Array(offsets.length);
  for (let i = 0; i < censusVals.length; i++) censusVals[i] = [];

  for (let pi = 0; pi < count; pi++) {
    if ((pi & 2047) === 0) {
      check();
      emit('imls', `多视图一致性精化 ${Math.round((pi / count) * 100)}%`, 0.7 + 0.1 * (pi / count));
    }
    const o = pi * 3;
    const px = positions[o], py = positions[o + 1], pz = positions[o + 2];
    const nx = normals[o], ny = normals[o + 1], nz = normals[o + 2];

    let bestCost = Infinity, bestOff = 0;
    let zeroCost = Infinity;
    costs.fill(Infinity);
    for (let oi = 0; oi < offsets.length; oi++) {
      const list = censusVals[oi];
      list.length = 0;
      const off = offsets[oi] * voxel;
      const qx = px + nx * off, qy = py + ny * off, qz = pz + nz * off;
      for (const { map, work } of views) {
        const cam = map.cam;
        const dx = cam.R[0] * qx + cam.R[1] * qy + cam.R[2] * qz + cam.t[0];
        const dy = cam.R[3] * qx + cam.R[4] * qy + cam.R[5] * qz + cam.t[1];
        const dz = cam.R[6] * qx + cam.R[7] * qy + cam.R[8] * qz + cam.t[2];
        if (dz <= 1e-9) continue;
        const u = cam.fx * (dx / dz) + cam.cx;
        const v = cam.fy * (dy / dz) + cam.cy;
        if (u < 3 || v < 3 || u >= map.w - 3 || v >= map.h - 3) continue;
        const d = map.depth[Math.round(v) * map.w + Math.round(u)];
        if (!(d > 0) || Math.abs(dz - d) / d > 0.15) continue;
        const ctr = cameraCenter(cam);
        const vx = ctr[0] - qx, vy = ctr[1] - qy, vz = ctr[2] - qz;
        const vl = Math.hypot(vx, vy, vz) || 1;
        if ((nx * vx + ny * vy + nz * vz) / vl < 0.02) continue;
        const cval = work.census[Math.round(v) * work.w + Math.round(u)];
        if (cval) list.push(cval);
        if (list.length >= 6) break;
      }
      if (list.length < 2) continue;
      let cost = 0, pairs = 0;
      for (let a = 0; a < list.length; a++) {
        for (let b = a + 1; b < list.length; b++) {
          cost += popcount32(list[a] ^ list[b]);
          pairs++;
        }
      }
      costs[oi] = cost;
      if (oi === 2) zeroCost = cost;
      if (cost < bestCost) { bestCost = cost; bestOff = oi; }
    }

    if (bestOff !== 2 && Number.isFinite(zeroCost) && bestCost + 0.35 < zeroCost) {
      let off = offsets[bestOff];
      if (bestOff > 0 && bestOff < offsets.length - 1 &&
          Number.isFinite(costs[bestOff - 1]) && Number.isFinite(costs[bestOff + 1])) {
        // 邻域抛物线拟合，得到亚体素偏移
        const vPrev = costs[bestOff - 1];
        const vNext = costs[bestOff + 1];
        const denom = vPrev - 2 * bestCost + vNext;
        if (Math.abs(denom) > 1e-9) {
          const delta = 0.5 * (vPrev - vNext) / denom;
          if (Number.isFinite(delta)) off += delta * (offsets[1] - offsets[0]);
        }
      }
      const delta = off * voxel;
      positions[o] += nx * delta;
      positions[o + 1] += ny * delta;
      positions[o + 2] += nz * delta;
    }
  }
  return cloud;
}

/**
 * 去掉任何训练视图都看不到的面片（主要是 background SDF 的闭合面、
 * 遮挡区域与离群碎面），对应论文的 visible mesh 处理。
 */
function pruneUnsupportedFaces(mesh, cloud, voxel, emit, check) {
  const { positions, colors, indices } = mesh;
  const points = cloud && cloud.positions;
  const pointCount = cloud ? cloud.count : 0;
  if (!points || pointCount < 32 || indices.length < 30) return mesh;
  const radius = voxel * 1.25;
  const cell = radius;
  const buckets = new Map();
  const keyOf = (ix, iy, iz) => `${ix},${iy},${iz}`;
  for (let i = 0; i < pointCount; i++) {
    const key = keyOf(
      Math.floor(points[i * 3] / cell),
      Math.floor(points[i * 3 + 1] / cell),
      Math.floor(points[i * 3 + 2] / cell),
    );
    let list = buckets.get(key);
    if (!list) { list = []; buckets.set(key, list); }
    list.push(i);
  }
  const triCount = indices.length / 3;
  const r2 = radius * radius;
  const keep = new Uint8Array(triCount);
  let kept = 0;
  for (let t = 0; t < triCount; t++) {
    if ((t & 8191) === 0) {
      check();
      emit('imls', `点云支撑过滤 ${Math.round((t / triCount) * 100)}%`, 0.87);
    }
    const a = indices[t * 3], b = indices[t * 3 + 1], c = indices[t * 3 + 2];
    const px = (positions[a * 3] + positions[b * 3] + positions[c * 3]) / 3;
    const py = (positions[a * 3 + 1] + positions[b * 3 + 1] + positions[c * 3 + 1]) / 3;
    const pz = (positions[a * 3 + 2] + positions[b * 3 + 2] + positions[c * 3 + 2]) / 3;
    const ix = Math.floor(px / cell);
    const iy = Math.floor(py / cell);
    const iz = Math.floor(pz / cell);
    let supported = false;
    for (let dx = -1; dx <= 1 && !supported; dx++) {
      for (let dy = -1; dy <= 1 && !supported; dy++) {
        for (let dz = -1; dz <= 1 && !supported; dz++) {
          const list = buckets.get(keyOf(ix + dx, iy + dy, iz + dz));
          if (!list) continue;
          for (const pi of list) {
            const qx = points[pi * 3] - px, qy = points[pi * 3 + 1] - py, qz = points[pi * 3 + 2] - pz;
            if (qx * qx + qy * qy + qz * qz <= r2) { supported = true; break; }
          }
        }
      }
    }
    if (supported) { keep[t] = 1; kept++; }
  }
  if (kept < triCount * 0.1) return mesh;

  const remap = new Int32Array(positions.length / 3).fill(-1);
  const newPos = [], newCol = [];
  const newIdx = new Uint32Array(kept * 3);
  let w = 0;
  for (let t = 0; t < triCount; t++) {
    if (!keep[t]) continue;
    for (let k = 0; k < 3; k++) {
      const v = indices[t * 3 + k];
      if (remap[v] < 0) {
        remap[v] = newPos.length / 3;
        newPos.push(positions[v * 3], positions[v * 3 + 1], positions[v * 3 + 2]);
        newCol.push(colors[v * 3], colors[v * 3 + 1], colors[v * 3 + 2]);
      }
      newIdx[w++] = remap[v];
    }
  }
  return {
    positions: new Float32Array(newPos),
    colors: new Float32Array(newCol),
    indices: newIdx,
  };
}

function pruneInvisibleFaces(mesh, maps, works, voxel, minViews, emit, check) {
  const { positions, colors, indices } = mesh;
  const triCount = indices.length / 3;
  if (!triCount) return mesh;
  const vnormals = computeNormals(positions, indices);
  const views = maps.map((map) => ({
    map,
    work: works[map.refIdx],
  })).filter((v) => v.work);
  if (!views.length) return mesh;

  const keep = new Uint8Array(triCount);
  let kept = 0;
  for (let t = 0; t < triCount; t++) {
    if ((t & 8191) === 0) {
      check();
      emit('imls', `可见面过滤 ${Math.round((t / triCount) * 100)}%`, 0.86);
    }
    const a = indices[t * 3], b = indices[t * 3 + 1], c = indices[t * 3 + 2];
    const px = (positions[a * 3] + positions[b * 3] + positions[c * 3]) / 3;
    const py = (positions[a * 3 + 1] + positions[b * 3 + 1] + positions[c * 3 + 1]) / 3;
    const pz = (positions[a * 3 + 2] + positions[b * 3 + 2] + positions[c * 3 + 2]) / 3;
    let nx = vnormals[a * 3] + vnormals[b * 3] + vnormals[c * 3];
    let ny = vnormals[a * 3 + 1] + vnormals[b * 3 + 1] + vnormals[c * 3 + 1];
    let nz = vnormals[a * 3 + 2] + vnormals[b * 3 + 2] + vnormals[c * 3 + 2];
    const nl = Math.hypot(nx, ny, nz) || 1;
    nx /= nl; ny /= nl; nz /= nl;

    let visibleViews = 0;
    for (const { map } of views) {
      const cam = map.cam;
      const dx = cam.R[0] * px + cam.R[1] * py + cam.R[2] * pz + cam.t[0];
      const dy = cam.R[3] * px + cam.R[4] * py + cam.R[5] * pz + cam.t[1];
      const dz = cam.R[6] * px + cam.R[7] * py + cam.R[8] * pz + cam.t[2];
      if (dz <= 1e-9) continue;
      const u = cam.fx * (dx / dz) + cam.cx;
      const v = cam.fy * (dy / dz) + cam.cy;
      if (u < 2 || v < 2 || u >= map.w - 2 || v >= map.h - 2) continue;
      const ctr = cameraCenter(cam);
      const vx = ctr[0] - px, vy = ctr[1] - py, vz = ctr[2] - pz;
      const vl = Math.hypot(vx, vy, vz) || 1;
      if ((nx * vx + ny * vy + nz * vz) / vl < 0.0) continue;
      if (depthVisibleNear(map, u, v, dz, voxel)) {
        visibleViews++;
        if (visibleViews >= minViews) break;
      }
    }
    if (visibleViews >= minViews) {
      keep[t] = 1;
      kept++;
    }
  }
  if (kept < triCount * 0.1) {
    if (minViews > 1) return pruneInvisibleFaces(mesh, maps, works, voxel, minViews - 1, emit, check);
    return mesh;
  }

  const remap = new Int32Array(positions.length / 3).fill(-1);
  const newPos = [], newCol = [];
  const newIdx = new Uint32Array(kept * 3);
  let w = 0;
  for (let t = 0; t < triCount; t++) {
    if (!keep[t]) continue;
    for (let k = 0; k < 3; k++) {
      const v = indices[t * 3 + k];
      if (remap[v] < 0) {
        remap[v] = newPos.length / 3;
        newPos.push(positions[v * 3], positions[v * 3 + 1], positions[v * 3 + 2]);
        newCol.push(colors[v * 3], colors[v * 3 + 1], colors[v * 3 + 2]);
      }
      newIdx[w++] = remap[v];
    }
  }
  return {
    positions: new Float32Array(newPos),
    colors: new Float32Array(newCol),
    indices: newIdx,
  };
}

function meshFromCloud(cloud, bounds, gridRes, cfg, emit, yieldFn, check) {
  const volume = splatIMLS(cloud, bounds, gridRes, cfg.radius, emit, yieldFn, check);
  const mesh = extractMesh(volume, emit, yieldFn, check);
  return { mesh, volume };
}

/**
 * IMLS-Splatting 主入口。
 * @param {object} ctx { maps, cameras, works, cfg, quality }
 */
export async function reconstructIMLS(ctx) {
  const { maps, cameras, works, cfg, emit, yieldFn, check } = ctx;
  if (!maps || !maps.length) throw new Error('没有可用的深度图');
  if (!cameras || cameras.length < 2) throw new Error('稠密重建至少需要 2 个已定位相机');

  const imlsCfg = { ...IMLS_QUALITY.standard, ...(IMLS_QUALITY[cfg.quality] || {}) };
  if (cfg.imls) Object.assign(imlsCfg, cfg.imls);
  if (cfg.imlsGrid) imlsCfg.grid = cfg.imlsGrid;
  if (cfg.imlsRounds) imlsCfg.rounds = cfg.imlsRounds;
  if (cfg.imlsRefine != null) imlsCfg.refine = cfg.imlsRefine;

  const built = buildPointCloud(maps, works, imlsCfg, emit, check);
  if (!built || built.cloud.count < 20) {
    throw new Error('IMLS 点云初始化失败（有效深度点过少）');
  }
  const bounds = built.bounds;
  const supportCloud = built.cloud;
  let cloud = built.cloud;
  emit('imls', `点云初始化完成 · ${cloud.count.toLocaleString()} 个点`, 0.05);
  await yieldFn();

  const rounds = Math.max(1, imlsCfg.rounds);
  const step = imlsCfg.step;
  let mesh = null;
  let volume = null;

  for (let round = 0; round < rounds; round++) {
    check();
    const from = 0.1 + 0.45 * (round / rounds);
    const to = 0.1 + 0.45 * ((round + 1) / rounds);
    const subEmit = (stage, message, fraction) => {
      emit(stage, `第 ${round + 1}/${rounds} 轮 · ${message}`,
        from + (to - from) * Math.min(1, Math.max(0, fraction ?? 0)));
    };
    const gridRes = Math.max(16, imlsCfg.grid - step * (rounds - 1 - round));
    subEmit('imls', 'IMLS splatting', 0);
    const result = meshFromCloud(cloud, bounds, gridRes, imlsCfg, subEmit, yieldFn, check);
    mesh = result.mesh;
    volume = result.volume;
    if (mesh.indices.length < 30) {
      throw new Error('IMLS 网格提取结果为空，请增加照片数量或提高稠密精度');
    }

    if (round < rounds - 1) {
      const nextVoxel = volume.voxel * gridRes / Math.max(16, imlsCfg.grid - step * (rounds - 2 - round));
      const nextCloud = resampleFromMesh(mesh, maps, works, nextVoxel, imlsCfg.maxPoints,
        subEmit, check);
      if (imlsCfg.refine) {
        refinePointCloud(nextCloud, maps, works, nextVoxel, subEmit, check);
      }
      cloud = nextCloud;
      emit('imls', `第 ${round + 1} 轮完成 · 重采样 ${cloud.count.toLocaleString()} 个表面点`, to);
      await yieldFn();
    }
  }

  check();
  mesh = pruneInvisibleFaces(mesh, maps, works, volume.voxel, imlsCfg.visMin ?? 1, emit, check);
  mesh = pruneUnsupportedFaces(mesh, supportCloud, volume.voxel, emit, check);
  emit('imls', '网格后处理（Taubin 平滑 / 法线）…', 0.9);
  let positions = mesh.positions;
  let indices = mesh.indices;
  let colors = mesh.colors;

  const filtered = filterComponents({ positions, colors, indices }, imlsCfg.compFrac ?? 0.004, 40);
  positions = filtered.positions;
  colors = filtered.colors;
  indices = filtered.indices;

  if (imlsCfg.taubin > 0) {
    positions = taubinSmooth(positions, indices, imlsCfg.taubin, 0.5, -0.53);
  }
  const normals = smoothNormals(computeNormals(positions, indices), indices, 1, 0.4);
  await yieldFn();

  const stats = {
    method: 'imls',
    depthMaps: maps.length,
    validDepthPixels: ctx.validDepthPixels ?? 0,
    grid: volume.dims,
    voxelSize: volume.voxel,
    vertices: positions.length / 3,
    triangles: indices.length / 3,
    rounds,
    points: cloud.count,
  };

  emit('mesh', `IMLS 稠密重建完成 · ${stats.vertices.toLocaleString()} 顶点 / ${stats.triangles.toLocaleString()} 三角面`, 1, { stats });

  return {
    mesh: { positions, colors, normals, indices },
    pointCloud: {
      positions: cloud.positions,
      colors: cloud.colors,
      normals: cloud.normals,
    },
    depthMaps: maps,
    volumeBounds: bounds,
    stats,
  };
}
