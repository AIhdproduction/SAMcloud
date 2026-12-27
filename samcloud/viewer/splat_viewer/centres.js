// SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
/* Exact splat positions. Spark keeps a centre as three 16-bit floats: 1.6 cm steps from 16 m on, 6 cm from 64 m on.
   Here every splat also names its cell of a coarse grid and the 16-bit floats only hold the way from the middle of that cell. */
import * as THREE from "three";
import { PlyReader, SplatMesh, dyno, fromHalf, getSplatFileType, utils } from "@sparkjsdev/spark";

const CELL = 16;  // m; at most 8 m from the middle: rounded to 0.2 cm. 127 cells reach 2 km, further out it gets coarser.
const CHUNK = 1 << 18;
const PLY_BYTES = { char: 1, uchar: 1, int8: 1, uint8: 1, short: 2, ushort: 2, int16: 2, uint16: 2, int: 4, uint: 4, int32: 4, uint32: 4, float: 4, float32: 4, double: 8, float64: 8 };

/* { count, next(n) }: next returns a function (splat of this chunk, axis) => coordinate. null: a layout only Spark reads. */
async function openPositions(bytes) {
  const type = getSplatFileType(bytes);
  if (type === "spz") {  // the positions come first: only this part is unpacked here
    const file = new utils.GunzipReader({ fileBytes: bytes });
    const header = new DataView(file.read(16).slice().buffer);
    if (header.getUint32(4, true) !== 2) return null;
    const scale = 1 / 2 ** header.getUint8(13);
    return { count: header.getUint32(8, true), next(n) {
      const part = file.read(9 * n);
      return (i, axis) => { const at = 9 * i + 3 * axis; return ((part[at + 2] << 24 | part[at + 1] << 16 | part[at] << 8) >> 8) * scale; };
    } };
  }
  if (type !== "ply") return null;
  const ply = new PlyReader({ fileBytes: bytes });
  await ply.parseHeader();
  const [first] = Object.values(ply.elements), offsets = {};
  let stride = 0, start = 0;
  if (first?.name !== "vertex" || !ply.littleEndian) return null;
  for (const [name, { type: kind, isList }] of Object.entries(first.properties)) {
    if (isList || !PLY_BYTES[kind]) return null;
    if (kind.startsWith("float")) offsets[name] = stride;
    stride += PLY_BYTES[kind];
  }
  const axes = [offsets.x, offsets.y, offsets.z];
  if (axes.includes(undefined)) return null;
  return { count: first.count, next(n) {
    const from = start;
    start += n * stride;
    return (i, axis) => ply.data.getFloat32(from + i * stride + axes[axis], true);
  } };
}

/* Per splat the cell (three signed bytes) and the rest as 16-bit floats, before Spark's worker takes the file away. */
async function readCentres(bytes, cell, signal) {
  const positions = await openPositions(bytes);
  if (!positions) return null;
  const { count, next } = positions;
  const cells = new Int8Array(4 * utils.getTextureSize(count).maxSplats), halves = new Uint16Array(3 * count);
  const float = new Float32Array(1), bits = new Uint32Array(float.buffer);
  for (let start = 0; start < count && !signal.aborted; start += CHUNK) {
    const size = Math.min(CHUNK, count - start), at = next(size);
    for (let i = 0; i < size; i++) {
      for (let axis = 0; axis < 3; axis++) {
        const value = at(i, axis), index = Math.max(-127, Math.min(127, Math.round(value / cell)));
        cells[4 * (start + i) + axis] = index;
        float[0] = value - index * cell;
        const size32 = bits[0] & 0x7fffffff;  // to 16 bit, rounded; Spark's own toHalf cuts off
        halves[3 * (start + i) + axis] = (bits[0] >>> 16 & 0x8000) | (size32 < 0x38800000 ? 0 : Math.min(0x7fff, size32 - 0x38000000 + 0x1000 >> 13));
      }
    }
    await new Promise(done => setTimeout(done));  // the page stays alive
  }
  return { cells, halves, count };
}

const SHADER = dyno.unindent(`
  vec3 cellCentre(isampler2DArray cells, float cell, Gsplat gsplat) {
    return gsplat.center + cell * vec3(texelFetch(cells, splatTexCoord(gsplat.index), 0).xyz);
  }
`);
// Spark's evaluateSH1, which it does not export.
const SHADER_SH1 = dyno.unindent(`
  vec3 cellSH1(usampler2DArray sh1, int index, vec3 viewDir) {
    uvec2 packed = texelFetch(sh1, splatTexCoord(index), 0).rg;
    vec3 a = vec3(ivec3(int(packed.x << 25u) >> 25, int(packed.x << 18u) >> 25, int(packed.x << 11u) >> 25)) / 63.0;
    vec3 b = vec3(ivec3(int(packed.x << 4u) >> 25, int((packed.x >> 3u) | (packed.y << 29u)) >> 25, int(packed.y << 22u) >> 25)) / 63.0;
    vec3 c = vec3(ivec3(int(packed.y << 15u) >> 25, int(packed.y << 8u) >> 25, int(packed.y << 1u) >> 25)) / 63.0;
    return 0.4886025 * (b * viewDir.z - a * viewDir.y - c * viewDir.x);
  }
`);

class CellMesh extends SplatMesh {
  /* Spark's generator with the cell added before anything looks at the position.
     shortcut: colours by viewing direction up to degree 1, all that samcloud/splat writes; upgrade when it exports more. */
  constructGenerator(context) {
    if (!this.cells) { super.constructGenerator(context); return; }
    this.generator = dyno.dynoBlock({ index: "int" }, { gsplat: dyno.Gsplat }, ({ index }) => {
      const { sh1Texture } = this.ensureShTextures();
      const inputs = { gsplat: dyno.readPackedSplat(this.packedSplats.dyno, index), cells: this.cells, cell: dyno.dynoConst("float", this.cell) };
      const inTypes = { gsplat: dyno.Gsplat, cells: "isampler2DArray", cell: "float" };
      if (sh1Texture) {
        Object.assign(inputs, { sh1: sh1Texture, eye: context.viewToObject.translate });
        Object.assign(inTypes, { sh1: "usampler2DArray", eye: "vec3" });
      }
      const { gsplat } = dyno.dyno({
        inTypes, inputs, outTypes: { gsplat: dyno.Gsplat },
        globals: () => [dyno.defineGsplat, SHADER, SHADER_SH1],
        statements: ({ inputs: from, outputs: to }) => [
          `${to.gsplat} = ${from.gsplat};`,
          `${to.gsplat}.center = cellCentre(${from.cells}, ${from.cell}, ${from.gsplat});`,
          ...(sh1Texture ? [`${to.gsplat}.rgba.rgb += cellSH1(${from.sh1}, ${from.gsplat}.index, normalize(${to.gsplat}.center - ${from.eye}));`] : []),
        ],
      }).outputs;
      return { gsplat: context.transform.applyGsplat(gsplat) };
    });
  }

  /* Like packedSplats.getSplat, with the position in the scene. */
  splat(index) {
    const splat = this.packedSplats.getSplat(index);
    if (this.cells) splat.center.addScaledVector(new THREE.Vector3().fromArray(this.cells.value.image.data, 4 * index), this.cell);
    return splat;
  }

  /* Calls visit(x, y, z) for every splat above this opacity; fast enough for millions. */
  eachOpaque(opacity, visit) {
    const { packedArray, numSplats } = this.packedSplats, least = opacity * 255;
    const cells = this.cells?.value.image.data, value = Float32Array.from({ length: 65536 }, (_, half) => fromHalf(half));
    for (let i = 0; i < 4 * numSplats; i += 4) {
      if (packedArray[i] >>> 24 <= least) continue;
      const x = value[packedArray[i + 1] & 0xffff], y = value[packedArray[i + 1] >>> 16], z = value[packedArray[i + 2] & 0xffff];
      if (cells) visit(x + cells[i] * this.cell, y + cells[i + 1] * this.cell, z + cells[i + 2] * this.cell);
      else visit(x, y, z);
    }
  }

  /* Spark's program caches keep a reference to every mesh ever drawn: let go of the arrays too, not only of the textures. */
  dispose() {
    const { packedSplats } = this, textures = [this.cells?.value, packedSplats.extra.sh1Texture?.value, packedSplats.source];
    super.dispose();
    for (const texture of textures) if (texture) { texture.dispose(); texture.image.data = null; }
    packedSplats.packedArray = null;
    packedSplats.extra = {};
  }
}

/* `unit` is the number of scene units per metre. */
export async function loadSplat(fileBytes, fileName, unit, signal) {
  const cell = CELL * unit, centres = await readCentres(fileBytes, cell, signal);
  if (signal.aborted) return null;
  const mesh = new CellMesh({ fileBytes, fileName });
  await mesh.initialized;
  const { packedSplats } = mesh, { packedArray, numSplats } = packedSplats;
  if (!numSplats) throw new Error("no splats");
  if (centres?.count !== numSplats) return mesh;
  const { cells, halves } = centres;
  for (let i = 0; i < numSplats; i++) {
    packedArray[4 * i + 1] = halves[3 * i] | halves[3 * i + 1] << 16;
    packedArray[4 * i + 2] = packedArray[4 * i + 2] & 0xffff0000 | halves[3 * i + 2];
  }
  const { width, height, depth } = utils.getTextureSize(numSplats);
  const texture = new THREE.DataArrayTexture(cells, width, height, depth);
  texture.format = THREE.RGBAIntegerFormat;
  texture.type = THREE.ByteType;
  texture.internalFormat = "RGBA8I";
  texture.needsUpdate = true;
  mesh.cells = new dyno.DynoIsampler2DArray({ key: "cells", value: texture });
  mesh.cell = cell;
  mesh.updateGenerator();
  return mesh;
}
