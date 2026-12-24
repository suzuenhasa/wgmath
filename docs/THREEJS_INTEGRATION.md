# Integrating `wgnum` with Three.js (`WebGPURenderer`)

Building interactive 3D scientific viewers (`Cloud3D Web`, `SteppeWeb 3D PCA`, `LunarIce Web`, `GaiaDark Orbits`) with **Three.js** + **`wgnum`** works seamlessly — **as long as you follow 5 critical rules up front!**

---

## Rule 1: Use `three/webgpu` (`WebGPURenderer`), NEVER `WebGLRenderer`

Three.js's classic `THREE.WebGLRenderer` runs on WebGL2 and **cannot share GPU buffers or textures** with WebGPU `wgnum`. Always import Three.js's WebGPU build:

```js
import * as THREE from "three/webgpu";
```

---

## Rule 2: Share ONE Single `GPUDevice`!

This is the **#1 mistake** developers hit. If `wgnum` calls `requestOptimalDevice()` and `new THREE.WebGPURenderer()` creates its *own* `GPUDevice`, WebGPU strictly forbids sharing buffers between two devices.

**Best Practice (`wgnum` acquires optimal limits, Three.js reuses that exact `device`):**
```js
import * as THREE from "three/webgpu";
import { requestOptimalDevice, createWgNum } from "@suzuenhasa/wgnum";

const { device } = await requestOptimalDevice(); // unlocks 2 GB buffers, subgroups, timestamps!
const wg = createWgNum(device, { shaderBaseUrl: "/shaders" });

const renderer = new THREE.WebGPURenderer({ device, antialias: true });
await renderer.init();
```

*(Alternative: if Three.js must initialize first, call `await renderer.init()` and pass `renderer.backend.device` into `createWgNum(device)` — just note Three.js may not request maximum adapter buffer limits unless configured!)*

---

## Rule 3: Zero-Copy VRAM Interop (No CPU Readback in 60 FPS Viewers!)

NEVER call `mapAsync()` or `geo.computeVertexNormals()` on CPU inside `requestAnimationFrame` — that stalls the GPU pipeline and collapses a 60 FPS ocean or particle viewer down to ~10 FPS!

Instead, attach `THREE.StorageBufferAttribute`s to your `BufferGeometry` (`position`, `normal`, `color`). Three.js's `WebGPUBackend` automatically creates them with `GPUBufferUsage.STORAGE | GPUBufferUsage.VERTEX`:

```js
const posAttr = new THREE.StorageBufferAttribute(new Float32Array(geo.attributes.position.array), 3);
const nrmAttr = new THREE.StorageBufferAttribute(new Float32Array(geo.attributes.normal.array), 3);
geo.setAttribute("position", posAttr);
geo.setAttribute("normal", nrmAttr);

// Render once so Three.js allocates the underlying GPUBuffers in VRAM:
await renderer.renderAsync(scene, camera);
const posGpuBuf = renderer.backend.get(posAttr).buffer;
const nrmGpuBuf = renderer.backend.get(nrmAttr).buffer;
```

Now bind `posGpuBuf` and `nrmGpuBuf` directly into your `wgnum` compute pass!
- **Volumes / Textures (`Cloud3D`, `LunarIce`):** Let `wgnum` write a `GPUBuffer`, then copy VRAM → VRAM via `encoder.copyBufferToTexture(...)` (`< 0.05 ms`, zero CPU traffic!) into a `GPUTexture`.
- **FIFO Queue Ordering (Zero Explicit Stall Needed!):**
  On a shared `GPUDevice`, `device.queue.submit([wgnumEncoder.finish()])` followed immediately by `renderer.render(scene, camera)` is **guaranteed by the WebGPU spec to execute in strict order** — Three.js automatically renders every completed `wgnum` VRAM write with **no `await onSubmittedWorkDone()` stall**!

---

## Rule 4: Three.js `StorageBufferAttribute(itemSize = 3)` Is Silently Padded to `vec4<f32>`!

This is a **huge** gotcha verified directly in Three.js's `WebGPUBackend`:
Even when you construct `new THREE.StorageBufferAttribute(arr, 3)` (`itemSize = 3` for `position`, `normal`, or `color`), Three.js **automatically expands the underlying WebGPU buffer to 4 floats (`vec4<f32>`, 16-byte stride)** to match WGSL's 16-byte `vec3` alignment!

- **NEVER** index a Three.js `StorageBufferAttribute(itemSize = 3)` in WGSL as `array<f32>` with `idx * 3u` — every 4th vertex will overwrite `x`/`z` instead of `y`, turning your mesh into a sawtooth waffle!
- **ALWAYS** bind Three.js `itemSize = 3` (or `4`) `StorageBufferAttribute`s in WGSL as **`array<vec4<f32>>`** (`pos_vram[idx].y = h; nrm_vram[idx] = vec4<f32>(n, 0.0);`)!

---

## Rule 5: Keep World Coordinates Centered Around `(0, 0, 0)` (Camera Jitter Prevention!)

Three.js's scene graph, matrices, and shaders run in **`f32`**. For real scientific coordinates:
- **Astronomy (Gaia / TESS / solar system orbits):** Never place stars at raw parsecs or `10^8 km` coordinates in Three.js! Do precision orbit math in **`wgnum` `df64`**, subtract the target/camera center in `df64`, and hand Three.js clean relative coordinates in `[-100, +100]`.
- **Earth / Planetary Viewers (`Cloud3D` 512 km Great Lakes, `LunarIce` Shackleton Crater):** Subtract the scene center `(lat0, lon0)` or local tangent-plane origin so `1 unit = 1 km` (or `100 m`) centered at `(0, 0, 0)`.

---

## Try It Live!

Run `bun run web/server.ts` and open **`http://localhost:8787/examples/05_threejs_webgpu_interop.html`** to see `wgnum` (`wgFFT` 2D inverse ocean waves) and Three.js `WebGPURenderer` sharing a single `GPUDevice` live at 60 FPS!
