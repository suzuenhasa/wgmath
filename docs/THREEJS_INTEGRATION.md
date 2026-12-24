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

## Rule 4: Beware WGSL `vec3<f32>` 16-Byte Padding!

In WGSL storage buffers, `array<vec3<f32>>` has a **16-byte stride (4 floats!)**, NOT 12 bytes (3 floats)! If you bind a Three.js `Float32Array` of `(x, y, z)` positions (`itemSize = 3`) directly to a WGSL `array<vec3<f32>>`, every vertex will be misaligned and explode across the screen!

**Always choose one of these two safe layouts:**
- **Option A (Recommended):** Pack vertex/particle storage buffers as **`vec4<f32>` (`itemSize = 4`: `[x, y, z, scalar_attr]`)** — 100% aligned for both WGSL AND Three.js `StorageBufferAttribute` (and you get a free 4th float for stress, temperature, population cluster, or brightness!).
- **Option B:** Declare `array<f32>` in WGSL and index `pos[i * 3u + 0u..2u]` explicitly.

---

## Rule 5: Keep World Coordinates Centered Around `(0, 0, 0)` (Camera Jitter Prevention!)

Three.js's scene graph, matrices, and shaders run in **`f32`**. For real scientific coordinates:
- **Astronomy (Gaia / TESS / solar system orbits):** Never place stars at raw parsecs or `10^8 km` coordinates in Three.js! Do precision orbit math in **`wgnum` `df64`**, subtract the target/camera center in `df64`, and hand Three.js clean relative coordinates in `[-100, +100]`.
- **Earth / Planetary Viewers (`Cloud3D` 512 km Great Lakes, `LunarIce` Shackleton Crater):** Subtract the scene center `(lat0, lon0)` or local tangent-plane origin so `1 unit = 1 km` (or `100 m`) centered at `(0, 0, 0)`.

---

## Try It Live!

Run `bun run web/server.ts` and open **`http://localhost:8787/examples/05_threejs_webgpu_interop.html`** to see `wgnum` (`wgFFT` 2D inverse ocean waves) and Three.js `WebGPURenderer` sharing a single `GPUDevice` live at 60 FPS!
