# Scene format

A scene directory contains `scene.json`, `orbit.f32`, and `layer0.png` through `layer{count-1}.png`. CLI output also provides `source.png` and `clock.png` for host applications that use a still image or a neutral foreground composite.

| Field | Meaning |
| --- | --- |
| `version` | Portable scene format version, currently `1`. |
| `width`, `height` | Texture dimensions in pixels. |
| `cols`, `rows` | Depth samples per layer. Mesh cell counts are one smaller on each axis. |
| `count`, `split` | Layer count and first foreground layer. Draw `[0, split)`, draw host UI, then draw `[split, count)`. |
| `fx` | Horizontal focal parameter. Compute `fy = fx × width / height`. |
| `pivot` | Source normalized U and V followed by positive inverse-depth Q. |
| `gain`, `zoom` | Camera travel scale and viewport overscan. |
| `author` | Optional report. It can describe routing, heuristic warnings and geometry decisions. |

`orbit.f32` stores little-endian IEEE 754 floats in `[layer][row][column]` order. U increases to the right and V down. Larger Q is nearer. Layers are drawn far-to-near and the first layer should cover the frame. The Android example loads up to 12 layers and caps the total texture count by decoded pixels.

The Android projection uses a perspective orbit around the saved pivot. Input pose is normalized to `[-1, 1]` on both axes. The author probes the extremes of this square, checks the signs of visible triangle areas, and adds overscan to protect the background boundary. The original matte determines visible foreground coverage. Depth describes deformation inside that coverage.

Hosts that draw the wallpaper and an overlapping clock should reuse one scene projection. A material sample behind the foreground uses the back group. A notification over the wallpaper usually samples both groups. Keep the sampled frame’s pose and source identity alongside the frame to avoid publishing results after a scene change. The demo app implements the drawing order in an ordinary Android View.
