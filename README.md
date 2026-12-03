# Orbit Depth

**Single-image depth authoring and sensor-driven parallax for Android.**

[中文说明](README.zh-CN.md) · [Scene format](docs/scene-format.md) · [Model sources](docs/models.md)

![Blue Hour example. A continuous flower branch crosses a fixed clock as the camera moves against distant mountains.](docs/media/blue-hour.gif)

*Blue Hour is a procedural scene. The animation shows a fixed clock between the background and the textured foreground. [Still frame](docs/media/blue-hour.png)*

Orbit Depth turns an image into a small stack of textured depth meshes. The authoring pipeline selects a scene representation based on subject masks, face landmarks and the distribution of estimated depth. The Android player takes the resulting scene and moves an off-axis camera with the phone’s rotation sensor. It draws the back and front groups separately so a host can place a clock between them.

## Run the Android example

Open `android/` in Android Studio with SDK 36 and JDK 17 or 21, then run the `app` configuration on Android 10 or later. The bundled `Blue Hour` scene needs no models. Tilt the device or drag on the display to move the camera. The clock is part of the demo app.

From a terminal with the Android SDK configured:

```sh
cd android
./gradlew assembleDebug
```

On Windows, use `gradlew.bat assembleDebug`. To preview a scene you authored, replace the directory `android/app/src/main/assets/scene` with its output and rebuild.

## Author a scene locally

For Python 3.10–3.12, install the package and generate a scene from the included source plates:

```sh
python -m pip install -e .
wp3d from-plates android/app/src/main/assets/scene/layer0.png android/app/src/main/assets/scene/layer1.png examples/blue-hour-disparity.png output/blue-hour
```

You can supply your own clean RGB background, RGBA subject and 8-bit relative-disparity image. Use matching dimensions and light values for nearer points. The author keeps the subject’s alpha intact, smooths its depth only as needed and rejects geometry that would fold during the tested camera travel. Gradual changes in disparity across the subject let nearby branches move farther than distant ones, even within a single foreground texture.

Full single-photo authoring uses seven model files. If you have the compatible pack described in [Model sources](docs/models.md), install the inference extra and run:

```sh
python -m pip install -e ".[inference]"
wp3d verify-models ./weights
wp3d generate ./photo.jpg ./output/photo-scene --weights ./weights
```

## How it works

```mermaid
flowchart LR
    A[Single image] --> B[Scene and face analysis]
    B --> C[Matting and depth]
    C --> D[Continuous surface or occlusion layers]
    D --> E[Background inpainting]
    E --> F[Orbit geometry checks]
    F --> G[Scene bundle]
    G --> H[Android renderer]
    S[Rotation sensor or touch] --> H
```

| Scene | Representation |
| --- | --- |
| Portrait or distinct subject | Separate matte and depth boundaries. An eligible face can anchor the camera. |
| Fine foreground such as flowering branches | One RGBA texture over a continuous depth grid. Avoids seams introduced by cutting a connected matte into depth bands. |
| Scene with overlapping objects | Several depth layers with color inpainting for regions revealed by motion. |
| Weak or unreliable depth | Conservative travel or a single plate selected by geometry checks. |

The generator runs locally and writes textures, a little-endian depth grid and camera parameters. During playback the app only projects and draws meshes. Estimated depth and color behind a foreground are ambiguous from a single photograph. The geometry checks cover sampled poses and cannot certify every image or every camera angle.

See the [scene format](docs/scene-format.md) for depth coordinates and where to draw host UI. Related work includes [3D Photography using Context-aware Layered Depth Inpainting](https://github.com/vt-vl-lab/3d-photo-inpainting), [Doodle](https://github.com/patzly/doodle-android), and [Kirie](https://github.com/ZihengMiao-Colin/interactive-phone-wallpaper).

Run `python -m unittest discover -s tests` after installing the Python package. The [Apache 2.0 license](LICENSE) covers the source in this repository. See [third-party model terms](docs/models.md) when supplying inference artifacts.
