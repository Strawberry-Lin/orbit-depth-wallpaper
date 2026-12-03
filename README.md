# Orbit Depth

Turn a photo into an Android parallax scene. Tilt the phone and the foreground shifts against the background. A branch can pass in front of the clock.

[中文说明](README.zh-CN.md) · [Scene format](docs/scene-format.md) · [Model sources](docs/models.md)

| Flower branches and the Eiffel Tower | Overlapping cherry blossoms |
| --- | --- |
| ![Flower branches shift against the tower and partly cover the clock](docs/media/flyme-tower.gif) | ![Cherry blossoms move across the glass clock on Flyme](docs/media/flyme-blossoms.gif) |

Both clips are screen recordings of the Flyme lock screen on a Meizu 20. The sample app in this repo runs without root and draws its own clock. It uses the same back, clock and foreground draw order.

## Run the Android example

Open `android/` in Android Studio with SDK 36 and JDK 17 or 21. Run `app` on Android 10 or later, then tilt the phone or drag on the screen to move the camera. The bundled `Blue Hour` scene is ready to play without model files.

From a terminal with the Android SDK configured:

```sh
cd android
./gradlew assembleDebug
```

On Windows, use `gradlew.bat assembleDebug`. To see your own scene in the app, put its output in `android/app/src/main/assets/scene` and rebuild.

## Author a scene locally

Use Python 3.10 through 3.12. The repo includes three input images you can use to build a scene without downloading models.

```sh
python -m pip install -e .
wp3d from-plates android/app/src/main/assets/scene/layer0.png android/app/src/main/assets/scene/layer1.png examples/blue-hour-disparity.png output/blue-hour
```

To use your own images, supply a clean RGB background, an RGBA foreground and an 8-bit grayscale disparity image. All three need the same dimensions. Use lighter shades for nearer points in the disparity image.

To start from a single photo, bring the seven compatible weights listed in [Model sources](docs/models.md). The repo does not host the converted weights.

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
| Fine foreground such as flowering branches | One RGBA texture over a continuous depth grid. Nearby branches can move farther than distant flowers without cutting the matte into depth bands. |
| Scene with overlapping objects | Several depth layers with color inpainting for regions revealed by motion. |
| Weak or unreliable depth | Conservative travel or a single plate selected by geometry checks. |

The models run once, during generation. Playback reads the saved textures, depth grids and camera parameters, then draws the meshes. A single photo leaves depth and hidden colors open to guesswork, so the generator checks for mesh folds and exposed borders at several poses before saving a scene.

See the [scene format](docs/scene-format.md) for depth coordinates and where to draw host UI. Related work includes [3D Photography using Context-aware Layered Depth Inpainting](https://github.com/vt-vl-lab/3d-photo-inpainting), [Doodle](https://github.com/patzly/doodle-android), and [Kirie](https://github.com/ZihengMiao-Colin/interactive-phone-wallpaper).

Run `python -m unittest discover -s tests` after installing the Python package. The [Apache 2.0 license](LICENSE) covers the source in this repository. See [third-party model terms](docs/models.md) when supplying inference artifacts.
