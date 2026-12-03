# Orbit Depth · 裸眼景深壁纸

把一张照片做成 Android 景深壁纸。手机轻轻一倾，近处的花枝和远处的铁塔会错开，花枝还能挡住时钟的一部分。

[English](README.md) · [场景格式](docs/scene-format.md) · [模型来源](docs/models.md)

| 花枝与铁塔 | 交错樱花 |
| --- | --- |
| ![花枝与铁塔随倾斜错开，花枝挡住部分时钟](docs/media/flyme-tower.gif) | ![交错的樱花随倾斜移动，部分花枝从玻璃时钟前掠过](docs/media/flyme-blossoms.gif) |

两段都是魅族 20 上的 Flyme 锁屏实录。仓库里的演示 App 无需 Root，时钟画在应用内，可以复现背景、时钟、前景这三组内容的绘制顺序。

## 在 Android 上试一下

用 Android Studio 打开 `android/`，使用 JDK 17 或 21 和 Android SDK 36，在 Android 10 及以上的设备上运行 `app`。示例已经带了一张可以播放的壁纸，倾斜手机或拖动屏幕就能看效果，不用下载模型。

也可以在 `android/` 下运行 `./gradlew assembleDebug`，Windows 用 `gradlew.bat assembleDebug`。

## 用自己的图

用 Python 3.10 到 3.12 安装 `python -m pip install -e .`，再运行 `wp3d from-plates 背景.png 前景.png 视差.png output/scene`。准备好补全后的背景、透明前景和灰度视差图，三张图的尺寸得一样。视差图里，越近的地方越亮。想在手机上看自己的场景，把输出文件放进 `android/app/src/main/assets/scene` 后重新打包。

如果手头只有一张原图，需要另备七个匹配的权重文件。用 `python -m pip install -e ".[inference]"` 安装推理依赖，运行 `wp3d verify-models ./weights` 校验文件，再运行 `wp3d generate photo.jpg output/photo --weights ./weights`。仓库没有托管转换后的权重，具体文件见[模型来源](docs/models.md)。

## 壁纸是怎么动起来的

模型只在生成时跑。播放时，手机用传感器更新相机的位置，再画出保存好的网格。处理人像时，生成器把主体和背景的深度分开计算，检测到可信的人脸时，可以把相机支点放到脸部附近。花枝这类连在一起的前景保留一张完整的透明贴图，深度可以沿枝条变化，就不会因为把一根枝条切成几层而出现接缝。

枝条互相遮挡时，可以生成多层，并补上原图中被遮住的区域。保存前会检查几种极端倾斜姿态，发现网格翻折或画面边缘露底时就尝试更保守的方案。接入锁屏或通知面板还需要各自的系统适配，渲染层序见[场景格式](docs/scene-format.md)。
