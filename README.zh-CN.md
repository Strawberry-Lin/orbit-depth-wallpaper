# Orbit Depth · 裸眼景深壁纸

[English](README.md) · [场景格式](docs/scene-format.md) · [模型来源](docs/models.md)

![合成示例。前景花枝随视角变化，遮住时钟的一部分](docs/media/blue-hour.gif)

从单张照片估计主体与深度，生成可在 Android 上直接播放的纹理网格。壁纸运动时只更新相机和网格，模型在生成阶段运行。Android 示例可用手机倾斜或触屏拖动控制视差，前景花枝会遮挡应用内时钟。

使用 JDK 17 或 21 与 Android SDK 36，在 Android Studio 打开 `android/`，运行 `app`。示例支持 Android 10 及以上，带有程序生成的素材，无需模型。命令行可运行 `./gradlew assembleDebug`，Windows 下为 `gradlew.bat assembleDebug`。

用 Python 3.10–3.12 安装 `python -m pip install -e .`。把三张同尺寸的图片交给 `wp3d from-plates 背景.png 前景.png 视差.png output/scene`，可用自己的补全背景、透明前景和灰度视差生成连续景深曲面。视差越亮越近。将输出目录作为 `android/app/src/main/assets/scene` 打包即可查看。

单张原图自动生成需要匹配的七个模型文件。安装 `python -m pip install -e ".[inference]"`，用 `wp3d verify-models ./weights` 校验，再运行 `wp3d generate photo.jpg output/photo --weights ./weights`。模型文件和原始上游链接见[模型来源](docs/models.md)。目前的公开仓库提供算法、播放示例及无需权重的输入方式。

算法根据内容选择表示方式。人像用独立抠图与边界深度隔离，有可信人脸时可将相机支点靠近脸部。细花枝保留完整透明前景和内部连续深度，避免同一枝条被多次绘制。遮挡复杂时使用有补洞的多层深度图。生成前检查倾斜极限位置的网格翻折与视口覆盖，必要时回退到保守效果。

手机厂商的锁屏及通知面板需要各自的宿主实现。示例中时钟由演示应用绘制，供开发者参考背景、时钟和前景的层序。
