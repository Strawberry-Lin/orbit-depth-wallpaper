package dev.orbitdepth.demo

import android.app.Activity
import android.os.Bundle
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Typeface
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.view.MotionEvent
import android.view.View
import org.json.JSONObject
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.max

class MainActivity : Activity(), SensorEventListener {
    private lateinit var sceneView: SceneView
    private lateinit var sensors: SensorManager
    private var tilt = DofRelativeTilt()
    private val quaternion = FloatArray(4)

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        sceneView = SceneView(this)
        sensors = getSystemService(SensorManager::class.java)
        setContentView(sceneView)
    }

    override fun onResume() {
        super.onResume()
        tilt = DofRelativeTilt()
        sensors.getDefaultSensor(Sensor.TYPE_GAME_ROTATION_VECTOR)?.let {
            sensors.registerListener(this, it, SensorManager.SENSOR_DELAY_GAME)
        }
    }

    override fun onPause() {
        sensors.unregisterListener(this)
        super.onPause()
    }

    override fun onSensorChanged(event: SensorEvent) {
        if (sceneView.dragging) return
        SensorManager.getQuaternionFromVector(quaternion, event.values)
        if (tilt.update(quaternion, event.timestamp, display?.rotation ?: 0)) {
            sceneView.pose(tilt.x, tilt.y)
        }
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) = Unit
}

private class SceneView(context: Context) : View(context) {
    private class Layer(val texture: Bitmap, val depth: FloatArray) {
        val vertices = FloatArray(depth.size * 2)
    }

    private val assets = context.assets
    private val manifest = assets.open("scene/scene.json").bufferedReader().use { JSONObject(it.readText()) }
    private val sceneWidth = manifest.getInt("width")
    private val sceneHeight = manifest.getInt("height")
    private val cols = manifest.getInt("cols")
    private val rows = manifest.getInt("rows")
    private val count = manifest.getInt("count")
    private val split = manifest.getInt("split")
    private val gain = manifest.getDouble("gain").toFloat()
    private val zoom = manifest.getDouble("zoom").toFloat()
    private val camera = manifest.getJSONArray("pivot").let { pivot ->
        val fx = manifest.getDouble("fx").toFloat()
        DofOrbitCamera(fx, fx * sceneWidth / sceneHeight, pivot.getDouble(0).toFloat(),
            pivot.getDouble(1).toFloat(), pivot.getDouble(2).toFloat())
    }
    private val layers: List<Layer>
    private val texturePaint = Paint(Paint.FILTER_BITMAP_FLAG)
    private val typePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.WHITE }
    var dragging = false
        private set

    init {
        require(manifest.getInt("version") == 1)
        require(cols in 2..257 && rows in 2..257 && count in 1..12 && split in 1..count)
        require(sceneWidth > 0 && sceneHeight > 0 && sceneWidth.toLong() * sceneHeight * count <= 12_000_000)
        val bytes = assets.open("scene/orbit.f32").use { it.readBytes() }
        require(bytes.size == 4 * cols * rows * count)
        val field = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
        layers = List(count) { index ->
            val depth = FloatArray(cols * rows)
            field.get(depth)
            require(depth.all { it in .03f..1.5f })
            val bitmap = assets.open("scene/layer$index.png").use { BitmapFactory.decodeStream(it) }
            require(bitmap.width == sceneWidth && bitmap.height == sceneHeight)
            Layer(bitmap, depth)
        }
        contentDescription = "Depth wallpaper preview. Tilt or drag to move the camera."
    }

    fun pose(x: Float, y: Float) {
        if (width == 0 || height == 0) return
        val scale = max(width.toFloat() / sceneWidth, height.toFloat() / sceneHeight) * zoom
        val drawWidth = sceneWidth * scale
        val drawHeight = sceneHeight * scale
        camera.pose(-x * gain, y * gain)
        layers.forEach { layer ->
            camera.project(cols, rows, layer.depth, layer.vertices, drawWidth, drawHeight,
                (width - drawWidth) / 2, (height - drawHeight) / 2)
        }
        invalidate()
    }

    override fun onSizeChanged(w: Int, h: Int, oldw: Int, oldh: Int) = pose(0f, 0f)

    override fun onDraw(canvas: Canvas) {
        for (index in 0 until split) drawLayer(canvas, layers[index])
        typePaint.typeface = Typeface.create("sans-serif-light", Typeface.NORMAL)
        typePaint.textAlign = Paint.Align.CENTER
        typePaint.textSize = width * .24f
        canvas.drawText("09:41", width * .5f, height * .39f, typePaint)
        for (index in split until layers.size) drawLayer(canvas, layers[index])
        typePaint.typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
        typePaint.textSize = width * .037f
        canvas.drawText("Tilt or drag to explore depth", width * .5f, height * .9f, typePaint)
    }

    private fun drawLayer(canvas: Canvas, layer: Layer) {
        canvas.drawBitmapMesh(layer.texture, cols - 1, rows - 1, layer.vertices, 0, null, 0, texturePaint)
    }

    override fun onTouchEvent(event: MotionEvent): Boolean {
        when (event.actionMasked) {
            MotionEvent.ACTION_DOWN, MotionEvent.ACTION_MOVE -> {
                dragging = true
                pose((2 * event.x / width - 1).coerceIn(-1f, 1f), (2 * event.y / height - 1).coerceIn(-1f, 1f))
            }
            MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                dragging = false
                pose(0f, 0f)
                if (event.actionMasked == MotionEvent.ACTION_UP) performClick()
            }
        }
        return true
    }

    override fun performClick(): Boolean = super.performClick()
}
