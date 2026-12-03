package dev.orbitdepth.demo

import kotlin.math.atan2
import kotlin.math.expm1
import kotlin.math.hypot

/** World-from-device quaternion, Android order WXYZ. Outputs display-aligned virtual camera travel. */
internal class DofRelativeTilt {
    private val baseline = DoubleArray(4)
    private var last = -1L
    private var horizontal = 0.0
    private var vertical = 0.0
    var x = 0f; private set
    var y = 0f; private set

    fun update(q: FloatArray, time: Long, rotation: Int, tauMs: Float = 100f): Boolean {
        if (last < 0) {
            for (idx in 0..3) baseline[idx] = q[idx].toDouble()
            last = time
            return false
        }
        if (time <= last) return false
        val (w, a, b, c) = q
        val (w0, x0, y0, z0) = baseline
        val s = w0*w + x0*a + y0*b + z0*c
        val i = w0*a - x0*w - y0*c + z0*b
        val j = w0*b + x0*c - y0*w - z0*a
        val k = w0*c - x0*b + y0*a - z0*w
        val nx = 2*(i*k + s*j); val ny = 2*(s*i - j*k); val nz = 1-2*(i*i + j*j)
        val tx = (atan2(nx, hypot(ny,nz)) / FULL_TRAVEL_RAD).coerceIn(-1.0,1.0)
        val ty = (atan2(ny, hypot(nx,nz)) / FULL_TRAVEL_RAD).coerceIn(-1.0,1.0)
        val alpha = -expm1(-(time-last)*1e-6/tauMs)
        last = time
        horizontal += (tx-horizontal)*alpha
        vertical += (ty-vertical)*alpha
        // Display-aligned tilt is the intended near-image direction. The off-axis
        // camera projects near objects in the opposite direction to its baseline.
        val displayX = when(rotation) { 1 -> -vertical; 2 -> -horizontal; 3 -> vertical; else -> horizontal }
        val displayY = when(rotation) { 1 -> horizontal; 2 -> -vertical; 3 -> -horizontal; else -> vertical }
        val nextX = -displayX.toFloat()
        val nextY = -displayY.toFloat()
        // Compare to the last delivered pose, so slow deliberate movement still accumulates.
        if (kotlin.math.abs(nextX-x) < .006f && kotlin.math.abs(nextY-y) < .006f) return false
        x = nextX
        y = nextY
        return true
    }

    companion object {
        private val FULL_TRAVEL_RAD = Math.toRadians(25.0)
    }
}
