package dev.orbitdepth.demo

import kotlin.math.*

/** Equivalent to the inverse of the preview's Three.js YXZ orbit about a source-space pivot. */
internal class DofOrbitCamera(val fx:Float,val fy:Float,u:Float,v:Float,val q:Float) {
    private val ox=(u-.5f)/(fx*q); private val oy=(.5f-v)/(fy*q); private val oz=-1f/q
    private var cy=1f; private var sy=0f; private var cx=1f; private var sx=0f
    private var kx=0f; private var ky=0f; private var kz=0f
    fun pose(x:Float,y:Float) {
        val ay=-atan(.085f*q*x/fx); val ax=atan(.085f*q*y/fx)
        cy=cos(ay);sy=sin(ay);cx=cos(ax);sx=sin(ax)
        val a=sy*ox+cy*oz
        kx=ox-(cy*ox-sy*oz);ky=oy-(cx*oy+sx*a);kz=oz-(-sx*oy+cx*a)
    }
    fun project(cols:Int,rows:Int,depth:FloatArray,out:FloatArray,w:Float,h:Float,left:Float,top:Float) {
        var i=0
        for(j in 0 until rows){val b=(.5f-j.toFloat()/(rows-1))/fy
            for(k in 0 until cols){val a=(k.toFloat()/(cols-1)-.5f)/fx;val z=depth[i]
                val t=sy*a-cy;val inv=1f/(sx*b-cx*t-kz*z)
                out[2*i]=left+w*(.5f+fx*(cy*a+sy+kx*z)*inv)
                out[2*i+1]=top+h*(.5f-fy*(cx*b+sx*t+ky*z)*inv);i++
            }
        }
    }
}
