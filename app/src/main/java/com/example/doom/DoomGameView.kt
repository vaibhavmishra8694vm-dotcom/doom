package com.example.doom

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Rect
import android.view.SurfaceHolder
import android.view.SurfaceView
import kotlin.math.min

/**
 * Renders the 480x270 Rust framebuffer onto a SurfaceView with exact aspect ratio
 * preservation and crisp nearest-neighbour scaling.
 */
class DoomGameView(
    context: Context,
    private val audio: DoomAudio,
    private val onModeChanged: (Int) -> Unit
) : SurfaceView(context), SurfaceHolder.Callback {

    private val fbWidth: Int = NativeBridge.nativeWidth()
    private val fbHeight: Int = NativeBridge.nativeHeight()
    private val pixels: IntArray = IntArray(fbWidth * fbHeight)
    private val bitmap: Bitmap = Bitmap.createBitmap(fbWidth, fbHeight, Bitmap.Config.ARGB_8888)
    private val srcRect = Rect(0, 0, fbWidth, fbHeight)
    private val dstRect = Rect()
    private val blitPaint = Paint().apply {
        isFilterBitmap = false
        isDither = false
        isAntiAlias = false
    }

    @Volatile
    private var running = false
    @Volatile
    private var surfaceReady = false
    @Volatile
    private var lastMode = -1
    private var renderThread: Thread? = null

    init {
        holder.addCallback(this)
        isFocusable = true
        keepScreenOn = true
    }

    fun startLoop() {
        if (running) return
        running = true
        renderThread = Thread({ runLoop() }, "DoomRenderThread").apply { start() }
    }

    fun stopLoop() {
        running = false
        val t = renderThread
        renderThread = null
        if (t != null) {
            try {
                t.join(500)
            } catch (_: InterruptedException) {
                Thread.currentThread().interrupt()
            }
        }
    }

    private fun runLoop() {
        var lastNs = System.nanoTime()
        val targetFrameNs = 16_666_667L // ~60 FPS

        while (running) {
            val now = System.nanoTime()
            val dt = ((now - lastNs) / 1_000_000_000.0f).coerceIn(0.001f, 0.05f)
            lastNs = now

            if (!surfaceReady) {
                try {
                    Thread.sleep(16)
                } catch (_: InterruptedException) {
                    break
                }
                continue
            }

            val mode = NativeBridge.nativeStepAndRender(dt, pixels)
            if (mode != lastMode) {
                lastMode = mode
                post { onModeChanged(mode) }
            }

            // Drain sound event queue emitted by Rust simulation
            var sfx = NativeBridge.nativePopSound()
            var safety = 0
            while (sfx != 0 && safety < 16) {
                audio.play(sfx)
                sfx = NativeBridge.nativePopSound()
                safety++
            }

            bitmap.setPixels(pixels, 0, fbWidth, 0, 0, fbWidth, fbHeight)

            var canvas: Canvas? = null
            try {
                canvas = holder.lockCanvas()
                if (canvas != null) {
                    computeFitRect(canvas.width, canvas.height)
                    canvas.drawColor(Color.BLACK)
                    canvas.drawBitmap(bitmap, srcRect, dstRect, blitPaint)
                }
            } finally {
                if (canvas != null) {
                    try {
                        holder.unlockCanvasAndPost(canvas)
                    } catch (_: IllegalStateException) {
                        // Surface torn down concurrently during pause/exit
                    }
                }
            }

            val elapsed = System.nanoTime() - now
            val sleepMs = (targetFrameNs - elapsed) / 1_000_000L
            if (sleepMs > 1) {
                try {
                    Thread.sleep(sleepMs)
                } catch (_: InterruptedException) {
                    break
                }
            }
        }
    }

    private fun computeFitRect(viewW: Int, viewH: Int) {
        val scale = min(viewW.toFloat() / fbWidth, viewH.toFloat() / fbHeight)
        val drawW = (fbWidth * scale).toInt()
        val drawH = (fbHeight * scale).toInt()
        val left = (viewW - drawW) / 2
        val top = (viewH - drawH) / 2
        dstRect.set(left, top, left + drawW, top + drawH)
    }

    override fun surfaceCreated(holder: SurfaceHolder) {
        surfaceReady = true
    }

    override fun surfaceChanged(holder: SurfaceHolder, format: Int, width: Int, height: Int) {
        surfaceReady = width > 0 && height > 0
    }

    override fun surfaceDestroyed(holder: SurfaceHolder) {
        surfaceReady = false
    }
}
