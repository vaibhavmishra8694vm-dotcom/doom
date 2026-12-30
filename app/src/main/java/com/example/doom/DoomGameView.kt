package com.example.doom

import android.content.Context
import android.util.Log
import android.view.SurfaceHolder
import android.view.SurfaceView

/**
 * Hosts the Android Surface handed directly to Rust `wgpu` (`ANativeWindow`)
 * for hardware-accelerated 3D rendering (Vulkan primary, GLES3 fallback).
 */
class DoomGameView(
    context: Context,
    private val audio: DoomAudio,
    private val onModeChanged: (Int) -> Unit,
    private val onHudUpdate: (String) -> Unit,
    private val onFpsUpdate: (Int) -> Unit
) : SurfaceView(context), SurfaceHolder.Callback {

    @Volatile
    private var running = false
    @Volatile
    private var surfaceReady = false
    @Volatile
    private var lastMode = -1
    private var renderThread: Thread? = null
    private var hudTick = 0

    init {
        holder.addCallback(this)
        isFocusable = true
        keepScreenOn = true
    }

    fun startLoop() {
        if (running) return
        running = true
        renderThread = Thread({ runLoop() }, "DoomWgpuRenderThread").apply { start() }
    }

    fun stopLoop() {
        running = false
        val t = renderThread
        renderThread = null
        if (t != null) {
            try {
                t.join(800)
            } catch (_: InterruptedException) {
                Thread.currentThread().interrupt()
            }
        }
    }

    private fun runLoop() {
        var lastNs = System.nanoTime()
        var fpsStartNs = lastNs
        var fpsFrames = 0
        val targetFrameNs = 16_666_667L // ~60 FPS target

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

            val mode = NativeBridge.nativeStepAndRenderGpu(dt)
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

            // Refresh HUD readout ~6 times/sec
            hudTick++
            if (hudTick >= 10) {
                hudTick = 0
                val stats = NativeBridge.nativeGetHudStats()
                post { onHudUpdate(stats) }
            }

            // Debug-only FPS counter
            if (BuildConfig.DEBUG) {
                fpsFrames++
                val fpsElapsed = now - fpsStartNs
                if (fpsElapsed >= 500_000_000L) {
                    val fps = ((fpsFrames * 1_000_000_000L) / fpsElapsed).toInt()
                    fpsFrames = 0
                    fpsStartNs = now
                    post { onFpsUpdate(fps) }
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

    override fun surfaceCreated(holder: SurfaceHolder) {
        val frame = holder.surfaceFrame
        val w = frame.width().coerceAtLeast(1)
        val h = frame.height().coerceAtLeast(1)
        val status = NativeBridge.nativeAttachSurface(holder.surface, w, h)
        Log.i("DOOM-WGPU", "attachSurface($w x $h) -> $status")
        surfaceReady = !status.startsWith("ERR:")
        val stats = NativeBridge.nativeGetHudStats()
        post {
            onHudUpdate(if (status.startsWith("ERR:")) status else stats)
        }
    }

    override fun surfaceChanged(holder: SurfaceHolder, format: Int, width: Int, height: Int) {
        if (width > 0 && height > 0) {
            if (!surfaceReady) {
                val status = NativeBridge.nativeAttachSurface(holder.surface, width, height)
                Log.i("DOOM-WGPU", "surfaceChanged attach($width x $height) -> $status")
                surfaceReady = !status.startsWith("ERR:")
            } else {
                NativeBridge.nativeResizeSurface(width, height)
            }
        }
    }

    override fun surfaceDestroyed(holder: SurfaceHolder) {
        surfaceReady = false
        stopLoop()
        NativeBridge.nativeDetachSurface()
        Log.i("DOOM-WGPU", "detachSurface complete")
    }
}
