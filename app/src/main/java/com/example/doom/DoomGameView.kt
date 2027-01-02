package com.example.doom

import android.content.Context
import android.os.Debug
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
    initialQuality: Int = 1,
    initialFpsCap30: Boolean = false,
    private val initialCamDist: Float = SettingsStore.DEFAULT_CAM_DISTANCE,
    private val initialCamHeight: Float = SettingsStore.DEFAULT_CAM_HEIGHT,
    private val initialCamSens: Float = SettingsStore.DEFAULT_CAM_SENSITIVITY,
    initialCamMode: Int = 0,
    private val onModeChanged: (Int) -> Unit,
    private val onHudUpdate: (String) -> Unit,
    private val onPerfUpdate: (fps: Int, avgMs: Float, worstMs: Float, javaMb: Int, nativeMb: Int, drawCalls: Int, triangles: Int) -> Unit,
    private val onRustPanic: (String) -> Unit
) : SurfaceView(context), SurfaceHolder.Callback {

    @Volatile
    private var running = false
    @Volatile
    private var surfaceReady = false
    @Volatile
    private var fatalRenderError = false
    @Volatile
    private var lastMode = -1
    @Volatile
    private var perfOverlayEnabled = false
    @Volatile
    private var currentQuality = initialQuality.coerceIn(0, 2)
    @Volatile
    private var fpsCap30 = initialFpsCap30
    @Volatile
    private var camDist = initialCamDist
    @Volatile
    private var camHeight = initialCamHeight
    @Volatile
    private var camSens = initialCamSens
    @Volatile
    private var camMode = if (initialCamMode == 1) 1 else 0
    private var renderThread: Thread? = null
    private var hudTick = 0

    init {
        holder.addCallback(this)
        isFocusable = true
        keepScreenOn = true
    }

    fun setPerfOverlayEnabled(enabled: Boolean) {
        perfOverlayEnabled = enabled
    }

    fun setCurrentQuality(level: Int) {
        currentQuality = level.coerceIn(0, 2)
    }

    fun setFpsCap30(enabled: Boolean) {
        fpsCap30 = enabled
    }

    fun setCameraConfig(distance: Float, height: Float, sensitivity: Float) {
        camDist = distance
        camHeight = height
        camSens = sensitivity
    }

    fun setCameraMode(mode: Int) {
        camMode = if (mode == 1) 1 else 0
    }

    fun startLoop() {
        if (running || fatalRenderError) return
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

    private fun checkRustPanic() {
        val panicMsg = NativeBridge.nativeTakeLastPanic()
        if (panicMsg.isNotEmpty()) {
            Log.e("DOOM-RUST", panicMsg)
            post { onRustPanic(panicMsg) }
        }
    }

    private fun runLoop() {
        var lastNs = System.nanoTime()
        var perfStartNs = lastNs
        var perfFrames = 0
        var frameSumNs = 0L
        var frameWorstNs = 0L

        while (running && !fatalRenderError) {
            val targetFrameNs = if (fpsCap30) 33_333_333L else 16_666_667L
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

            val frameStartNs = System.nanoTime()
            val mode = NativeBridge.nativeStepAndRenderGpu(dt)
            val frameWorkNs = System.nanoTime() - frameStartNs

            // Negative sentinel means Rust caught a render panic or fatal wgpu error and
            // poisoned/detached the renderer. Stop immediately and show the FIRST error.
            if (mode < 0) {
                fatalRenderError = true
                surfaceReady = false
                running = false
                checkRustPanic()
                break
            }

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

            // Refresh HUD readout & check for caught Rust panics ~6 times/sec
            hudTick++
            if (hudTick >= 10) {
                hudTick = 0
                val stats = NativeBridge.nativeGetHudStats()
                post { onHudUpdate(stats) }
                checkRustPanic()
            }

            // Extended performance overlay (off by default; zero extra overhead when disabled)
            if (perfOverlayEnabled) {
                perfFrames++
                frameSumNs += frameWorkNs
                if (frameWorkNs > frameWorstNs) frameWorstNs = frameWorkNs
                val elapsedWindowNs = System.nanoTime() - perfStartNs
                if (elapsedWindowNs >= 500_000_000L) {
                    val fps = ((perfFrames * 1_000_000_000L) / elapsedWindowNs).toInt()
                    val avgMs = (frameSumNs.toFloat() / perfFrames.coerceAtLeast(1)) / 1_000_000.0f
                    val worstMs = frameWorstNs / 1_000_000.0f
                    val rt = Runtime.getRuntime()
                    val javaMb = ((rt.totalMemory() - rt.freeMemory()) / (1024L * 1024L)).toInt()
                    val nativeMb = (Debug.getNativeHeapAllocatedSize() / (1024L * 1024L)).toInt()
                    val drawCalls = NativeBridge.nativeGetDrawCalls()
                    val triangles = NativeBridge.nativeGetTriangles()

                    perfFrames = 0
                    frameSumNs = 0L
                    frameWorstNs = 0L
                    perfStartNs = System.nanoTime()
                    post { onPerfUpdate(fps, avgMs, worstMs, javaMb, nativeMb, drawCalls, triangles) }
                }
            } else {
                // Keep window counters clean so enabling overlay starts fresh
                perfFrames = 0
                frameSumNs = 0L
                frameWorstNs = 0L
                perfStartNs = now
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
        if (fatalRenderError) {
            checkRustPanic()
            return
        }
        val frame = holder.surfaceFrame
        val w = frame.width().coerceAtLeast(1)
        val h = frame.height().coerceAtLeast(1)
        val status = NativeBridge.nativeAttachSurface(holder.surface, w, h)
        Log.i("DOOM-WGPU", "attachSurface($w x $h) -> $status")
        surfaceReady = !status.startsWith("ERR:")
        if (surfaceReady) {
            NativeBridge.nativeSetQuality(currentQuality)
            NativeBridge.nativeSetCameraConfig(camDist, camHeight, camSens)
            NativeBridge.nativeSetCameraMode(camMode)
            PbrTextureLoader.loadAll(context)
            CharacterLoader.load(context)
        }
        val stats = NativeBridge.nativeGetHudStats()
        post {
            onHudUpdate(if (status.startsWith("ERR:")) status else stats)
        }
        checkRustPanic()
    }

    override fun surfaceChanged(holder: SurfaceHolder, format: Int, width: Int, height: Int) {
        if (fatalRenderError) {
            checkRustPanic()
            return
        }
        if (width > 0 && height > 0) {
            if (!surfaceReady) {
                val status = NativeBridge.nativeAttachSurface(holder.surface, width, height)
                Log.i("DOOM-WGPU", "surfaceChanged attach($width x $height) -> $status")
                surfaceReady = !status.startsWith("ERR:")
                if (surfaceReady) {
                    NativeBridge.nativeSetQuality(currentQuality)
                    NativeBridge.nativeSetCameraConfig(camDist, camHeight, camSens)
                    NativeBridge.nativeSetCameraMode(camMode)
                    PbrTextureLoader.loadAll(context)
                    CharacterLoader.load(context)
                }
            } else {
                NativeBridge.nativeResizeSurface(width, height)
            }
            checkRustPanic()
        }
    }

    override fun surfaceDestroyed(holder: SurfaceHolder) {
        surfaceReady = false
        stopLoop()
        NativeBridge.nativeDetachSurface()
        Log.i("DOOM-WGPU", "detachSurface complete")
        checkRustPanic()
    }
}
