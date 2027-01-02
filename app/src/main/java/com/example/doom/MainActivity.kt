package com.example.doom

import android.os.Bundle
import android.view.ViewGroup
import android.view.WindowManager
import android.widget.FrameLayout
import androidx.appcompat.app.AppCompatActivity
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.WindowInsetsControllerCompat

class MainActivity : AppCompatActivity() {

    private lateinit var audio: DoomAudio
    private lateinit var gameView: DoomGameView
    private lateinit var controlsView: TouchControlsView
    private var showingRustPanicDialog = false

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        // Install uncaught Kotlin exception handler before initializing native code
        CrashReporter.install(this)

        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        applyFullscreen()

        // Initialize Rust engine once per fresh process (handles process-death restore safely)
        NativeBridge.ensureInit(System.currentTimeMillis())

        val savedQuality = SettingsStore.loadQuality(this)
        val savedFpsCap30 = SettingsStore.loadFpsCap30(this)
        val savedCamDist = SettingsStore.loadCameraDistance(this)
        val savedCamHeight = SettingsStore.loadCameraHeight(this)
        val savedCamSens = SettingsStore.loadCameraSensitivity(this)
        val savedCamMode = SettingsStore.loadCameraMode(this)
        NativeBridge.nativeSetCameraConfig(savedCamDist, savedCamHeight, savedCamSens)
        NativeBridge.nativeSetCameraMode(savedCamMode)

        audio = DoomAudio(this)
        controlsView = TouchControlsView(this, audio).apply {
            setInitialSettings(savedQuality, savedFpsCap30)
            setInitialCameraSettings(savedCamDist, savedCamHeight, savedCamSens)
            setInitialCameraMode(savedCamMode)
        }
        gameView = DoomGameView(
            this,
            audio,
            initialQuality = savedQuality,
            initialFpsCap30 = savedFpsCap30,
            initialCamDist = savedCamDist,
            initialCamHeight = savedCamHeight,
            initialCamSens = savedCamSens,
            initialCamMode = savedCamMode,
            onModeChanged = { mode -> controlsView.setGameMode(mode) },
            onHudUpdate = { stats -> controlsView.setHudText(stats) },
            onPerfUpdate = { fps, avgMs, worstMs, javaMb, nativeMb, drawCalls, triangles ->
                controlsView.setPerfStats(fps, avgMs, worstMs, javaMb, nativeMb, drawCalls, triangles)
            },
            onRustPanic = { detail ->
                if (!showingRustPanicDialog) {
                    showingRustPanicDialog = true
                    CrashReporter.saveCrashReport(
                        context = this,
                        source = "Rust Panic (caught at JNI boundary)",
                        threadName = "DoomWgpuRenderThread",
                        detail = detail
                    )
                    val report = CrashReporter.readPendingCrash(this) ?: detail
                    CrashReporter.showReportDialog(this, report, title = "Rust Engine Panic Caught")
                }
            }
        )
        controlsView.onPerfToggled = { enabled ->
            gameView.setPerfOverlayEnabled(enabled)
        }
        controlsView.onQualityChanged = { level ->
            SettingsStore.saveQuality(this, level)
            gameView.setCurrentQuality(level)
        }
        controlsView.onFpsCapToggled = { cap30 ->
            SettingsStore.saveFpsCap30(this, cap30)
            gameView.setFpsCap30(cap30)
        }
        controlsView.onCameraConfigChanged = { dist, height, sens ->
            SettingsStore.saveCameraConfig(this, dist, height, sens)
            gameView.setCameraConfig(dist, height, sens)
        }
        controlsView.onCameraModeToggled = { mode ->
            SettingsStore.saveCameraMode(this, mode)
            gameView.setCameraMode(mode)
        }

        val root = FrameLayout(this).apply {
            setBackgroundColor(android.graphics.Color.BLACK)
            layoutParams = ViewGroup.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.MATCH_PARENT
            )
            addView(gameView)
            addView(controlsView)
        }
        setContentView(root)

        // If the previous session crashed, offer Copy/Share without auto-uploading
        val pendingCrash = CrashReporter.readPendingCrash(this)
        if (pendingCrash != null) {
            CrashReporter.showReportDialog(this, pendingCrash)
        }
    }

    override fun onResume() {
        super.onResume()
        applyFullscreen()
        audio.resume()
        gameView.startLoop()
        controlsView.setGameMode(NativeBridge.nativeGetMode())
    }

    override fun onPause() {
        controlsView.clearHeldControls()
        NativeBridge.nativePauseIfPlaying()
        gameView.stopLoop()
        audio.pause()
        super.onPause()
    }

    override fun onDestroy() {
        gameView.stopLoop()
        audio.release()
        super.onDestroy()
    }

    override fun onWindowFocusChanged(hasFocus: Boolean) {
        super.onWindowFocusChanged(hasFocus)
        if (hasFocus) applyFullscreen()
    }

    private fun applyFullscreen() {
        WindowCompat.setDecorFitsSystemWindows(window, false)
        val controller = WindowInsetsControllerCompat(window, window.decorView)
        controller.systemBarsBehavior =
            WindowInsetsControllerCompat.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE
        controller.hide(WindowInsetsCompat.Type.systemBars())
    }
}
