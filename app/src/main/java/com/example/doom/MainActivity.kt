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

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        applyFullscreen()

        // Initialize Rust engine once per fresh process (handles process-death restore safely)
        NativeBridge.ensureInit(System.currentTimeMillis())

        audio = DoomAudio(this)
        controlsView = TouchControlsView(this, audio)
        gameView = DoomGameView(
            this,
            audio,
            onModeChanged = { mode -> controlsView.setGameMode(mode) },
            onHudUpdate = { stats -> controlsView.setHudText(stats) },
            onFpsUpdate = { fps -> controlsView.setDebugFps(fps) }
        )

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
