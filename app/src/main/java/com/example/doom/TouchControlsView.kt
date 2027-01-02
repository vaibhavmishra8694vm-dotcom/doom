package com.example.doom

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import android.graphics.Typeface
import android.view.MotionEvent
import android.view.View
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

/**
 * Full multitouch game control overlay:
 * - Left virtual joystick (move / strafe)
 * - Right-side touch drag to aim (yaw & pitch)
 * - Buttons: fire, jump, dash, sprint (toggle), weapons 1-4, map, pause, start/restart, SFX mute
 */
class TouchControlsView(
    context: Context,
    private val audio: DoomAudio
) : View(context) {

    private enum class BtnId {
        FIRE, JUMP, DASH, SPRINT, W1, W2, W3, W4, MAP, PAUSE, START_RESTART, RESUME, SFX, QUALITY, PERF, MAT_VIEW, SHADOW, FPS_CAP, CAM, CAM_MODE, TEST_CRASH
    }

    private data class TouchBtn(
        val id: BtnId,
        val label: String,
        val rect: RectF = RectF(),
        var isCircle: Boolean = false,
        var pressed: Boolean = false,
        var activeHighlight: Boolean = false
    )

    private val buttons = mutableListOf(
        TouchBtn(BtnId.FIRE, "FIRE", isCircle = true),
        TouchBtn(BtnId.JUMP, "JUMP", isCircle = true),
        TouchBtn(BtnId.DASH, "DASH", isCircle = true),
        TouchBtn(BtnId.SPRINT, "SPR"),
        TouchBtn(BtnId.W1, "1"),
        TouchBtn(BtnId.W2, "2"),
        TouchBtn(BtnId.W3, "3"),
        TouchBtn(BtnId.W4, "4"),
        TouchBtn(BtnId.MAP, "MAP"),
        TouchBtn(BtnId.PAUSE, "II"),
        TouchBtn(BtnId.SFX, "SFX"),
        TouchBtn(BtnId.QUALITY, "Q:MED"),
        TouchBtn(BtnId.PERF, "PERF"),
        TouchBtn(BtnId.MAT_VIEW, "M:FIN"),
        TouchBtn(BtnId.SHADOW, "S:ON"),
        TouchBtn(BtnId.FPS_CAP, "60F"),
        TouchBtn(BtnId.CAM, "CAM"),
        TouchBtn(BtnId.CAM_MODE, "3P"),
        TouchBtn(BtnId.START_RESTART, "START"),
        TouchBtn(BtnId.RESUME, "PLAY")
    ).apply {
        if (BuildConfig.DEBUG) {
            add(TouchBtn(BtnId.TEST_CRASH, "CRASH"))
        }
    }

    var onPerfToggled: ((Boolean) -> Unit)? = null
    var onQualityChanged: ((Int) -> Unit)? = null
    var onFpsCapToggled: ((Boolean) -> Unit)? = null
    var onCameraConfigChanged: ((distance: Float, height: Float, sensitivity: Float) -> Unit)? = null
    var onCameraModeToggled: ((Int) -> Unit)? = null

    private var mode: Int = NativeBridge.MODE_TITLE
    private var selectedWeapon: Int = 1
    private var sprintToggled: Boolean = false
    private var qualityLevel: Int = 1 // 0=LOW, 1=MED, 2=HIGH
    private var fpsCap30: Boolean = false
    private var materialView: Int = 0 // 0=FIN, 1=CLR, 2=NRM, 3=RGH, 4=AO
    private var shadowMode: Int = 0 // 0=ON, 1=CSC, 2=OFF
    private var perfEnabled: Boolean = false
    private var camPanelOpen: Boolean = false
    private var cameraMode: Int = 0 // 0=3P, 1=1P
    private var fpRecoilKick: Float = 0f
    private var camDistance: Float = SettingsStore.DEFAULT_CAM_DISTANCE
    private var camHeight: Float = SettingsStore.DEFAULT_CAM_HEIGHT
    private var camSensitivity: Float = SettingsStore.DEFAULT_CAM_SENSITIVITY
    private var camSliderPointerId: Int = MotionEvent.INVALID_POINTER_ID
    private var activeCamSlider: Int = -1 // 0=DIST, 1=HGHT, 2=SENS
    private val camPanelRect = RectF()
    private val camSliderRects = arrayOf(RectF(), RectF(), RectF())
    private val camResetRect = RectF()
    private var perfLine1: String = "-- FPS  AVG --  MAX --"
    private var perfLine2: String = "MEM -- MB  DRAWS --"
    private var hudText: String = "DOOM 3D (HDR)"

    // Step 16: Cached rotating minimap + interactive full map + A* GPS route state
    private var mapStaticData: FloatArray = FloatArray(0)
    private var mapDynamicData: FloatArray = FloatArray(0)
    private var lastMapStaticPollMs: Long = 0L
    private var lastMapDynPollMs: Long = 0L
    private var lastMinimapRenderMs: Long = 0L
    private var lastMinimapPx: Float = -9999f
    private var lastMinimapPy: Float = -9999f
    private var lastMinimapRouteLen: Int = -1
    private val minimapSizePx = 128
    private var minimapBitmap: Bitmap? = null
    private var minimapCanvas: Canvas? = null
    private val minimapClipPath = Path()
    private val minimapRect = RectF()
    private val mapClearRect = RectF()
    private val arrowPath = Path()
    private var mapCenterX: Float = 20f
    private var mapCenterY: Float = 8.5f
    private var mapZoom: Float = 7.5f // pixels per world unit
    private var mapDragActive: Boolean = false
    private var mapMovedDist: Float = 0f
    private var mapLastX: Float = 0f
    private var mapLastY: Float = 0f
    private var mapLastPinchDist: Float = 0f
    private val mapPaint = Paint(Paint.ANTI_ALIAS_FLAG)

    fun setInitialSettings(quality: Int, cap30: Boolean) {
        qualityLevel = quality.coerceIn(0, 2)
        fpsCap30 = cap30
        btn(BtnId.FPS_CAP).activeHighlight = cap30
        invalidate()
    }

    fun setInitialCameraSettings(distance: Float, height: Float, sensitivity: Float) {
        camDistance = distance.coerceIn(1.2f, 4.5f)
        camHeight = height.coerceIn(0.55f, 1.80f)
        camSensitivity = sensitivity.coerceIn(0.25f, 2.50f)
        invalidate()
    }

    fun setInitialCameraMode(mode: Int) {
        cameraMode = if (mode == 1) 1 else 0
        btn(BtnId.CAM_MODE).activeHighlight = (cameraMode == 1)
        invalidate()
    }

    fun setHudText(text: String) {
        if (hudText != text) {
            hudText = text
            invalidate()
        }
    }

    fun setPerfStats(
        fps: Int,
        avgMs: Float,
        worstMs: Float,
        javaMb: Int,
        nativeMb: Int,
        drawCalls: Int,
        triangles: Int
    ) {
        if (!perfEnabled) return
        val triText = if (triangles >= 1000) {
            String.format(java.util.Locale.US, "%.1fk", triangles / 1000.0f)
        } else {
            triangles.toString()
        }
        val next1 = String.format(java.util.Locale.US, "%d FPS  AVG %.1fms  MAX %.1fms", fps, avgMs, worstMs)
        val next2 = "MEM ${javaMb}+${nativeMb}MB  DC $drawCalls  TRI $triText"
        if (perfLine1 != next1 || perfLine2 != next2) {
            perfLine1 = next1
            perfLine2 = next2
            invalidate()
        }
    }

    // Joystick state
    private var joyPointerId: Int = MotionEvent.INVALID_POINTER_ID
    private var joyCenterX = 0f
    private var joyCenterY = 0f
    private var joyKnobX = 0f
    private var joyKnobY = 0f
    private var joyRadius = 0f
    private var joyDx = 0f
    private var joyDy = 0f

    // Right-side look-drag state
    private var aimPointerId: Int = MotionEvent.INVALID_POINTER_ID
    private var aimLastX = 0f
    private var aimLastY = 0f

    // Active button pointers (supports simultaneous multitouch)
    private val pointerButtons = HashMap<Int, BtnId>()

    private val density = resources.displayMetrics.density
    private val lookScale = 1.65f / density.coerceAtLeast(1f)

    private val fillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.FILL }
    private val strokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 2f * density
    }
    private val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(255, 232, 186)
        textAlign = Paint.Align.CENTER
        typeface = Typeface.MONOSPACE
        isFakeBoldText = true
    }

    fun setGameMode(newMode: Int) {
        if (mode != newMode) {
            mode = newMode
            if (newMode != NativeBridge.MODE_PLAYING) {
                clearHeldControls()
            }
            if (newMode == NativeBridge.MODE_WORLD_MAP) {
                pollMapData(forceStatic = true, forceDyn = true)
                if (mapDynamicData.size >= 3) {
                    mapCenterX = mapDynamicData[0]
                    mapCenterY = mapDynamicData[1]
                }
            }
            layoutControls(width, height)
            invalidate()
        }
    }

    fun clearHeldControls() {
        joyPointerId = MotionEvent.INVALID_POINTER_ID
        aimPointerId = MotionEvent.INVALID_POINTER_ID
        camSliderPointerId = MotionEvent.INVALID_POINTER_ID
        activeCamSlider = -1
        joyDx = 0f
        joyDy = 0f
        joyKnobX = joyCenterX
        joyKnobY = joyCenterY
        pointerButtons.clear()
        for (b in buttons) b.pressed = false
        pushKeyMask()
        invalidate()
    }

    override fun onSizeChanged(w: Int, h: Int, oldw: Int, oldh: Int) {
        super.onSizeChanged(w, h, oldw, oldh)
        layoutControls(w, h)
    }

    private fun btn(id: BtnId): TouchBtn = buttons.first { it.id == id }

    private fun layoutControls(w: Int, h: Int) {
        if (w <= 0 || h <= 0) return
        val m = 14f * density
        val wf = w.toFloat()
        val hf = h.toFloat()

        // Left virtual joystick
        joyRadius = min(wf, hf) * 0.165f
        joyCenterX = m + joyRadius + 8f * density
        joyCenterY = hf - m - joyRadius - 10f * density
        if (joyPointerId == MotionEvent.INVALID_POINTER_ID) {
            joyKnobX = joyCenterX
            joyKnobY = joyCenterY
        }

        // Sprint toggle above joystick
        val sprW = 54f * density
        val sprH = 34f * density
        btn(BtnId.SPRINT).rect.set(m, joyCenterY - joyRadius - sprH - 12f * density, m + sprW, joyCenterY - joyRadius - 12f * density)

        // Right-side combat cluster (Fire, Jump, Dash)
        val fireSize = min(wf, hf) * 0.21f
        val fireRight = wf - m
        val fireBottom = hf - m - 8f * density
        btn(BtnId.FIRE).rect.set(fireRight - fireSize, fireBottom - fireSize, fireRight, fireBottom)

        val smallC = min(wf, hf) * 0.135f
        val dashRight = fireRight - fireSize - 12f * density
        btn(BtnId.DASH).rect.set(dashRight - smallC, fireBottom - smallC, dashRight, fireBottom)

        val jumpBottom = fireBottom - fireSize - 12f * density
        btn(BtnId.JUMP).rect.set(fireRight - smallC, jumpBottom - smallC, fireRight, jumpBottom)

        // Weapon selector bar 1-4 (bottom center)
        val wb = 40f * density
        val wh = 34f * density
        val gap = 6f * density
        val totalW = wb * 4 + gap * 3
        val wx0 = (wf - totalW) * 0.5f
        val wy0 = hf - m - wh
        listOf(BtnId.W1, BtnId.W2, BtnId.W3, BtnId.W4).forEachIndexed { idx, id ->
            val x = wx0 + idx * (wb + gap)
            btn(id).rect.set(x, wy0, x + wb, wy0 + wh)
            btn(id).activeHighlight = (selectedWeapon == idx + 1)
        }

        // Top utility strip (avoid covering compass center & minimap corners)
        val topY = 10f * density
        val utilH = 32f * density
        val utilW = 54f * density
        btn(BtnId.SFX).rect.set(m, topY + 42f * density, m + utilW, topY + 42f * density + utilH)
        btn(BtnId.QUALITY).rect.set(m + utilW + gap, topY + 42f * density, m + utilW * 2 + gap, topY + 42f * density + utilH)
        btn(BtnId.PERF).rect.set(m + (utilW + gap) * 2, topY + 42f * density, m + utilW * 3 + gap * 2, topY + 42f * density + utilH)
        btn(BtnId.MAT_VIEW).rect.set(m + (utilW + gap) * 3, topY + 42f * density, m + utilW * 4 + gap * 3, topY + 42f * density + utilH)
        btn(BtnId.SHADOW).rect.set(m + (utilW + gap) * 4, topY + 42f * density, m + utilW * 5 + gap * 4, topY + 42f * density + utilH)
        btn(BtnId.FPS_CAP).rect.set(m + (utilW + gap) * 5, topY + 42f * density, m + utilW * 6 + gap * 5, topY + 42f * density + utilH)
        btn(BtnId.CAM).rect.set(m + utilW + gap, topY + 80f * density, m + utilW * 2 + gap, topY + 80f * density + utilH)
        btn(BtnId.CAM_MODE).rect.set(m + (utilW + gap) * 2, topY + 80f * density, m + utilW * 3 + gap * 2, topY + 80f * density + utilH)

        // Compact translucent Camera Settings panel (shown when CAM is toggled on)
        val panelW = 246f * density
        val panelH = 128f * density
        val panelLeft = m + (utilW + gap) * 3
        val panelTop = topY + 80f * density
        camPanelRect.set(
            panelLeft.coerceAtMost(wf - m - panelW),
            panelTop,
            (panelLeft + panelW).coerceAtMost(wf - m),
            panelTop + panelH
        )
        val trackLeft = camPanelRect.left + 58f * density
        val trackRight = camPanelRect.right - 52f * density
        for (s in 0..2) {
            val cy = camPanelRect.top + (26f + s * 32f) * density
            camSliderRects[s].set(trackLeft, cy - 12f * density, trackRight, cy + 12f * density)
        }
        camResetRect.set(
            camPanelRect.right - 46f * density,
            camPanelRect.bottom - 26f * density,
            camPanelRect.right - 8f * density,
            camPanelRect.bottom - 6f * density
        )

        if (BuildConfig.DEBUG) {
            btn(BtnId.TEST_CRASH).rect.set(m + (utilW + gap) * 6, topY + 42f * density, m + utilW * 7 + gap * 6, topY + 42f * density + utilH)
        }
        btn(BtnId.MAP).rect.set(wf - m - utilW * 2 - gap - 68f * density, topY, wf - m - utilW - gap - 68f * density, topY + utilH)
        btn(BtnId.PAUSE).rect.set(wf - m - utilW - 68f * density, topY, wf - m - 68f * density, topY + utilH)

        // Top-right rotating minimap (fits strictly inside the reserved 68dp corner slot)
        val mmSize = 62f * density
        val mmRight = wf - 8f * density
        val mmTop = 8f * density
        minimapRect.set(mmRight - mmSize, mmTop, mmRight, mmTop + mmSize)
        minimapClipPath.reset()
        minimapClipPath.addOval(minimapRect, Path.Direction.CW)

        // Full map clear-waypoint button (bottom center)
        val clrW = 96f * density
        val clrH = 34f * density
        mapClearRect.set((wf - clrW) * 0.5f, hf - m - clrH, (wf + clrW) * 0.5f, hf - m)

        // Context-sensitive START / RESTART / RESUME buttons
        val cw = 136f * density
        val ch = 46f * density
        when (mode) {
            NativeBridge.MODE_TITLE -> {
                // Keep rect centered low so DOOM logo stays clear
                btn(BtnId.START_RESTART).rect.set((wf - cw) * 0.5f, hf * 0.62f, (wf + cw) * 0.5f, hf * 0.62f + ch)
            }
            NativeBridge.MODE_GAME_OVER -> {
                btn(BtnId.START_RESTART).rect.set((wf - cw) * 0.5f, hf * 0.72f, (wf + cw) * 0.5f, hf * 0.72f + ch)
            }
            NativeBridge.MODE_PAUSED -> {
                btn(BtnId.RESUME).rect.set(wf * 0.5f - cw - 8f * density, hf * 0.64f, wf * 0.5f - 8f * density, hf * 0.64f + ch)
                btn(BtnId.START_RESTART).rect.set(wf * 0.5f + 8f * density, hf * 0.64f, wf * 0.5f + cw + 8f * density, hf * 0.64f + ch)
            }
            NativeBridge.MODE_WORLD_MAP -> {
                btn(BtnId.START_RESTART).rect.set(wf - m - 88f * density, hf - m - 36f * density, wf - m, hf - m)
            }
            else -> {
                // Quick restart icon tucked under SFX on left edge
                btn(BtnId.START_RESTART).rect.set(m, topY + 80f * density, m + utilW, topY + 80f * density + utilH)
            }
        }
    }

    private fun isVisible(id: BtnId): Boolean = when (mode) {
        NativeBridge.MODE_TITLE -> id == BtnId.START_RESTART || id == BtnId.SFX || id == BtnId.QUALITY || id == BtnId.PERF || id == BtnId.MAT_VIEW || id == BtnId.SHADOW || id == BtnId.FPS_CAP || id == BtnId.CAM || id == BtnId.CAM_MODE || (BuildConfig.DEBUG && id == BtnId.TEST_CRASH)
        NativeBridge.MODE_GAME_OVER -> id == BtnId.START_RESTART || id == BtnId.SFX || id == BtnId.QUALITY || id == BtnId.PERF || id == BtnId.MAT_VIEW || id == BtnId.SHADOW || id == BtnId.FPS_CAP || id == BtnId.CAM || id == BtnId.CAM_MODE || (BuildConfig.DEBUG && id == BtnId.TEST_CRASH)
        NativeBridge.MODE_PAUSED -> id == BtnId.RESUME || id == BtnId.START_RESTART || id == BtnId.MAP || id == BtnId.PAUSE || id == BtnId.SFX || id == BtnId.QUALITY || id == BtnId.PERF || id == BtnId.MAT_VIEW || id == BtnId.SHADOW || id == BtnId.FPS_CAP || id == BtnId.CAM || id == BtnId.CAM_MODE || (BuildConfig.DEBUG && id == BtnId.TEST_CRASH)
        NativeBridge.MODE_WORLD_MAP -> id == BtnId.MAP || id == BtnId.PAUSE || id == BtnId.SFX || id == BtnId.QUALITY || id == BtnId.PERF || id == BtnId.MAT_VIEW || id == BtnId.SHADOW || id == BtnId.FPS_CAP || id == BtnId.CAM || id == BtnId.CAM_MODE || (BuildConfig.DEBUG && id == BtnId.TEST_CRASH) || id == BtnId.START_RESTART
        else -> id != BtnId.RESUME
    }

    private fun labelFor(b: TouchBtn): String = when (b.id) {
        BtnId.START_RESTART -> when (mode) {
            NativeBridge.MODE_TITLE -> "START"
            NativeBridge.MODE_PLAYING -> "RST"
            else -> "RESTART"
        }
        BtnId.SFX -> if (audio.muted) "MUTE" else "SFX"
        BtnId.QUALITY -> when (qualityLevel) {
            0 -> "Q:LOW"
            2 -> "Q:HIGH"
            else -> "Q:MED"
        }
        BtnId.FPS_CAP -> if (fpsCap30) "30F" else "60F"
        BtnId.CAM_MODE -> if (cameraMode == 1) "1P" else "3P"
        BtnId.MAT_VIEW -> when (materialView) {
            1 -> "M:CLR"
            2 -> "M:NRM"
            3 -> "M:RGH"
            4 -> "M:AO"
            else -> "M:FIN"
        }
        BtnId.SHADOW -> when (shadowMode) {
            1 -> "S:CSC"
            2 -> "S:OFF"
            else -> "S:ON"
        }
        BtnId.MAP -> if (mode == NativeBridge.MODE_WORLD_MAP) "CLOSE" else "MAP"
        else -> b.label
    }

    private fun hitButton(x: Float, y: Float): TouchBtn? {
        for (i in buttons.indices.reversed()) {
            val b = buttons[i]
            if (!isVisible(b.id)) continue
            if (b.isCircle) {
                val r = b.rect.width() * 0.56f
                if (hypot(x - b.rect.centerX(), y - b.rect.centerY()) <= r) return b
            } else {
                val pad = 4f * density
                if (x >= b.rect.left - pad && x <= b.rect.right + pad &&
                    y >= b.rect.top - pad && y <= b.rect.bottom + pad
                ) return b
            }
        }
        return null
    }

    override fun onTouchEvent(event: MotionEvent): Boolean {
        val action = event.actionMasked
        val idx = event.actionIndex

        when (action) {
            MotionEvent.ACTION_DOWN, MotionEvent.ACTION_POINTER_DOWN -> {
                val pid = event.getPointerId(idx)
                val x = event.getX(idx)
                val y = event.getY(idx)

                val hit = hitButton(x, y)
                if (hit != null) {
                    pointerButtons[pid] = hit.id
                    hit.pressed = true
                    onButtonDown(hit.id)
                } else if (camPanelOpen && camPanelRect.contains(x, y)) {
                    if (camResetRect.contains(x, y)) {
                        camDistance = SettingsStore.DEFAULT_CAM_DISTANCE
                        camHeight = SettingsStore.DEFAULT_CAM_HEIGHT
                        camSensitivity = SettingsStore.DEFAULT_CAM_SENSITIVITY
                        pushCameraConfig()
                    } else {
                        for (s in 0..2) {
                            val r = camSliderRects[s]
                            if (x >= r.left - 8f * density && x <= r.right + 8f * density &&
                                y >= r.top && y <= r.bottom
                            ) {
                                camSliderPointerId = pid
                                activeCamSlider = s
                                updateCamSlider(s, x)
                                break
                            }
                        }
                    }
                } else if (mode == NativeBridge.MODE_PLAYING &&
                    joyPointerId == MotionEvent.INVALID_POINTER_ID &&
                    x < width * 0.42f && y > height * 0.30f
                ) {
                    joyPointerId = pid
                    updateJoystick(x, y)
                } else if (mode == NativeBridge.MODE_WORLD_MAP) {
                    if (mapClearRect.contains(x, y)) {
                        NativeBridge.nativeClearWaypoint()
                        pollMapData(forceStatic = false, forceDyn = true)
                    } else if (event.pointerCount >= 2) {
                        mapLastPinchDist = hypot(
                            event.getX(0) - event.getX(1),
                            event.getY(0) - event.getY(1)
                        ).coerceAtLeast(1f)
                        mapDragActive = false
                    } else {
                        mapDragActive = true
                        mapMovedDist = 0f
                        mapLastX = x
                        mapLastY = y
                    }
                } else if (mode == NativeBridge.MODE_PLAYING && minimapRect.contains(x, y)) {
                    NativeBridge.nativeTriggerAction(NativeBridge.ACTION_MAP)
                } else if (mode == NativeBridge.MODE_PLAYING &&
                    aimPointerId == MotionEvent.INVALID_POINTER_ID &&
                    x >= width * 0.42f
                ) {
                    aimPointerId = pid
                    aimLastX = x
                    aimLastY = y
                }
                pushKeyMask()
                invalidate()
            }

            MotionEvent.ACTION_MOVE -> {
                if (mode == NativeBridge.MODE_WORLD_MAP) {
                    if (event.pointerCount >= 2) {
                        val dist = hypot(
                            event.getX(0) - event.getX(1),
                            event.getY(0) - event.getY(1)
                        ).coerceAtLeast(1f)
                        if (mapLastPinchDist > 1f) {
                            mapZoom = (mapZoom * (dist / mapLastPinchDist)).coerceIn(2.0f, 28.0f)
                        }
                        mapLastPinchDist = dist
                        mapDragActive = false
                        invalidate()
                        return true
                    } else if (mapDragActive) {
                        val dx = event.getX(0) - mapLastX
                        val dy = event.getY(0) - mapLastY
                        mapMovedDist += abs(dx) + abs(dy)
                        mapLastX = event.getX(0)
                        mapLastY = event.getY(0)
                        mapCenterX -= dx / mapZoom
                        mapCenterY -= dy / mapZoom
                        invalidate()
                        return true
                    }
                }
                for (p in 0 until event.pointerCount) {
                    val pid = event.getPointerId(p)
                    val x = event.getX(p)
                    val y = event.getY(p)
                    if (pid == camSliderPointerId && activeCamSlider in 0..2) {
                        updateCamSlider(activeCamSlider, x)
                    } else if (pid == joyPointerId) {
                        updateJoystick(x, y)
                    } else if (pid == aimPointerId) {
                        val dx = (x - aimLastX) * lookScale
                        val dy = (y - aimLastY) * lookScale
                        aimLastX = x
                        aimLastY = y
                        NativeBridge.nativeAddLook(dx, dy)
                    }
                }
                pushKeyMask()
                invalidate()
            }

            MotionEvent.ACTION_UP, MotionEvent.ACTION_POINTER_UP, MotionEvent.ACTION_CANCEL -> {
                if (action == MotionEvent.ACTION_CANCEL) {
                    mapDragActive = false
                    mapLastPinchDist = 0f
                    clearHeldControls()
                } else {
                    val pid = event.getPointerId(idx)
                    val bid = pointerButtons.remove(pid)
                    if (bid != null) {
                        btn(bid).pressed = false
                    }
                    if (mode == NativeBridge.MODE_WORLD_MAP && mapDragActive && bid == null) {
                        if (mapMovedDist < 10f * density) {
                            val sx = event.getX(idx)
                            val sy = event.getY(idx)
                            val wx = mapCenterX + (sx - width * 0.5f) / mapZoom
                            val wy = mapCenterY + (sy - height * 0.5f) / mapZoom
                            NativeBridge.nativeSetWaypoint(wx, wy)
                            pollMapData(forceStatic = false, forceDyn = true)
                        }
                        mapDragActive = false
                    }
                    if (event.pointerCount <= 2) {
                        mapLastPinchDist = 0f
                    }
                    if (pid == camSliderPointerId) {
                        camSliderPointerId = MotionEvent.INVALID_POINTER_ID
                        activeCamSlider = -1
                    }
                    if (pid == joyPointerId) {
                        joyPointerId = MotionEvent.INVALID_POINTER_ID
                        joyDx = 0f
                        joyDy = 0f
                        joyKnobX = joyCenterX
                        joyKnobY = joyCenterY
                    }
                    if (pid == aimPointerId) {
                        aimPointerId = MotionEvent.INVALID_POINTER_ID
                    }
                    pushKeyMask()
                    invalidate()
                }
            }
        }
        return true
    }

    private fun updateCamSlider(index: Int, x: Float) {
        val r = camSliderRects[index]
        val t = ((x - r.left) / r.width().coerceAtLeast(1f)).coerceIn(0f, 1f)
        when (index) {
            0 -> camDistance = 1.2f + t * (4.5f - 1.2f)
            1 -> camHeight = 0.55f + t * (1.80f - 0.55f)
            2 -> camSensitivity = 0.25f + t * (2.50f - 0.25f)
        }
        pushCameraConfig()
    }

    private fun pushCameraConfig() {
        NativeBridge.nativeSetCameraConfig(camDistance, camHeight, camSensitivity)
        onCameraConfigChanged?.invoke(camDistance, camHeight, camSensitivity)
    }

    private fun updateJoystick(x: Float, y: Float) {
        val rawDx = x - joyCenterX
        val rawDy = y - joyCenterY
        val dist = hypot(rawDx, rawDy)
        val clamped = min(dist, joyRadius)
        if (dist > 0.001f) {
            joyKnobX = joyCenterX + (rawDx / dist) * clamped
            joyKnobY = joyCenterY + (rawDy / dist) * clamped
            joyDx = (rawDx / dist) * (clamped / joyRadius)
            joyDy = (rawDy / dist) * (clamped / joyRadius)
        } else {
            joyKnobX = joyCenterX
            joyKnobY = joyCenterY
            joyDx = 0f
            joyDy = 0f
        }
    }

    private fun onButtonDown(id: BtnId) {
        when (id) {
            BtnId.DASH -> NativeBridge.nativeTriggerAction(NativeBridge.ACTION_DASH)
            BtnId.SPRINT -> {
                sprintToggled = !sprintToggled
                btn(BtnId.SPRINT).activeHighlight = sprintToggled
            }
            BtnId.W1 -> selectWeapon(1, NativeBridge.ACTION_WEAPON_1)
            BtnId.W2 -> selectWeapon(2, NativeBridge.ACTION_WEAPON_2)
            BtnId.W3 -> selectWeapon(3, NativeBridge.ACTION_WEAPON_3)
            BtnId.W4 -> selectWeapon(4, NativeBridge.ACTION_WEAPON_4)
            BtnId.MAP -> NativeBridge.nativeTriggerAction(NativeBridge.ACTION_MAP)
            BtnId.PAUSE -> NativeBridge.nativeTriggerAction(NativeBridge.ACTION_PAUSE)
            BtnId.RESUME -> NativeBridge.nativeTriggerAction(NativeBridge.ACTION_CONFIRM)
            BtnId.START_RESTART -> {
                if (mode == NativeBridge.MODE_TITLE || mode == NativeBridge.MODE_GAME_OVER) {
                    NativeBridge.nativeTriggerAction(NativeBridge.ACTION_CONFIRM)
                } else {
                    NativeBridge.nativeRestart()
                }
            }
            BtnId.SFX -> {
                audio.muted = !audio.muted
                btn(BtnId.SFX).activeHighlight = audio.muted
            }
            BtnId.QUALITY -> {
                qualityLevel = (qualityLevel + 1) % 3
                NativeBridge.nativeSetQuality(qualityLevel)
                onQualityChanged?.invoke(qualityLevel)
                hudText = NativeBridge.nativeGetHudStats()
            }
            BtnId.FPS_CAP -> {
                fpsCap30 = !fpsCap30
                btn(BtnId.FPS_CAP).activeHighlight = fpsCap30
                onFpsCapToggled?.invoke(fpsCap30)
            }
            BtnId.CAM -> {
                camPanelOpen = !camPanelOpen
                btn(BtnId.CAM).activeHighlight = camPanelOpen
            }
            BtnId.CAM_MODE -> {
                cameraMode = if (cameraMode == 1) 0 else 1
                btn(BtnId.CAM_MODE).activeHighlight = (cameraMode == 1)
                NativeBridge.nativeSetCameraMode(cameraMode)
                onCameraModeToggled?.invoke(cameraMode)
            }
            BtnId.PERF -> {
                perfEnabled = !perfEnabled
                btn(BtnId.PERF).activeHighlight = perfEnabled
                onPerfToggled?.invoke(perfEnabled)
            }
            BtnId.MAT_VIEW -> {
                materialView = (materialView + 1) % 5
                btn(BtnId.MAT_VIEW).activeHighlight = (materialView != 0)
                NativeBridge.nativeSetMaterialView(materialView)
                hudText = NativeBridge.nativeGetHudStats()
            }
            BtnId.SHADOW -> {
                shadowMode = (shadowMode + 1) % 3
                btn(BtnId.SHADOW).activeHighlight = (shadowMode != 0)
                NativeBridge.nativeSetShadowMode(shadowMode)
                hudText = NativeBridge.nativeGetHudStats()
            }
            BtnId.TEST_CRASH -> {
                if (BuildConfig.DEBUG) {
                    throw RuntimeException("Test crash triggered from debug CRASH button")
                }
            }
            BtnId.FIRE, BtnId.JUMP -> Unit // continuous via key mask
        }
    }

    private fun selectWeapon(slot: Int, action: Int) {
        selectedWeapon = slot
        NativeBridge.nativeTriggerAction(action)
        listOf(BtnId.W1, BtnId.W2, BtnId.W3, BtnId.W4).forEachIndexed { idx, id ->
            btn(id).activeHighlight = (idx + 1 == slot)
        }
    }

    private fun pushKeyMask() {
        var mask = 0
        val dead = 0.22f
        if (joyDy < -dead) mask = mask or NativeBridge.KEY_FORWARD
        if (joyDy > dead) mask = mask or NativeBridge.KEY_BACKWARD
        if (joyDx < -dead) mask = mask or NativeBridge.KEY_STRAFE_LEFT
        if (joyDx > dead) mask = mask or NativeBridge.KEY_STRAFE_RIGHT
        if (btn(BtnId.FIRE).pressed) mask = mask or NativeBridge.KEY_FIRE
        if (btn(BtnId.JUMP).pressed) mask = mask or NativeBridge.KEY_JUMP
        if (sprintToggled) mask = mask or NativeBridge.KEY_SPRINT
        NativeBridge.nativeSetKeys(mask)
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)

        // Compact Phase 1 status pill (shows active wgpu backend: Vulkan or GLES)
        textPaint.textSize = 11f * density
        fillPaint.color = Color.argb(145, 16, 10, 12)
        val pillW = (textPaint.measureText(hudText).coerceAtLeast(180f * density)) + 20f * density
        val hudRect = RectF(14f * density, 10f * density, 14f * density + pillW.coerceAtMost(width * 0.65f), 38f * density)
        canvas.drawRoundRect(hudRect, 5f * density, 5f * density, fillPaint)
        strokePaint.color = Color.argb(175, 220, 108, 48)
        canvas.drawRoundRect(hudRect, 5f * density, 5f * density, strokePaint)
        val prevAlign = textPaint.textAlign
        textPaint.textAlign = Paint.Align.LEFT
        val hy = hudRect.centerY() - (textPaint.descent() + textPaint.ascent()) * 0.5f
        canvas.drawText(hudText, hudRect.left + 10f * density, hy, textPaint)
        textPaint.textAlign = prevAlign

        // Toggleable performance overlay extending the existing FPS pill (off by default)
        if (perfEnabled) {
            textPaint.textSize = 10.5f * density
            val w1 = textPaint.measureText(perfLine1)
            val w2 = textPaint.measureText(perfLine2)
            val pw = maxOf(w1, w2) + 16f * density
            val ph = 36f * density
            val topEdge = 76f * density
            val perfRect = RectF(width - pw - 14f * density, topEdge, width - 14f * density, topEdge + ph)
            fillPaint.color = Color.argb(170, 14, 10, 14)
            canvas.drawRoundRect(perfRect, 5f * density, 5f * density, fillPaint)
            strokePaint.color = Color.argb(210, 120, 232, 148)
            canvas.drawRoundRect(perfRect, 5f * density, 5f * density, strokePaint)
            val prevColor = textPaint.color
            val prevAlignPerf = textPaint.textAlign
            textPaint.color = Color.rgb(138, 255, 168)
            textPaint.textAlign = Paint.Align.RIGHT
            val rx = perfRect.right - 8f * density
            val line1Y = perfRect.top + 14.5f * density
            val line2Y = perfRect.top + 28.5f * density
            canvas.drawText(perfLine1, rx, line1Y, textPaint)
            textPaint.color = Color.rgb(186, 224, 255)
            canvas.drawText(perfLine2, rx, line2Y, textPaint)
            textPaint.color = prevColor
            textPaint.textAlign = prevAlignPerf
        }

        // Mode banners while GPU UI pass is not built yet
        when (mode) {
            NativeBridge.MODE_TITLE -> {
                textPaint.textSize = 44f * density
                canvas.drawText("DOOM 3D", width * 0.5f, height * 0.38f, textPaint)
                textPaint.textSize = 14f * density
                canvas.drawText("STEP 1: 3D BUILDINGS & STREET PROPS", width * 0.5f, height * 0.46f, textPaint)
            }
            NativeBridge.MODE_PAUSED -> {
                textPaint.textSize = 32f * density
                canvas.drawText("PAUSED", width * 0.5f, height * 0.44f, textPaint)
            }
            NativeBridge.MODE_GAME_OVER -> {
                textPaint.textSize = 36f * density
                canvas.drawText("YOU DIED", width * 0.5f, height * 0.44f, textPaint)
            }
            NativeBridge.MODE_WORLD_MAP -> {
                drawFullWorldMap(canvas)
            }
        }

        // Draw virtual joystick, crosshair, minimap & optional 1P placeholder weapon only during active gameplay
        if (mode == NativeBridge.MODE_PLAYING) {
            drawRotatingMinimap(canvas)
            if (cameraMode == 1) {
                val firing = btn(BtnId.FIRE).pressed
                val targetKick = if (firing) 1f else 0f
                fpRecoilKick += (targetKick - fpRecoilKick) * 0.35f
                val kickY = fpRecoilKick * 12f * density
                val wcx = width * 0.56f
                val wby = height.toFloat() + kickY
                val bodyW = 64f * density
                val barrelW = 28f * density
                val bodyH = 128f * density
                // Receiver / grip
                fillPaint.color = Color.argb(235, 38, 42, 48)
                canvas.drawRoundRect(
                    wcx - bodyW * 0.5f, wby - bodyH * 0.65f,
                    wcx + bodyW * 0.5f, wby + 8f * density,
                    6f * density, 6f * density, fillPaint
                )
                // Barrel pointing toward crosshair center
                fillPaint.color = Color.argb(245, 62, 68, 76)
                canvas.drawRoundRect(
                    wcx - barrelW * 0.5f - 8f * density, wby - bodyH * 1.18f,
                    wcx + barrelW * 0.5f - 8f * density, wby - bodyH * 0.50f,
                    4f * density, 4f * density, fillPaint
                )
                strokePaint.color = Color.argb(180, 140, 150, 165)
                canvas.drawRoundRect(
                    wcx - barrelW * 0.5f - 8f * density, wby - bodyH * 1.18f,
                    wcx + barrelW * 0.5f - 8f * density, wby - bodyH * 0.50f,
                    4f * density, 4f * density, strokePaint
                )
                if (firing) {
                    fillPaint.color = Color.argb(210, 255, 196, 72)
                    canvas.drawCircle(wcx - 8f * density, wby - bodyH * 1.24f, 18f * density, fillPaint)
                    postInvalidateDelayed(33L)
                } else if (fpRecoilKick > 0.02f) {
                    postInvalidateDelayed(33L)
                }
            }

            val cx = width * 0.5f
            val cy = height * 0.5f
            val arm = 8f * density
            strokePaint.color = Color.argb(215, 244, 248, 224)
            canvas.drawLine(cx - arm, cy, cx - arm * 0.3f, cy, strokePaint)
            canvas.drawLine(cx + arm * 0.3f, cy, cx + arm, cy, strokePaint)
            canvas.drawLine(cx, cy - arm, cx, cy - arm * 0.3f, strokePaint)
            canvas.drawLine(cx, cy + arm * 0.3f, cx, cy + arm, strokePaint)

            fillPaint.color = Color.argb(95, 22, 12, 14)
            canvas.drawCircle(joyCenterX, joyCenterY, joyRadius, fillPaint)
            strokePaint.color = Color.argb(175, 220, 108, 48)
            canvas.drawCircle(joyCenterX, joyCenterY, joyRadius, strokePaint)

            // Knob
            fillPaint.color = if (joyPointerId != MotionEvent.INVALID_POINTER_ID) {
                Color.argb(200, 255, 138, 46)
            } else {
                Color.argb(150, 168, 92, 54)
            }
            canvas.drawCircle(joyKnobX, joyKnobY, joyRadius * 0.36f, fillPaint)
            strokePaint.color = Color.argb(220, 255, 220, 140)
            canvas.drawCircle(joyKnobX, joyKnobY, joyRadius * 0.36f, strokePaint)
        }

        // Draw visible buttons
        for (b in buttons) {
            if (!isVisible(b.id)) continue
            val isFire = b.id == BtnId.FIRE
            val isPrimary = b.id == BtnId.START_RESTART || b.id == BtnId.RESUME
            val bgAlpha = if (b.pressed) 215 else if (isPrimary) 195 else 125
            fillPaint.color = when {
                isFire -> if (b.pressed) Color.argb(230, 255, 76, 32) else Color.argb(155, 184, 38, 28)
                b.activeHighlight -> Color.argb(190, 198, 92, 34)
                isPrimary -> Color.argb(bgAlpha, 148, 46, 24)
                else -> Color.argb(bgAlpha, 26, 16, 18)
            }
            strokePaint.color = when {
                b.pressed || b.activeHighlight -> Color.argb(245, 255, 220, 102)
                isFire || isPrimary -> Color.argb(225, 255, 136, 54)
                else -> Color.argb(165, 172, 102, 66)
            }

            if (b.isCircle) {
                val r = b.rect.width() * 0.5f
                canvas.drawCircle(b.rect.centerX(), b.rect.centerY(), r, fillPaint)
                canvas.drawCircle(b.rect.centerX(), b.rect.centerY(), r, strokePaint)
            } else {
                val cr = 6f * density
                canvas.drawRoundRect(b.rect, cr, cr, fillPaint)
                canvas.drawRoundRect(b.rect, cr, cr, strokePaint)
            }

            val label = labelFor(b)
            textPaint.textSize = when {
                isFire -> 15f * density
                isPrimary -> 14f * density
                else -> 11f * density
            }
            val ty = b.rect.centerY() - (textPaint.descent() + textPaint.ascent()) * 0.5f
            canvas.drawText(label, b.rect.centerX(), ty, textPaint)
        }

        // Translucent Camera Settings panel (DIST / HGHT / SENS)
        if (camPanelOpen) {
            fillPaint.color = Color.argb(205, 16, 12, 16)
            canvas.drawRoundRect(camPanelRect, 8f * density, 8f * density, fillPaint)
            strokePaint.color = Color.argb(215, 255, 168, 76)
            canvas.drawRoundRect(camPanelRect, 8f * density, 8f * density, strokePaint)

            val labels = arrayOf("DIST", "HGHT", "SENS")
            val vals = floatArrayOf(camDistance, camHeight, camSensitivity)
            val mins = floatArrayOf(1.2f, 0.55f, 0.25f)
            val maxs = floatArrayOf(4.5f, 1.80f, 2.50f)

            textPaint.textSize = 10.5f * density
            val prevAlignCam = textPaint.textAlign
            for (s in 0..2) {
                val r = camSliderRects[s]
                val cy = r.centerY()
                val frac = ((vals[s] - mins[s]) / (maxs[s] - mins[s])).coerceIn(0f, 1f)
                val knobX = r.left + r.width() * frac
                val textY = cy - (textPaint.descent() + textPaint.ascent()) * 0.5f

                textPaint.textAlign = Paint.Align.LEFT
                canvas.drawText(labels[s], camPanelRect.left + 10f * density, textY, textPaint)

                // Track
                fillPaint.color = Color.argb(180, 62, 48, 46)
                val th = 3f * density
                canvas.drawRoundRect(RectF(r.left, cy - th, r.right, cy + th), th, th, fillPaint)

                // Active fill
                fillPaint.color = Color.argb(230, 255, 146, 48)
                canvas.drawRoundRect(RectF(r.left, cy - th, knobX, cy + th), th, th, fillPaint)

                // Thumb
                fillPaint.color = Color.rgb(255, 232, 172)
                canvas.drawCircle(knobX, cy, 7f * density, fillPaint)

                textPaint.textAlign = Paint.Align.RIGHT
                canvas.drawText(
                    String.format(java.util.Locale.US, "%.2f", vals[s]),
                    camPanelRect.right - 10f * density,
                    textY,
                    textPaint
                )
            }

            // Reset button
            fillPaint.color = Color.argb(190, 92, 40, 28)
            canvas.drawRoundRect(camResetRect, 4f * density, 4f * density, fillPaint)
            strokePaint.color = Color.argb(200, 255, 168, 76)
            canvas.drawRoundRect(camResetRect, 4f * density, 4f * density, strokePaint)
            textPaint.textAlign = Paint.Align.CENTER
            textPaint.textSize = 9.5f * density
            val ry = camResetRect.centerY() - (textPaint.descent() + textPaint.ascent()) * 0.5f
            canvas.drawText("RST", camResetRect.centerX(), ry, textPaint)
            textPaint.textAlign = prevAlignCam
        }
    }

    private fun pollMapData(forceStatic: Boolean, forceDyn: Boolean) {
        val now = android.os.SystemClock.uptimeMillis()
        if (forceStatic || mapStaticData.isEmpty() || now - lastMapStaticPollMs >= 1500L) {
            mapStaticData = NativeBridge.nativeGetMapStaticData()
            lastMapStaticPollMs = now
        }
        if (forceDyn || mapDynamicData.isEmpty() || now - lastMapDynPollMs >= 100L) {
            mapDynamicData = NativeBridge.nativeGetMapDynamicData()
            lastMapDynPollMs = now
        }
    }

    private fun drawMapGeometry(
        canvas: Canvas,
        cx: Float,
        cy: Float,
        centerX: Float,
        centerY: Float,
        scale: Float,
        showWaypoint: Boolean
    ) {
        val stat = mapStaticData
        if (stat.isNotEmpty()) {
            var idx = 0
            val edgeCount = stat[idx++].toInt()
            // Roads
            mapPaint.style = Paint.Style.STROKE
            mapPaint.strokeCap = Paint.Cap.ROUND
            mapPaint.color = Color.rgb(92, 96, 108)
            var ei = 0
            while (ei < edgeCount && idx + 4 < stat.size) {
                val x1 = cx + (stat[idx++] - centerX) * scale
                val y1 = cy + (stat[idx++] - centerY) * scale
                val x2 = cx + (stat[idx++] - centerX) * scale
                val y2 = cy + (stat[idx++] - centerY) * scale
                val w = stat[idx++]
                mapPaint.strokeWidth = max(2f, w * scale)
                canvas.drawLine(x1, y1, x2, y2, mapPaint)
                ei++
            }
            // Buildings
            if (idx < stat.size) {
                val bldgCount = stat[idx++].toInt()
                mapPaint.style = Paint.Style.FILL
                mapPaint.color = Color.rgb(162, 118, 92)
                var bi = 0
                while (bi < bldgCount && idx + 1 < stat.size) {
                    val tx = stat[idx++]
                    val ty = stat[idx++]
                    val sx = cx + (tx - centerX) * scale
                    val sy = cy + (ty - centerY) * scale
                    canvas.drawRect(sx, sy, sx + max(1.5f, scale), sy + max(1.5f, scale), mapPaint)
                    bi++
                }
            }
        }

        // GPS A* route polyline & waypoint marker
        val dyn = mapDynamicData
        if (dyn.size >= 7) {
            val hasWp = dyn[3] > 0.5f
            val wx = dyn[4]
            val wy = dyn[5]
            val routeLen = dyn[6].toInt()
            if (routeLen >= 2 && dyn.size >= 7 + routeLen * 2) {
                mapPaint.style = Paint.Style.STROKE
                mapPaint.strokeCap = Paint.Cap.ROUND
                mapPaint.strokeJoin = Paint.Join.ROUND
                mapPaint.strokeWidth = max(2.5f, 0.7f * scale).coerceAtMost(8f * density)
                mapPaint.color = Color.rgb(48, 224, 255)
                var i = 0
                var prevX = cx + (dyn[7] - centerX) * scale
                var prevY = cy + (dyn[8] - centerY) * scale
                while (i + 1 < routeLen) {
                    val nx = cx + (dyn[7 + (i + 1) * 2] - centerX) * scale
                    val ny = cy + (dyn[7 + (i + 1) * 2 + 1] - centerY) * scale
                    canvas.drawLine(prevX, prevY, nx, ny, mapPaint)
                    prevX = nx
                    prevY = ny
                    i++
                }
            }
            if (showWaypoint && hasWp) {
                val sx = cx + (wx - centerX) * scale
                val sy = cy + (wy - centerY) * scale
                mapPaint.style = Paint.Style.FILL
                mapPaint.color = Color.rgb(255, 196, 48)
                canvas.drawCircle(sx, sy, 5.5f * density, mapPaint)
                mapPaint.style = Paint.Style.STROKE
                mapPaint.strokeWidth = 1.8f * density
                mapPaint.color = Color.rgb(255, 72, 48)
                canvas.drawCircle(sx, sy, 9f * density, mapPaint)
            }
        }
    }

    private fun redrawMinimapCache(px: Float, py: Float, routeLen: Int, nowMs: Long) {
        val bmp = minimapBitmap ?: Bitmap.createBitmap(minimapSizePx, minimapSizePx, Bitmap.Config.ARGB_8888).also {
            minimapBitmap = it
            minimapCanvas = Canvas(it)
        }
        val c = minimapCanvas ?: return
        c.drawColor(Color.rgb(20, 22, 28))
        val half = minimapSizePx * 0.5f
        val mmScale = 2.6f // world units -> cached bitmap pixels (~49 unit diameter)
        drawMapGeometry(c, half, half, px, py, mmScale, showWaypoint = true)
        lastMinimapPx = px
        lastMinimapPy = py
        lastMinimapRouteLen = routeLen
        lastMinimapRenderMs = nowMs
    }

    private fun drawPlayerArrow(canvas: Canvas, cx: Float, cy: Float, r: Float, angleDeg: Float) {
        canvas.save()
        canvas.translate(cx, cy)
        canvas.rotate(angleDeg)
        arrowPath.reset()
        arrowPath.moveTo(0f, -r)
        arrowPath.lineTo(r * 0.7f, r * 0.8f)
        arrowPath.lineTo(0f, r * 0.35f)
        arrowPath.lineTo(-r * 0.7f, r * 0.8f)
        arrowPath.close()
        mapPaint.style = Paint.Style.FILL
        mapPaint.color = Color.rgb(108, 255, 148)
        canvas.drawPath(arrowPath, mapPaint)
        mapPaint.style = Paint.Style.STROKE
        mapPaint.strokeWidth = 1.2f * density
        mapPaint.color = Color.rgb(16, 32, 22)
        canvas.drawPath(arrowPath, mapPaint)
        canvas.restore()
    }

    private fun drawRotatingMinimap(canvas: Canvas) {
        pollMapData(forceStatic = false, forceDyn = false)
        val dyn = mapDynamicData
        if (dyn.size < 7) return
        val px = dyn[0]
        val py = dyn[1]
        val yaw = dyn[2]
        val routeLen = dyn[6].toInt()
        val now = android.os.SystemClock.uptimeMillis()

        // Cheap cached bitmap update: only redraw when player moves >= 0.8u, route changes, or >= 150ms elapsed.
        val moved = hypot(px - lastMinimapPx, py - lastMinimapPy)
        if (minimapBitmap == null || moved >= 0.8f || routeLen != lastMinimapRouteLen || now - lastMinimapRenderMs >= 150L) {
            redrawMinimapCache(px, py, routeLen, now)
        }

        val bmp = minimapBitmap ?: return
        val cx = minimapRect.centerX()
        val cy = minimapRect.centerY()
        val rotDeg = -(Math.toDegrees(yaw.toDouble()).toFloat() + 90f)

        canvas.save()
        canvas.clipPath(minimapClipPath)
        fillPaint.color = Color.argb(210, 18, 20, 26)
        canvas.drawOval(minimapRect, fillPaint)
        canvas.rotate(rotDeg, cx, cy)
        val drawHalf = minimapRect.width() * 0.72f
        canvas.drawBitmap(bmp, null, RectF(cx - drawHalf, cy - drawHalf, cx + drawHalf, cy + drawHalf), null)
        canvas.restore()

        // Fixed forward-pointing player arrow at minimap center
        drawPlayerArrow(canvas, cx, cy, 5.5f * density, 0f)

        // Minimap border ring
        strokePaint.color = Color.argb(220, 198, 178, 128)
        canvas.drawOval(minimapRect, strokePaint)
    }

    private fun drawFullWorldMap(canvas: Canvas) {
        pollMapData(forceStatic = false, forceDyn = false)
        fillPaint.color = Color.argb(228, 14, 16, 22)
        canvas.drawRect(0f, 0f, width.toFloat(), height.toFloat(), fillPaint)

        val cx = width * 0.5f
        val cy = height * 0.5f
        drawMapGeometry(canvas, cx, cy, mapCenterX, mapCenterY, mapZoom, showWaypoint = true)

        val dyn = mapDynamicData
        if (dyn.size >= 3) {
            val px = cx + (dyn[0] - mapCenterX) * mapZoom
            val py = cy + (dyn[1] - mapCenterY) * mapZoom
            val deg = Math.toDegrees(dyn[2].toDouble()).toFloat() + 90f
            drawPlayerArrow(canvas, px, py, 8f * density, deg)
        }

        // Header & hints
        val prevAlign = textPaint.textAlign
        textPaint.textAlign = Paint.Align.CENTER
        textPaint.textSize = 14f * density
        textPaint.color = Color.rgb(255, 214, 102)
        canvas.drawText("WORLD MAP  •  DRAG PAN  •  PINCH ZOOM  •  TAP WAYPOINT", cx, 26f * density, textPaint)

        // Clear waypoint button
        val hasWp = dyn.size >= 4 && dyn[3] > 0.5f
        fillPaint.color = if (hasWp) Color.argb(200, 128, 42, 32) else Color.argb(120, 48, 48, 56)
        canvas.drawRoundRect(mapClearRect, 6f * density, 6f * density, fillPaint)
        strokePaint.color = if (hasWp) Color.rgb(255, 164, 96) else Color.argb(120, 140, 140, 150)
        canvas.drawRoundRect(mapClearRect, 6f * density, 6f * density, strokePaint)
        textPaint.textSize = 11f * density
        textPaint.color = if (hasWp) Color.WHITE else Color.argb(150, 200, 200, 210)
        val cty = mapClearRect.centerY() - (textPaint.descent() + textPaint.ascent()) * 0.5f
        canvas.drawText("CLEAR WP", mapClearRect.centerX(), cty, textPaint)
        textPaint.textAlign = prevAlign
    }
}
