package com.example.doom

import android.view.Surface

/**
 * JNI bridge to the Rust DOOM open-world engine (`libdoom.so`, Phase 1 wgpu 3D renderer).
 */
object NativeBridge {
    const val KEY_FORWARD = 1 shl 0
    const val KEY_BACKWARD = 1 shl 1
    const val KEY_STRAFE_LEFT = 1 shl 2
    const val KEY_STRAFE_RIGHT = 1 shl 3
    const val KEY_TURN_LEFT = 1 shl 4
    const val KEY_TURN_RIGHT = 1 shl 5
    const val KEY_FIRE = 1 shl 6
    const val KEY_SPRINT = 1 shl 7
    const val KEY_JUMP = 1 shl 8

    const val ACTION_CONFIRM = 1
    const val ACTION_DASH = 2
    const val ACTION_INTERACT = 3
    const val ACTION_PAUSE = 4
    const val ACTION_MAP = 5
    const val ACTION_RESTART = 6
    const val ACTION_WEAPON_1 = 7
    const val ACTION_WEAPON_2 = 8
    const val ACTION_WEAPON_3 = 9
    const val ACTION_WEAPON_4 = 10

    const val MODE_TITLE = 0
    const val MODE_PLAYING = 1
    const val MODE_WORLD_MAP = 2
    const val MODE_PAUSED = 3
    const val MODE_GAME_OVER = 4

    @Volatile
    private var initialized = false

    init {
        System.loadLibrary("doom")
    }

    @Synchronized
    fun ensureInit(seed: Long) {
        if (!initialized) {
            nativeInit(seed)
            initialized = true
        }
    }

    external fun nativeInit(seed: Long)
    external fun nativeAttachSurface(surface: Surface, width: Int, height: Int): String
    external fun nativeResizeSurface(width: Int, height: Int)
    external fun nativeDetachSurface()
    external fun nativeWidth(): Int
    external fun nativeHeight(): Int
    external fun nativeSetKeys(mask: Int)
    external fun nativeTriggerAction(action: Int)
    external fun nativeAddLook(dx: Float, dy: Float)
    external fun nativePauseIfPlaying()
    external fun nativeRestart()
    external fun nativeStepAndRenderGpu(dt: Float): Int
    external fun nativePopSound(): Int
    external fun nativeGetMode(): Int
    external fun nativeSetQuality(level: Int)
    external fun nativeGetQuality(): Int
    external fun nativeParseQuality(raw: String): Int
    external fun nativeGetDrawCalls(): Int
    external fun nativeGetTriangles(): Int
    external fun nativeSetWaypoint(wx: Float, wy: Float)
    external fun nativeClearWaypoint()
    external fun nativeGetMapStaticData(): FloatArray
    external fun nativeGetMapDynamicData(): FloatArray
    external fun nativeUsesAstc(): Boolean
    external fun nativeUploadPbrAstc(mat: Int, slot: Int, data: ByteArray)
    external fun nativeUploadPbrRgba(mat: Int, slot: Int, width: Int, height: Int, data: ByteArray)
    external fun nativeMarkPbrMissing(mat: Int, slot: Int)
    external fun nativeFinalizePbrTextures()
    external fun nativeSetMaterialView(mode: Int)
    external fun nativeGetMaterialView(): Int
    external fun nativeSetShadowMode(mode: Int)
    external fun nativeGetShadowMode(): Int
    external fun nativeUploadCharacter(glbData: ByteArray, texData: ByteArray): String
    external fun nativeSetCharacterPlaceholder(reason: String)
    external fun nativeSetCameraConfig(distance: Float, height: Float, sensitivity: Float)
    external fun nativeSetCameraMode(mode: Int)
    external fun nativeParseCameraMode(raw: String): Int
    external fun nativeTakeLastPanic(): String
    external fun nativeGetHudStats(): String
}
