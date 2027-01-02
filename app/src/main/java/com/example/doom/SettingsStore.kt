package com.example.doom

import android.content.Context
import android.util.Log

/**
 * Persists user graphics settings in SharedPreferences, falling back safely to
 * defaults (`Medium` quality, 30 FPS cap off) on any missing or corrupt entry.
 */
object SettingsStore {
    private const val PREFS_NAME = "doom_settings"
    private const val KEY_QUALITY = "quality_preset"
    private const val KEY_FPS_CAP_30 = "fps_cap_30"
    private const val DEFAULT_QUALITY = 1 // Medium

    fun loadQuality(context: Context): Int {
        return try {
            val prefs = context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
            val raw = prefs.all[KEY_QUALITY]?.toString().orEmpty()
            val parsed = NativeBridge.nativeParseQuality(raw)
            if (parsed in 0..2) parsed else DEFAULT_QUALITY
        } catch (t: Throwable) {
            Log.w("DOOM-SETTINGS", "Corrupt quality setting; resetting to Medium", t)
            saveQuality(context, DEFAULT_QUALITY)
            DEFAULT_QUALITY
        }
    }

    fun saveQuality(context: Context, level: Int) {
        val safe = if (level in 0..2) level else DEFAULT_QUALITY
        val label = when (safe) {
            0 -> "low"
            2 -> "high"
            else -> "medium"
        }
        try {
            context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
                .edit()
                .putString(KEY_QUALITY, label)
                .apply()
        } catch (t: Throwable) {
            Log.w("DOOM-SETTINGS", "Failed to save quality setting", t)
        }
    }

    fun loadFpsCap30(context: Context): Boolean {
        return try {
            val prefs = context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
            when (val raw = prefs.all[KEY_FPS_CAP_30]) {
                is Boolean -> raw
                is Number -> raw.toInt() == 30 || raw.toInt() == 1
                is String -> raw.trim().lowercase().let { it == "30" || it == "true" || it == "1" }
                else -> false
            }
        } catch (t: Throwable) {
            Log.w("DOOM-SETTINGS", "Corrupt FPS cap setting; resetting to off", t)
            saveFpsCap30(context, false)
            false
        }
    }

    fun saveFpsCap30(context: Context, enabled: Boolean) {
        try {
            context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
                .edit()
                .putBoolean(KEY_FPS_CAP_30, enabled)
                .apply()
        } catch (t: Throwable) {
            Log.w("DOOM-SETTINGS", "Failed to save FPS cap setting", t)
        }
    }

    const val DEFAULT_CAM_DISTANCE = 2.45f
    const val DEFAULT_CAM_HEIGHT = 0.92f
    const val DEFAULT_CAM_SENSITIVITY = 1.00f
    private const val KEY_CAM_DIST = "cam_distance"
    private const val KEY_CAM_HEIGHT = "cam_height"
    private const val KEY_CAM_SENS = "cam_sensitivity"

    private fun loadClampedFloat(context: Context, key: String, min: Float, max: Float, def: Float): Float {
        return try {
            val prefs = context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
            val raw = prefs.all[key]
            val parsed = when (raw) {
                is Number -> raw.toFloat()
                is String -> raw.trim().toFloatOrNull()
                else -> null
            }
            if (parsed != null && parsed.isFinite()) parsed.coerceIn(min, max) else def
        } catch (t: Throwable) {
            Log.w("DOOM-SETTINGS", "Corrupt $key setting; resetting to $def", t)
            def
        }
    }

    fun loadCameraDistance(context: Context): Float =
        loadClampedFloat(context, KEY_CAM_DIST, 1.2f, 4.5f, DEFAULT_CAM_DISTANCE)

    fun loadCameraHeight(context: Context): Float =
        loadClampedFloat(context, KEY_CAM_HEIGHT, 0.55f, 1.80f, DEFAULT_CAM_HEIGHT)

    fun loadCameraSensitivity(context: Context): Float =
        loadClampedFloat(context, KEY_CAM_SENS, 0.25f, 2.50f, DEFAULT_CAM_SENSITIVITY)

    fun saveCameraConfig(context: Context, distance: Float, height: Float, sensitivity: Float) {
        val d = if (distance.isFinite()) distance.coerceIn(1.2f, 4.5f) else DEFAULT_CAM_DISTANCE
        val h = if (height.isFinite()) height.coerceIn(0.55f, 1.80f) else DEFAULT_CAM_HEIGHT
        val s = if (sensitivity.isFinite()) sensitivity.coerceIn(0.25f, 2.50f) else DEFAULT_CAM_SENSITIVITY
        try {
            context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
                .edit()
                .putFloat(KEY_CAM_DIST, d)
                .putFloat(KEY_CAM_HEIGHT, h)
                .putFloat(KEY_CAM_SENS, s)
                .apply()
        } catch (t: Throwable) {
            Log.w("DOOM-SETTINGS", "Failed to save camera settings", t)
        }
    }

    private const val KEY_CAM_MODE = "camera_mode"

    fun loadCameraMode(context: Context): Int {
        return try {
            val prefs = context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
            val raw = prefs.all[KEY_CAM_MODE]?.toString().orEmpty()
            val parsed = NativeBridge.nativeParseCameraMode(raw)
            if (parsed == 1) 1 else 0
        } catch (t: Throwable) {
            Log.w("DOOM-SETTINGS", "Corrupt camera_mode setting; resetting to 3P", t)
            saveCameraMode(context, 0)
            0
        }
    }

    fun saveCameraMode(context: Context, mode: Int) {
        val label = if (mode == 1) "1p" else "3p"
        try {
            context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
                .edit()
                .putString(KEY_CAM_MODE, label)
                .apply()
        } catch (t: Throwable) {
            Log.w("DOOM-SETTINGS", "Failed to save camera_mode setting", t)
        }
    }
}
