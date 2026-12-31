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
}
