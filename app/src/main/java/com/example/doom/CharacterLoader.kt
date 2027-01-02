package com.example.doom

import android.content.Context
import android.util.Log

/**
 * Loads the CC0 rigged player character (`characters/character-soldier.glb` and its
 * external base-color map `characters/Textures/colormap.png`) from APK assets.
 * Logs any failure and activates the Rust mannequin placeholder without crashing.
 */
object CharacterLoader {
    private const val TAG = "DOOM-CHAR"
    private const val GLB_PATH = "characters/character-soldier.glb"
    private const val TEX_PATH = "characters/Textures/colormap.png"

    fun load(context: Context) {
        val assets = context.assets
        try {
            val glbBytes = assets.open(GLB_PATH).use { it.readBytes() }
            if (glbBytes.isEmpty()) {
                throw IllegalStateException("empty GLB asset")
            }
            val texBytes = try {
                assets.open(TEX_PATH).use { it.readBytes() }
            } catch (e: Exception) {
                Log.w(TAG, "Failed to load character texture '$TEX_PATH': ${e.message}")
                ByteArray(0)
            }
            val status = NativeBridge.nativeUploadCharacter(glbBytes, texBytes)
            if (status.startsWith("ERR:")) {
                Log.e(TAG, "Rust character loader rejected '$GLB_PATH': $status")
            } else {
                Log.i(TAG, "Loaded player character '$GLB_PATH' (${glbBytes.size} B, tex=${texBytes.size} B)")
            }
        } catch (e: Exception) {
            val msg = "Failed to open '$GLB_PATH': ${e.message}"
            Log.e(TAG, msg)
            NativeBridge.nativeSetCharacterPlaceholder(msg)
        }
    }
}
