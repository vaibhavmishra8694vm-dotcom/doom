package com.example.doom

import android.content.Context
import android.util.Log

/**
 * Loads the CC0 realistic rigged player character (`characters/player_soldier.glb`,
 * with embedded PBR base-color textures) from APK assets.
 * Logs any failure and activates the Rust mannequin placeholder without crashing.
 */
object CharacterLoader {
    private const val TAG = "DOOM-CHAR"
    private const val GLB_PATH = "characters/player_soldier.glb"

    fun load(context: Context) {
        val assets = context.assets
        try {
            val glbBytes = assets.open(GLB_PATH).use { it.readBytes() }
            if (glbBytes.isEmpty()) {
                throw IllegalStateException("empty GLB asset")
            }
            val status = NativeBridge.nativeUploadCharacter(glbBytes, ByteArray(0))
            if (status.startsWith("ERR:")) {
                Log.e(TAG, "Rust character loader rejected '$GLB_PATH': $status")
            } else {
                Log.i(TAG, "Loaded player character '$GLB_PATH' (${glbBytes.size} B, embedded textures)")
            }
        } catch (e: Exception) {
            val msg = "Failed to open '$GLB_PATH': ${e.message}"
            Log.e(TAG, msg)
            NativeBridge.nativeSetCharacterPlaceholder(msg)
        }
    }
}
