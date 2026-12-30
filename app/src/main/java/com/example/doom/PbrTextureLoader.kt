package com.example.doom

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.util.Log
import java.nio.ByteBuffer

/**
 * Loads the CC0 PBR texture sets (`ground`, `concrete`, `brick`, `metal` x
 * `albedo`, `normal`, `roughness`, `ao`) from APK `assets/pbr/`.
 *
 * - Prefers compressed ASTC 6x6 full mip chains (`.pbmip`) when supported by the GPU.
 * - Falls back to decoding `.jpg` via Android's built-in `BitmapFactory` into RGBA8.
 * - Logs the exact asset name and triggers the magenta-checker fallback on any failure.
 */
object PbrTextureLoader {
    private const val TAG = "DOOM-PBR"
    private val MATERIALS = arrayOf("ground", "concrete", "brick", "metal")
    private val MAPS = arrayOf("albedo", "normal", "roughness", "ao")

    fun loadAll(context: Context) {
        val useAstc = NativeBridge.nativeUsesAstc()
        val assets = context.assets
        var loaded = 0
        var failed = 0

        for ((matIdx, matName) in MATERIALS.withIndex()) {
            for ((slotIdx, mapName) in MAPS.withIndex()) {
                if (useAstc) {
                    val path = "pbr/$matName/$mapName.pbmip"
                    try {
                        val bytes = assets.open(path).use { it.readBytes() }
                        if (bytes.isEmpty()) {
                            throw IllegalStateException("empty asset")
                        }
                        NativeBridge.nativeUploadPbrAstc(matIdx, slotIdx, bytes)
                        loaded++
                    } catch (e: Exception) {
                        Log.e(TAG, "Failed to load ASTC texture '$path': ${e.message}")
                        NativeBridge.nativeMarkPbrMissing(matIdx, slotIdx)
                        failed++
                    }
                } else {
                    val path = "pbr/$matName/$mapName.jpg"
                    try {
                        val opts = BitmapFactory.Options().apply {
                            inPreferredConfig = Bitmap.Config.ARGB_8888
                            inScaled = false
                            inPremultiplied = false
                        }
                        val bmp = assets.open(path).use { stream ->
                            BitmapFactory.decodeStream(stream, null, opts)
                        } ?: throw IllegalStateException("BitmapFactory returned null")
                        val argbBmp = if (bmp.config != Bitmap.Config.ARGB_8888) {
                            bmp.copy(Bitmap.Config.ARGB_8888, false).also { bmp.recycle() }
                        } else {
                            bmp
                        }
                        val w = argbBmp.width
                        val h = argbBmp.height
                        val buf = ByteBuffer.allocateDirect(w * h * 4)
                        argbBmp.copyPixelsToBuffer(buf)
                        argbBmp.recycle()
                        val rgba = ByteArray(w * h * 4)
                        buf.rewind()
                        buf.get(rgba)
                        NativeBridge.nativeUploadPbrRgba(matIdx, slotIdx, w, h, rgba)
                        loaded++
                    } catch (e: Exception) {
                        Log.e(TAG, "Failed to load fallback texture '$path': ${e.message}")
                        NativeBridge.nativeMarkPbrMissing(matIdx, slotIdx)
                        failed++
                    }
                }
            }
        }

        NativeBridge.nativeFinalizePbrTextures()
        Log.i(TAG, "Loaded PBR textures (astc=$useAstc): ok=$loaded missing=$failed")
    }
}
