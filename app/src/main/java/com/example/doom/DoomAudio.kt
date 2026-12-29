package com.example.doom

import android.content.Context
import android.media.AudioAttributes
import android.media.SoundPool
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.PI
import kotlin.math.max
import kotlin.math.sin
import kotlin.random.Random

/**
 * Procedural SoundPool synthesizer playing all 19 SoundEvent IDs emitted by Rust `src/audio.rs`.
 */
class DoomAudio(context: Context) {
    private val sampleRate = 22050
    private val soundPool: SoundPool
    private val soundIds = IntArray(20)
    @Volatile
    var muted: Boolean = false

    init {
        val attrs = AudioAttributes.Builder()
            .setUsage(AudioAttributes.USAGE_GAME)
            .setContentType(AudioAttributes.CONTENT_TYPE_SONIFICATION)
            .build()
        soundPool = SoundPool.Builder()
            .setMaxStreams(8)
            .setAudioAttributes(attrs)
            .build()

        val sfxDir = File(context.cacheDir, "doom_sfx").apply { mkdirs() }
        // Synthesize all 19 SoundEvent IDs matching src/audio.rs
        val recipes: Map<Int, ShortArray> = mapOf(
            1 to mix(noise(0.24f, 0.7f, 1), tone(180f, 42f, 0.22f, Wave.SAW, 0.5f)),          // ShotgunFire
            2 to mix(noise(0.08f, 0.4f, 2), tone(460f, 140f, 0.07f, Wave.SQUARE, 0.35f)),      // RifleFire
            3 to tone(880f, 220f, 0.12f, Wave.SAW, 0.4f),                                      // PlasmaFire
            4 to mix(noise(0.32f, 0.65f, 4), tone(140f, 36f, 0.34f, Wave.TRI, 0.55f)),         // RocketFire
            5 to mix(noise(0.45f, 0.85f, 5), tone(120f, 26f, 0.42f, Wave.SAW, 0.6f)),          // Explosion
            6 to tone(260f, 140f, 0.08f, Wave.SQUARE, 0.35f),                                  // EnemyHurt
            7 to tone(200f, 52f, 0.24f, Wave.SAW, 0.45f),                                      // EnemyDie
            8 to tone(160f, 68f, 0.18f, Wave.SAW, 0.5f),                                       // PlayerHurt
            9 to tone(440f, 680f, 0.14f, Wave.SINE, 0.4f),                                     // PickupHealth
            10 to tone(520f, 740f, 0.11f, Wave.TRI, 0.35f),                                    // PickupAmmo
            11 to tone(380f, 880f, 0.28f, Wave.SINE, 0.45f),                                   // PickupRelic
            12 to tone(180f, 260f, 0.22f, Wave.TRI, 0.35f),                                    // DoorOpen
            13 to mix(tone(220f, 660f, 0.52f, Wave.SAW, 0.45f), noise(0.3f, 0.45f, 13)),       // PortalSeal
            14 to tone(330f, 880f, 0.45f, Wave.TRI, 0.45f),                                    // LevelUp
            15 to mix(noise(0.14f, 0.35f, 15), tone(320f, 110f, 0.12f, Wave.SINE, 0.35f)),     // Dash
            16 to tone(420f, 560f, 0.06f, Wave.SQUARE, 0.25f),                                 // WeaponSwitch
            17 to noise(0.03f, 0.14f, 17),                                                     // Footstep
            18 to tone(180f, 120f, 0.05f, Wave.SQUARE, 0.25f),                                 // EmptyClick
            19 to tone(98f, 42f, 0.65f, Wave.SAW, 0.65f)                                       // BossRoar
        )

        for ((id, samples) in recipes) {
            val file = File(sfxDir, "sfx_$id.wav")
            writeWav(file, samples, sampleRate)
            soundIds[id] = soundPool.load(file.absolutePath, 1)
        }
    }

    fun play(eventId: Int) {
        if (muted || eventId <= 0 || eventId >= soundIds.size) return
        val sid = soundIds[eventId]
        if (sid != 0) {
            val vol = if (eventId == 17) 0.22f else 0.78f
            soundPool.play(sid, vol, vol, 1, 0, 1.0f)
        }
    }

    fun pause() {
        soundPool.autoPause()
    }

    fun resume() {
        soundPool.autoResume()
    }

    fun release() {
        soundPool.release()
    }

    private enum class Wave { SINE, SQUARE, SAW, TRI }

    private fun tone(startHz: Float, endHz: Float, durSec: Float, wave: Wave, gain: Float): ShortArray {
        val count = max(1, (sampleRate * durSec).toInt())
        val out = ShortArray(count)
        var phase = 0.0
        for (i in 0 until count) {
            val t = i.toFloat() / count
            val freq = startHz + (endHz - startHz) * t
            phase += freq.toDouble() / sampleRate
            val frac = phase - phase.toLong()
            val raw = when (wave) {
                Wave.SINE -> sin(frac * 2.0 * PI)
                Wave.SQUARE -> if (frac < 0.5) 1.0 else -1.0
                Wave.SAW -> frac * 2.0 - 1.0
                Wave.TRI -> 1.0 - 4.0 * kotlin.math.abs(frac - 0.5)
            }
            val env = (1.0 - t) * (1.0 - t * 0.35)
            out[i] = (raw * env * gain * Short.MAX_VALUE).toInt().coerceIn(Short.MIN_VALUE.toInt(), Short.MAX_VALUE.toInt()).toShort()
        }
        return out
    }

    private fun noise(durSec: Float, gain: Float, seed: Int): ShortArray {
        val count = max(1, (sampleRate * durSec).toInt())
        val out = ShortArray(count)
        val rng = Random(seed * 9973)
        for (i in 0 until count) {
            val t = i.toFloat() / count
            val env = (1.0 - t) * (1.0 - t)
            val raw = rng.nextDouble(-1.0, 1.0)
            out[i] = (raw * env * gain * Short.MAX_VALUE).toInt().coerceIn(Short.MIN_VALUE.toInt(), Short.MAX_VALUE.toInt()).toShort()
        }
        return out
    }

    private fun mix(a: ShortArray, b: ShortArray): ShortArray {
        val len = max(a.size, b.size)
        val out = ShortArray(len)
        for (i in 0 until len) {
            val sa = if (i < a.size) a[i].toInt() else 0
            val sb = if (i < b.size) b[i].toInt() else 0
            out[i] = ((sa + sb) * 0.72f).toInt().coerceIn(Short.MIN_VALUE.toInt(), Short.MAX_VALUE.toInt()).toShort()
        }
        return out
    }

    private fun writeWav(file: File, pcm: ShortArray, rate: Int) {
        val dataSize = pcm.size * 2
        val header = ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN).apply {
            put("RIFF".toByteArray(Charsets.US_ASCII))
            putInt(36 + dataSize)
            put("WAVE".toByteArray(Charsets.US_ASCII))
            put("fmt ".toByteArray(Charsets.US_ASCII))
            putInt(16)
            putShort(1) // PCM
            putShort(1) // mono
            putInt(rate)
            putInt(rate * 2)
            putShort(2) // block align
            putShort(16) // bits per sample
            put("data".toByteArray(Charsets.US_ASCII))
            putInt(dataSize)
        }
        val body = ByteBuffer.allocate(dataSize).order(ByteOrder.LITTLE_ENDIAN)
        for (s in pcm) body.putShort(s)
        FileOutputStream(file).use { out ->
            out.write(header.array())
            out.write(body.array())
        }
    }
}
