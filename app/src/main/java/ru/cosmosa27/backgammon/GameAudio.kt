package ru.cosmosa27.backgammon

import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import kotlin.math.PI
import kotlin.math.exp
import kotlin.math.sin

/**
 * Лёгкий автономный аудиодвижок без сетевых запросов и сторонних библиотек.
 * Создаёт тихую фоновую эмбиент-музыку и короткие Foley-подобные эффекты.
 */
class GameAudio {
    companion object {
        private const val RATE = 22050
        private const val BLOCK = 1024
        private const val TWO_PI = 2.0 * PI
    }

    @Volatile private var enabled = true
    @Volatile private var running = false
    @Volatile private var cursor = 0L
    @Volatile private var diceAt = -1L
    @Volatile private var moveAt = -1L
    @Volatile private var winAt = -1L

    private var track: AudioTrack? = null
    private var worker: Thread? = null

    @Synchronized
    fun setEnabled(value: Boolean) {
        enabled = value
        if (value) start() else stop()
    }

    @Synchronized
    fun start() {
        if (!enabled || running) return
        try {
            val minBytes = AudioTrack.getMinBufferSize(
                RATE, AudioFormat.CHANNEL_OUT_MONO, AudioFormat.ENCODING_PCM_16BIT
            )
            if (minBytes <= 0) return
            val audioAttributes = AudioAttributes.Builder()
                .setUsage(AudioAttributes.USAGE_GAME)
                .setContentType(AudioAttributes.CONTENT_TYPE_MUSIC)
                .build()
            val audioFormat = AudioFormat.Builder()
                .setSampleRate(RATE)
                .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                .build()
            val created = AudioTrack.Builder()
                .setAudioAttributes(audioAttributes)
                .setAudioFormat(audioFormat)
                .setBufferSizeInBytes(maxOf(minBytes * 2, BLOCK * 4))
                .setTransferMode(AudioTrack.MODE_STREAM)
                .build()
            if (created.state != AudioTrack.STATE_INITIALIZED) {
                created.release()
                return
            }
            track = created
            running = true
            created.play()
            worker = Thread({ render(created) }, "CosmosGameAudio").apply {
                priority = Thread.NORM_PRIORITY
                start()
            }
        } catch (_: Throwable) {
            running = false
            track?.release()
            track = null
        }
    }

    private fun render(output: AudioTrack) {
        val samples = ShortArray(BLOCK)
        while (running) {
            for (i in samples.indices) {
                val frame = cursor++
                val time = frame.toDouble() / RATE
                var value = ambient(time)
                val diceElapsed = frame - diceAt
                if (diceElapsed in 0 until (RATE * 1.42).toLong()) {
                    value += diceSound(diceElapsed)
                }
                val moveElapsed = frame - moveAt
                if (moveElapsed in 0 until (RATE * 0.38).toLong()) {
                    value += moveSound(moveElapsed)
                }
                val winElapsed = frame - winAt
                if (winElapsed in 0 until (RATE * 1.05).toLong()) {
                    value += winSound(winElapsed)
                }
                samples[i] = (value.coerceIn(-0.92, 0.92) * 32767.0).toInt().toShort()
            }
            if (!running) break
            try {
                val written = output.write(samples, 0, samples.size)
                if (written < 0) break
            } catch (_: Throwable) {
                break
            }
        }
    }

    // Тихий медленный аккордовый фон с редкими мягкими нотами.
    private fun ambient(t: Double): Double {
        val chords = arrayOf(
            doubleArrayOf(146.83, 174.61, 220.00),
            doubleArrayOf(116.54, 146.83, 174.61),
            doubleArrayOf(87.31, 130.81, 174.61),
            doubleArrayOf(130.81, 164.81, 196.00)
        )
        val section = (t / 12.0).toInt() % chords.size
        val local = t % 12.0
        val swell = 0.72 + 0.28 * sin(TWO_PI * t / 17.0)
        var pad = 0.0
        for ((index, frequency) in chords[section].withIndex()) {
            val phase = TWO_PI * frequency * t + index * 0.7
            pad += sin(phase) * 0.55 + sin(phase * 2.0) * 0.10
        }
        val noteIndex = ((t / 3.0).toInt() + section) % 3
        val noteFrequency = chords[section][noteIndex] * 2.0
        val noteTime = t % 3.0
        val pluck = sin(TWO_PI * noteFrequency * noteTime) * exp(-noteTime * 2.1) * 0.10
        val fade = (local / 1.2).coerceIn(0.0, 1.0) *
            ((12.0 - local) / 1.2).coerceIn(0.0, 1.0)
        return (pad * 0.018 + pluck) * swell * (0.72 + 0.28 * fade)
    }

    // Стаканчик: частая дрожь в начале, затем разреженные удары и перекат кубиков.
    private fun diceSound(elapsed: Long): Double {
        val seconds = elapsed.toDouble() / RATE
        val noise = noiseAt(elapsed + 173L)
        val rattleEnvelope = exp(-seconds * 2.35)
        val rolling = noise * rattleEnvelope * (if (seconds < 0.42) 0.16 else 0.095)
        val interval = (RATE * if (seconds < 0.42) 0.052 else 0.105).toLong().coerceAtLeast(1L)
        val within = (elapsed % interval).toDouble() / RATE
        val pulse = if (within < 0.020) {
            val strength = 0.20 + ((elapsed / interval) % 3L) * 0.035
            sin(TWO_PI * (185.0 + ((elapsed / interval) % 5L) * 31.0) * within) *
                exp(-within * 175.0) * strength * rattleEnvelope
        } else 0.0
        val cup = if (seconds < 0.30) noiseAt(elapsed * 3L + 991L) *
            exp(-seconds * 8.0) * 0.075 else 0.0
        return rolling + pulse + cup
    }

    // Короткое сухое шуршание поверхности и мягкий деревянный контакт в конце.
    private fun moveSound(elapsed: Long): Double {
        val seconds = elapsed.toDouble() / RATE
        val scrapeEnvelope = exp(-seconds * 9.0)
        val scrape = noiseAt(elapsed + 811L) * scrapeEnvelope *
            (if (seconds < 0.20) 0.105 else 0.0)
        val contact = if (seconds < 0.035) {
            sin(TWO_PI * 118.0 * seconds) * exp(-seconds * 125.0) * 0.16
        } else if (seconds in 0.19..0.25) {
            sin(TWO_PI * 92.0 * (seconds - 0.19)) *
                exp(-(seconds - 0.19) * 95.0) * 0.105
        } else 0.0
        return scrape + contact
    }

    private fun winSound(elapsed: Long): Double {
        val seconds = elapsed.toDouble() / RATE
        val notes = doubleArrayOf(392.0, 493.88, 587.33)
        var result = 0.0
        for (i in notes.indices) {
            val start = i * 0.16
            val age = seconds - start
            if (age >= 0.0) {
                result += sin(TWO_PI * notes[i] * age) * exp(-age * 3.4) * 0.075
            }
        }
        return result
    }

    private fun noiseAt(value: Long): Double {
        var x = value * 6364136223846793005L + 1442695040888963407L
        x = (x xor (x ushr 21)) * 3202034522624059733L
        x = x xor (x ushr 29)
        return ((x ushr 40).toInt() / 8388608.0) - 1.0
    }

    fun playDice() {
        if (enabled) diceAt = cursor
    }

    fun playMove() {
        if (enabled) moveAt = cursor
    }

    fun playWin() {
        if (enabled) winAt = cursor
    }

    @Synchronized
    fun stop() {
        if (!running && track == null) return
        running = false
        worker?.interrupt()
        try { worker?.join(250) } catch (_: InterruptedException) { }
        worker = null
        val old = track
        track = null
        try {
            old?.pause()
            old?.flush()
            old?.stop()
        } catch (_: Throwable) { }
        old?.release()
    }

    fun release() {
        stop()
        enabled = false
    }
}
