package ru.cosmosa27.backgammon

import android.content.Context
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.MediaPlayer
import android.os.Handler
import android.os.Looper
import kotlin.math.PI
import kotlin.math.exp
import kotlin.math.sin

/** Music has its own switch; local game effects and victory sound are always enabled. */
class GameAudio(context: Context) {
    companion object {
        private const val RATE = 22050
        private const val BLOCK = 1024
        private const val TWO_PI = 2.0 * PI
    }

    private val appContext = context.applicationContext
    private val mainHandler = Handler(Looper.getMainLooper())
    @Volatile private var musicEnabled = true
    @Volatile private var effectsEnabled = true
    @Volatile private var active = false
    @Volatile private var running = false
    @Volatile private var cursor = 0L
    @Volatile private var winAt = -1L
    @Volatile private var released = false
    private var worker: Thread? = null
    private var winTrack: android.media.AudioTrack? = null
    private var musicPlayer: MediaPlayer? = null
    private var dicePlayer: MediaPlayer? = null
    private var piecePlayer: MediaPlayer? = null

    init {
        musicPlayer = MediaPlayer.create(appContext, R.raw.inner_dialogue)?.apply {
            isLooping = true
            setVolume(0.38f, 0.38f)
            setAudioAttributes(AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_GAME)
                .setContentType(AudioAttributes.CONTENT_TYPE_MUSIC).build())
        }
        dicePlayer = createEffectPlayer(R.raw.dice_roll)
        piecePlayer = createEffectPlayer(R.raw.wooden)
    }

    private fun createEffectPlayer(resourceId: Int): MediaPlayer? =
        MediaPlayer.create(appContext, resourceId)?.apply {
            setAudioAttributes(AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_GAME)
                .setContentType(AudioAttributes.CONTENT_TYPE_SONIFICATION).build())
            setOnCompletionListener { try { it.seekTo(0) } catch (_: Throwable) { } }
        }

    private fun playEffect(player: MediaPlayer?) {
        if (player == null || !active || released || !effectsEnabled) return
        try {
            if (player.isPlaying) player.pause()
            player.seekTo(0)
            player.start()
        } catch (_: Throwable) { }
    }

    @Synchronized
    fun setMusicEnabled(value: Boolean) {
        musicEnabled = value
        mainHandler.post {
            if (!active || released) return@post
            try {
                if (value) musicPlayer?.let { if (!it.isPlaying) it.start() }
                else if (musicPlayer?.isPlaying == true) musicPlayer?.pause()
            } catch (_: Throwable) { }
        }
    }

    @Synchronized
    fun setEffectsEnabled(value: Boolean) {
        effectsEnabled = value
    }

    @Synchronized
    fun start() {
        if (released) return
        active = true
        if (musicEnabled) try { musicPlayer?.let { if (!it.isPlaying) it.start() } } catch (_: Throwable) { }
        if (running) return
        try {
            val minBytes = android.media.AudioTrack.getMinBufferSize(
                RATE, AudioFormat.CHANNEL_OUT_MONO, AudioFormat.ENCODING_PCM_16BIT)
            if (minBytes <= 0) return
            val attributes = AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_GAME)
                .setContentType(AudioAttributes.CONTENT_TYPE_MUSIC).build()
            val format = AudioFormat.Builder().setSampleRate(RATE).setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                .setEncoding(AudioFormat.ENCODING_PCM_16BIT).build()
            val created = android.media.AudioTrack.Builder().setAudioAttributes(attributes).setAudioFormat(format)
                .setBufferSizeInBytes(maxOf(minBytes * 2, BLOCK * 4))
                .setTransferMode(android.media.AudioTrack.MODE_STREAM).build()
            if (created.state != android.media.AudioTrack.STATE_INITIALIZED) { created.release(); return }
            winTrack = created
            running = true
            created.play()
            worker = Thread({ renderWinSound(created) }, "CosmosWinSound").apply {
                priority = Thread.NORM_PRIORITY
                start()
            }
        } catch (_: Throwable) {
            running = false
            winTrack?.release()
            winTrack = null
        }
    }

    private fun renderWinSound(output: android.media.AudioTrack) {
        val samples = ShortArray(BLOCK)
        while (running) {
            for (i in samples.indices) {
                val frame = cursor++
                val elapsed = frame - winAt
                val value = if (elapsed in 0 until (RATE * 1.05).toLong()) winSound(elapsed) else 0.0
                samples[i] = (value.coerceIn(-0.92, 0.92) * 32767.0).toInt().toShort()
            }
            if (!running) break
            try { if (output.write(samples, 0, samples.size) < 0) break } catch (_: Throwable) { break }
        }
    }

    private fun winSound(elapsed: Long): Double {
        val seconds = elapsed.toDouble() / RATE
        val notes = doubleArrayOf(392.0, 493.88, 587.33)
        var result = 0.0
        for (i in notes.indices) {
            val age = seconds - i * 0.16
            if (age >= 0.0) result += sin(TWO_PI * notes[i] * age) * exp(-age * 3.4) * 0.075
        }
        return result
    }

    fun playDice() { mainHandler.post { playEffect(dicePlayer) } }
    fun playMove() { mainHandler.post { playEffect(piecePlayer) } }
    fun playWin() { if (active && !released && effectsEnabled) winAt = cursor }

    @Synchronized
    fun stop() {
        active = false
        if (running || winTrack != null) {
            running = false
            worker?.interrupt()
            try { worker?.join(250) } catch (_: InterruptedException) { }
            worker = null
            val old = winTrack
            winTrack = null
            try { old?.pause(); old?.flush(); old?.stop() } catch (_: Throwable) { }
            old?.release()
        }
        mainHandler.post {
            try { if (musicPlayer?.isPlaying == true) musicPlayer?.pause() } catch (_: Throwable) { }
            try { if (dicePlayer?.isPlaying == true) dicePlayer?.pause() } catch (_: Throwable) { }
            try { if (piecePlayer?.isPlaying == true) piecePlayer?.pause() } catch (_: Throwable) { }
        }
    }

    fun release() {
        stop()
        released = true
        mainHandler.post {
            try { musicPlayer?.release() } catch (_: Throwable) { }
            try { dicePlayer?.release() } catch (_: Throwable) { }
            try { piecePlayer?.release() } catch (_: Throwable) { }
            musicPlayer = null
            dicePlayer = null
            piecePlayer = null
        }
    }
}
