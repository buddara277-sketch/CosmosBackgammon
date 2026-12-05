package ru.cosmosa27.backgammon

import android.content.Context
import android.media.AudioAttributes
import android.media.AudioFormat
import kotlin.math.PI
import kotlin.math.exp
import kotlin.math.sin
import android.media.MediaPlayer
import android.os.Handler
import android.os.Looper
import java.io.File
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.URL

/**
 * Встроенная фоновая музыка зациклена через MediaPlayer.
 * Короткие эффекты кубиков и шашек остаются отдельными звуками SFXMint CC0.
 * Мелодия победы по-прежнему синтезируется локально.
 */
class GameAudio(context: Context) {
    companion object {
        private const val RATE = 22050
        private const val BLOCK = 1024
        private const val TWO_PI = 2.0 * PI
        private const val DICE_URL = "https://sfxmint.com/dl/impact-dice-roll-15.mp3?trim=1"
        private const val PIECE_URL = "https://sfxmint.com/dl/wooden-game-piece-placement-01.mp3?trim=1"
    }

    private val appContext = context.applicationContext
    private val mainHandler = Handler(Looper.getMainLooper())

    @Volatile private var enabled = true
    @Volatile private var running = false
    @Volatile private var cursor = 0L
    @Volatile private var winAt = -1L
    @Volatile private var diceReady = false
    @Volatile private var pieceReady = false
    @Volatile private var pendingDice = false
    @Volatile private var pendingPiece = false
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
            setAudioAttributes(
                AudioAttributes.Builder()
                    .setUsage(AudioAttributes.USAGE_GAME)
                    .setContentType(AudioAttributes.CONTENT_TYPE_MUSIC)
                    .build()
            )
        }
        preload(DICE_URL, "cosmos_dice_roll.mp3", true)
        preload(PIECE_URL, "cosmos_piece_place.mp3", false)
    }

    private fun preload(url: String, fileName: String, dice: Boolean) {
        Thread({
            var connection: HttpURLConnection? = null
            try {
                val target = File(appContext.cacheDir, fileName)
                if (!target.exists() || target.length() == 0L) {
                    connection = (URL(url).openConnection() as HttpURLConnection).apply {
                        connectTimeout = 12000
                        readTimeout = 12000
                        instanceFollowRedirects = true
                    }
                    connection.connect()
                    if (connection.responseCode != HttpURLConnection.HTTP_OK) return@Thread
                    val temporary = File(appContext.cacheDir, "$fileName.tmp")
                    connection.inputStream.use { input ->
                        FileOutputStream(temporary).use { output -> input.copyTo(output) }
                    }
                    if (!temporary.renameTo(target)) {
                        temporary.copyTo(target, overwrite = true)
                        temporary.delete()
                    }
                }
                mainHandler.post {
                    if (released) return@post
                    val player = MediaPlayer()
                    try {
                        player.setAudioAttributes(
                            AudioAttributes.Builder()
                                .setUsage(AudioAttributes.USAGE_GAME)
                                .setContentType(AudioAttributes.CONTENT_TYPE_SONIFICATION)
                                .build()
                        )
                        player.setDataSource(target.absolutePath)
                        player.setOnPreparedListener {
                            if (dice) {
                                dicePlayer = it
                                diceReady = true
                                if (pendingDice && enabled) playPrepared(it, 1800L)
                                pendingDice = false
                            } else {
                                piecePlayer = it
                                pieceReady = true
                                if (pendingPiece && enabled) playPrepared(it, 2000L)
                                pendingPiece = false
                            }
                        }
                        player.setOnCompletionListener { completed ->
                            try { completed.seekTo(0) } catch (_: Throwable) { }
                        }
                        player.setOnErrorListener { failed, _, _ ->
                            if (dice) diceReady = false else pieceReady = false
                            failed.release()
                            true
                        }
                        player.prepareAsync()
                    } catch (_: Throwable) {
                        player.release()
                    }
                }
            } catch (_: Throwable) {
                // Если сеть временно недоступна, игра продолжит работать без эффекта.
            } finally {
                connection?.disconnect()
            }
        }, if (dice) "CosmosDicePreload" else "CosmosPiecePreload").apply {
            isDaemon = true
            start()
        }
    }

    private fun playPrepared(player: MediaPlayer, durationMs: Long) {
        try {
            if (player.isPlaying) player.pause()
            player.seekTo(0)
            player.start()
            mainHandler.postDelayed({
                try {
                    if (player.isPlaying) player.pause()
                    player.seekTo(0)
                } catch (_: Throwable) { }
            }, durationMs)
        } catch (_: Throwable) { }
    }

    @Synchronized
    fun setEnabled(value: Boolean) {
        enabled = value
        if (value) {
            start()
        } else {
            pendingDice = false
            pendingPiece = false
            stop()
        }
    }

    @Synchronized
    fun start() {
        if (!enabled) return
        try { musicPlayer?.let { if (!it.isPlaying) it.start() } } catch (_: Throwable) { }
        if (running) return
        try {
            val minBytes = android.media.AudioTrack.getMinBufferSize(
                22050, AudioFormat.CHANNEL_OUT_MONO, AudioFormat.ENCODING_PCM_16BIT
            )
            if (minBytes <= 0) return
            val audioAttributes = AudioAttributes.Builder()
                .setUsage(AudioAttributes.USAGE_GAME)
                .setContentType(AudioAttributes.CONTENT_TYPE_MUSIC)
                .build()
            val audioFormat = AudioFormat.Builder()
                .setSampleRate(22050)
                .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                .build()
            val created = android.media.AudioTrack.Builder()
                .setAudioAttributes(audioAttributes)
                .setAudioFormat(audioFormat)
                .setBufferSizeInBytes(maxOf(minBytes * 2, BLOCK * 4))
                .setTransferMode(android.media.AudioTrack.MODE_STREAM)
                .build()
            if (created.state != android.media.AudioTrack.STATE_INITIALIZED) {
                created.release()
                return
            }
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
            try {
                val written = output.write(samples, 0, samples.size)
                if (written < 0) break
            } catch (_: Throwable) { break }
        }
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

    fun playDice() {
        if (!enabled) return
        mainHandler.post {
            if (!enabled || released) return@post
            val player = dicePlayer
            if (diceReady && player != null) playPrepared(player, 1800L) else pendingDice = true
        }
    }

    fun playMove() {
        if (!enabled) return
        mainHandler.post {
            if (!enabled || released) return@post
            val player = piecePlayer
            if (pieceReady && player != null) playPrepared(player, 2000L) else pendingPiece = true
        }
    }

    fun playWin() {
        if (enabled) winAt = cursor
    }

    @Synchronized
    fun stop() {
        if (running || winTrack != null) {
            running = false
            worker?.interrupt()
            try { worker?.join(250) } catch (_: InterruptedException) { }
            worker = null
            val old = winTrack
            winTrack = null
            try {
                old?.pause()
                old?.flush()
                old?.stop()
            } catch (_: Throwable) { }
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
        enabled = false
        mainHandler.post {
            try { musicPlayer?.release() } catch (_: Throwable) { }
            try { dicePlayer?.release() } catch (_: Throwable) { }
            try { piecePlayer?.release() } catch (_: Throwable) { }
            musicPlayer = null
            dicePlayer = null
            piecePlayer = null
            diceReady = false
            pieceReady = false
        }
    }
}
