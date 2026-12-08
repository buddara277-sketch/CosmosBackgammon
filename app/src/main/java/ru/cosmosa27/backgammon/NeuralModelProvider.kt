package ru.cosmosa27.backgammon

import android.content.Context
import android.util.Log

/**
 * Единая точка загрузки нейросетевых снапшотов из assets.
 * Ленивая и потокобезопасная; при ошибке бот продолжает играть экспертной эвристикой.
 */
object NeuralModelProvider {
    private const val TAG = "NeuralModelProvider"
    private const val ORION_ASSET = "orion128.txt"

    @Volatile private var orion: NeuralPositionEvaluator? = null
    private val lock = Any()

    /** Вызывается один раз при старте приложения. */
    fun initialize(context: Context) {
        if (orion != null) return
        synchronized(lock) {
            if (orion != null) return
            try {
                val snapshot = context.assets.open(ORION_ASSET)
                    .bufferedReader().use { it.readText() }
                val evaluator = NeuralPositionEvaluator.deserialize(snapshot)
                require(evaluator.hiddenSize() == 128) {
                    "Orion128 asset must contain a 128-unit model"
                }
                orion = evaluator
                Log.i(TAG, "Orion128 loaded from $ORION_ASSET")
            } catch (t: Exception) {
                orion = null
                Log.w(TAG, "Orion128 unavailable; level 6 falls back to expert search", t)
            }
        }
    }

    internal fun currentOrNull(): NeuralPositionEvaluator? = orion

    /** Только для unit-тестов. */
    internal fun injectForTesting(evaluator: NeuralPositionEvaluator?) {
        orion = evaluator
    }
}
