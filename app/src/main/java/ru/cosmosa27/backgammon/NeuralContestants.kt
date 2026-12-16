package ru.cosmosa27.backgammon

import android.content.res.AssetManager

/**
 * Ровно четыре нейросетевых соперника, включённых в APK:
 * Orion128, V3, V4 и V5. Все используют один depth-1 expectiminimax.
 */
internal object NeuralContestants {
    @Volatile private var orion128: PositionValueEvaluator? = null
    @Volatile private var v3: PositionValueEvaluator? = null
    @Volatile private var v4: PositionValueEvaluator? = null
    @Volatile private var v5: PositionValueEvaluator? = null

    val isReady: Boolean
        get() = orion128 != null && v3 != null && v4 != null && v5 != null

    /** Загружает все четыре модели атомарно: частичный набор не публикуется. */
    @Synchronized
    fun configure(assets: AssetManager): String? {
        return try {
            fun read(name: String) =
                assets.open(name).bufferedReader().use { it.readText() }

            val parsedOrion128 = NeuralPositionEvaluator.deserialize(read("orion128.txt"))
            val parsedV3 = NeuralValueNetworkV2.deserialize(read("v3.txt"))
            val parsedV4 = NeuralValueNetworkV2.deserialize(read("v4.txt"))
            val parsedV5 = NeuralValueNetworkV2.deserialize(read("v5.txt"))

            orion128 = parsedOrion128
            v3 = parsedV3
            v4 = parsedV4
            v5 = parsedV5
            null
        } catch (error: Exception) {
            orion128 = null
            v3 = null
            v4 = null
            v5 = null
            error.message ?: error.javaClass.simpleName
        }
    }

    /**
     * ID соперников: 1 Orion128, 2 V3, 3 V4, 4 V5.
     * Для всех моделей используется одинаковый поиск глубины 1.
     */
    fun chooseMove(
        position: Position,
        side: Side,
        legalFirstMoves: List<Move>,
        dice: List<Int>,
        headMoves: Int,
        allowTwoFromHead: Boolean,
        contestant: Int
    ): Move {
        val evaluator = when (contestant) {
            1 -> orion128
            2 -> v3
            3 -> v4
            4 -> v5
            else -> null
        } ?: error("Trained contestant $contestant is not loaded")

        return NeuralExpectiminimax.chooseMove(
            position = position,
            side = side,
            dice = dice,
            headMoves = headMoves,
            allowTwoFromHead = allowTwoFromHead,
            legalFirstMoves = legalFirstMoves,
            evaluator = evaluator,
            depth = 1
        )
    }
}
