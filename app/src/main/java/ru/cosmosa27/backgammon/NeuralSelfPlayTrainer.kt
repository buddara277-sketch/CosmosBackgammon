package ru.cosmosa27.backgammon

import kotlin.random.Random

/**
 * Офлайн-самообучение оценщика на завершённых партиях.
 *
 * В каждой партии нейросеть играет против действующего бота 5-го уровня.
 * Цвета чередуются; для ходов нейросети сохраняются позиции, после завершения
 * партии они получают метку +1/-1. Оценщик обновляется после каждой партии,
 * затем проходит несколько итоговых эпох. Это обучение value-функции по исходам,
 * а не гарантия усиления: качество подтверждается только отдельным турниром.
 *
 * Запускать вручную из локального тестового/инструментального кода, не в каждом CI.
 */
internal object NeuralSelfPlayTrainer {
    internal data class Report(
        val requestedGames: Int,
        val completedGames: Int,
        val positions: Int,
        val whiteWins: Int,
        val blackWins: Int,
        val averageTurns: Double,
        val meanSquaredTrainingError: Double,
        val modelSnapshot: String,
        val initializedFromCheckpoint: Boolean
    )

    private data class PositionSample(
        val features: FloatArray,
        val target: Double
    )

    fun train(
        games: Int,
        seed: Int,
        epochs: Int = 3,
        maxTurnsPerGame: Int = 500,
        hidden: Int = 64,
        learningRate: Double = 0.0005,
        initialModelSnapshot: String? = null
    ): Report {
        require(games > 0)
        require(epochs > 0)
        require(maxTurnsPerGame > 0)
        require(hidden in 1..512)
        require(learningRate > 0.0)

        val random = Random(seed)
        val evaluator = initialModelSnapshot?.let(NeuralPositionEvaluator::deserialize)
            ?: NeuralPositionEvaluator(hidden = hidden, seed = seed)
        val samples = mutableListOf<PositionSample>()
        var completed = 0
        var whiteWins = 0
        var blackWins = 0
        var totalTurns = 0

        repeat(games) { gameIndex ->
            val neuralSide = if (gameIndex % 2 == 0) Side.WHITE else Side.BLACK
            val gameSamples = mutableListOf<Pair<FloatArray, Side>>()
            val result = playOneGame(
                random = random,
                maxTurns = maxTurnsPerGame,
                evaluator = evaluator,
                neuralSide = neuralSide,
                onTurn = { position, side ->
                    if (side == neuralSide) {
                        gameSamples += NeuralPositionEvaluator.encode(position, side) to side
                    }
                }
            ) ?: return@repeat

            completed++
            totalTurns += result.turns
            if (result.winner == Side.WHITE) whiteWins++ else blackWins++
            val completedSamples = gameSamples.map { (features, perspective) ->
                PositionSample(features, if (perspective == result.winner) 1.0 else -1.0)
            }
            samples += completedSamples
            // Нейросеть обновляет оценщик после каждой завершённой партии,
            // а не ждёт окончания всех 600 игр.
            repeat(2) {
                for (sample in completedSamples.shuffled(random)) {
                    evaluator.trainFeatures(sample.features, sample.target, learningRate)
                }
            }
        }

        require(samples.isNotEmpty()) {
            "No completed self-play games; increase maxTurnsPerGame or games"
        }

        var errorSum = 0.0
        var errorCount = 0
        repeat(epochs) {
            val order = samples.indices.shuffled(random)
            for (index in order) {
                val sample = samples[index]
                errorSum += evaluator.trainFeatures(sample.features, sample.target, learningRate)
                errorCount++
            }
        }

        return Report(
            requestedGames = games,
            completedGames = completed,
            positions = samples.size,
            whiteWins = whiteWins,
            blackWins = blackWins,
            averageTurns = if (completed == 0) 0.0 else totalTurns.toDouble() / completed,
            meanSquaredTrainingError = if (errorCount == 0) 0.0 else errorSum / errorCount,
            modelSnapshot = evaluator.serialize(),
            initializedFromCheckpoint = initialModelSnapshot != null
        )
    }

    private data class GameResult(val winner: Side, val turns: Int)

    private fun playOneGame(
        random: Random,
        maxTurns: Int,
        evaluator: NeuralPositionEvaluator,
        neuralSide: Side,
        onTurn: (Position, Side) -> Unit
    ): GameResult? {
        Bot.resetOpponentStyle()
        var position = Position.initial()
        var openingA = random.nextInt(1, 7)
        var openingB = random.nextInt(1, 7)
        while (openingA == openingB) {
            openingA = random.nextInt(1, 7)
            openingB = random.nextInt(1, 7)
        }
        var side = if (openingA > openingB) Side.WHITE else Side.BLACK
        val openingSide = side
        var secondPlayerFirstTurnPending = true
        var dice = listOf(openingA, openingB)
        var turns = 0

        while (turns < maxTurns) {
            onTurn(position, side)
            val isDouble = dice.distinct().size == 1
            val isSecondPlayersFirstTurn = secondPlayerFirstTurnPending && side == openingSide.opponent()
            val allowTwoFromHead = isSecondPlayersFirstTurn &&
                isDouble && dice[0] in setOf(3, 4, 6)
            if (isSecondPlayersFirstTurn) secondPlayerFirstTurnPending = false

            var headMoves = 0
            var paths = Rules.legalMovePaths(position, side, dice, headMoves, allowTwoFromHead)
            val remainingDice = dice.toMutableList()
            var moveGuard = 0
            while (paths.isNotEmpty() && paths.any { it.isNotEmpty() } && moveGuard++ < 4) {
                val legalFirstMoves = paths.mapNotNull { it.firstOrNull() }.distinct()
                if (legalFirstMoves.isEmpty()) break
                val chosen = if (side == neuralSide) {
                    NeuralExpectiminimax.chooseMove(
                        position = position,
                        side = side,
                        dice = remainingDice,
                        headMoves = headMoves,
                        allowTwoFromHead = allowTwoFromHead,
                        legalFirstMoves = legalFirstMoves,
                        evaluator = evaluator,
                        depth = 1
                    )
                } else {
                    Bot.chooseMove(
                        position = position,
                        side = side,
                        moves = legalFirstMoves,
                        dice = remainingDice,
                        headMoves = headMoves,
                        difficulty = 5,
                        allowTwoFromHead = allowTwoFromHead
                    )
                }
                val matching = paths.filter { it.firstOrNull() == chosen }
                if (matching.isEmpty()) break
                position = Rules.apply(position, side, chosen)
                paths = matching.map { it.drop(1) }
                remainingDice.remove(chosen.die)
                if (chosen.from == side.head) headMoves++
                if (position.off(side) >= 15) {
                    Bot.resetOpponentStyle()
                    return GameResult(side, turns + 1)
                }
            }
            turns++
            side = side.opponent()
            val a = random.nextInt(1, 7)
            val b = random.nextInt(1, 7)
            dice = if (a == b) listOf(a, a, a, a) else listOf(a, b)
        }
        Bot.resetOpponentStyle()
        return null
    }
}
