package ru.cosmosa27.backgammon

import kotlin.random.Random

/**
 * Парный тест обученной сети против действующего бота 5-го уровня.
 * В каждой паре используются одинаковые последовательности костей,
 * а стороны нейросети меняются местами.
 */
internal object PairedTournament {
    data class Report(
        val games: Int,
        val completedGames: Int,
        val neuralWins: Int,
        val baselineWins: Int,
        val neuralWhiteWins: Int,
        val neuralBlackWins: Int,
        val neuralMars: Int,
        val neuralHomeMars: Int,
        val neuralCox: Int,
        val averageTurns: Double
    )

    private data class GameResult(
        val winner: Side,
        val resultType: GameResultType,
        val turns: Int
    )

    fun run(
        modelSnapshot: String,
        games: Int = 400,
        seed: Int = 20261206,
        maxTurnsPerGame: Int = 700,
        opponentDifficulty: Int = 5,
        selfPlay: Boolean = false,
        legacyControl: Boolean = false
    ): Report {
        require(games >= 2 && games % 2 == 0) { "Games must be an even number for paired color swaps" }
        val evaluator = NeuralPositionEvaluator.deserialize(modelSnapshot, preserveLegacyBehavior = legacyControl)
        var completed = 0
        var neuralWins = 0
        var baselineWins = 0
        var neuralWhiteWins = 0
        var neuralBlackWins = 0
        var neuralMars = 0
        var neuralHomeMars = 0
        var neuralCox = 0
        var totalTurns = 0

        repeat(games / 2) { pair ->
            val pairSeed = seed + pair * 104729
            for (neuralSide in listOf(Side.WHITE, Side.BLACK)) {
                val result = playGame(
                    evaluator = evaluator,
                    neuralSide = neuralSide,
                    random = Random(pairSeed),
                    maxTurns = maxTurnsPerGame,
                    opponentDifficulty = opponentDifficulty,
                    selfPlay = selfPlay
                ) ?: continue

                completed++
                totalTurns += result.turns
                if (result.winner == neuralSide) {
                    neuralWins++
                    if (neuralSide == Side.WHITE) neuralWhiteWins++ else neuralBlackWins++
                    when (result.resultType) {
                        GameResultType.MARS -> neuralMars++
                        GameResultType.HOME_MARS -> neuralHomeMars++
                        GameResultType.COX -> neuralCox++
                        GameResultType.ORDINARY -> Unit
                    }
                } else {
                    baselineWins++
                }
            }
        }

        return Report(
            games = games,
            completedGames = completed,
            neuralWins = neuralWins,
            baselineWins = baselineWins,
            neuralWhiteWins = neuralWhiteWins,
            neuralBlackWins = neuralBlackWins,
            neuralMars = neuralMars,
            neuralHomeMars = neuralHomeMars,
            neuralCox = neuralCox,
            averageTurns = if (completed == 0) 0.0 else totalTurns.toDouble() / completed
        )
    }

    private fun playGame(
        evaluator: NeuralPositionEvaluator,
        neuralSide: Side,
        random: Random,
        maxTurns: Int,
        opponentDifficulty: Int,
        selfPlay: Boolean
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
            val isDouble = dice.distinct().size == 1
            val isSecondPlayersFirstTurn =
                secondPlayerFirstTurnPending && side == openingSide.opponent()
            val allowTwoFromHead = isSecondPlayersFirstTurn &&
                isDouble && dice[0] in setOf(3, 4, 6)
            if (isSecondPlayersFirstTurn) secondPlayerFirstTurnPending = false

            var headMoves = 0
            var paths = Rules.legalMovePaths(position, side, dice, headMoves, allowTwoFromHead)
            var remainingDice = dice.toMutableList()
            var moveGuard = 0

            while (paths.isNotEmpty() && paths.any { it.isNotEmpty() } && moveGuard++ < 4) {
                val legalFirstMoves = paths.mapNotNull { it.firstOrNull() }.distinct()
                if (legalFirstMoves.isEmpty()) break

                val chosen = if (side == neuralSide || selfPlay) {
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
                        difficulty = opponentDifficulty,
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
                    return GameResult(
                        winner = side,
                        resultType = Rules.classifyResult(position, side.opponent()),
                        turns = turns + 1
                    )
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
