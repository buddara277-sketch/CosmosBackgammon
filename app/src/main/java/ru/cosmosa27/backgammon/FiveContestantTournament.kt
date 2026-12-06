package ru.cosmosa27.backgammon

import kotlin.random.Random

/**
 * Five-contestant round robin including Alice's 64-64 ensemble. Each paired sample reuses the same dice stream
 * and swaps colors. No model is trained or modified during this tournament.
 */
internal object FiveContestantTournament {
    enum class Player { BOT1, BOT5, NOVA64, ORION128, ALICE64 }

    data class Matchup(
        val first: Player,
        val second: Player,
        val pairs: Int,
        val firstWins: Int,
        val secondWins: Int,
        val firstWhiteWins: Int,
        val firstBlackWins: Int,
        val firstMars: Int,
        val secondMars: Int,
        val averageTurns: Double
    )

    data class Report(
        val pairsPerMatchup: Int,
        val completedGames: Int,
        val matchups: List<Matchup>
    ) {
        fun asText(): String = buildString {
            appendLine("COSMOS FIVE-CONTESTANT TOURNAMENT")
            appendLine("pairedGamesPerMatchup=" + pairsPerMatchup)
            appendLine("totalCompletedGames=" + completedGames)
            appendLine("diceSequencesPaired=true")
            appendLine("colorsSwapped=true")
            appendLine()
            for (m in matchups) {
                val total = m.firstWins + m.secondWins
                val rate = if (total == 0) 0.0 else 100.0 * m.firstWins / total
                appendLine(m.first.name + " vs " + m.second.name)
                appendLine("pairs=" + m.pairs)
                appendLine("games=" + (m.pairs * 2))
                appendLine(m.first.name + "Wins=" + m.firstWins)
                appendLine(m.second.name + "Wins=" + m.secondWins)
                appendLine(m.first.name + "WinRate=" + rate)
                appendLine(m.first.name + "WhiteWins=" + m.firstWhiteWins)
                appendLine(m.first.name + "BlackWins=" + m.firstBlackWins)
                appendLine(m.first.name + "Mars=" + m.firstMars)
                appendLine(m.second.name + "Mars=" + m.secondMars)
                appendLine("averageTurns=" + m.averageTurns)
                appendLine()
            }
        }
    }

    private data class GameResult(
        val winner: Player,
        val winnerSide: Side,
        val mars: Boolean,
        val turns: Int
    )

    fun run(
        neural64Snapshot: String,
        neural128Snapshot: String,
        aliceSnapshot: String,
        pairsPerMatchup: Int = 200,
        seed: Int = 20261209,
        maxTurnsPerGame: Int = 700
    ): Report {
        require(pairsPerMatchup >= 1)
        val nova64 = NeuralPositionEvaluator.deserialize(neural64Snapshot)
        val orion128 = NeuralPositionEvaluator.deserialize(neural128Snapshot)
        val alice = AliceEnsembleEvaluator.deserialize(aliceSnapshot)
        val players = Player.entries
        val matchups = mutableListOf<Matchup>()
        var completed = 0

        for (i in players.indices) {
            for (j in i + 1 until players.size) {
                val first = players[i]
                val second = players[j]
                var firstWins = 0
                var secondWins = 0
                var firstWhiteWins = 0
                var firstBlackWins = 0
                var firstMars = 0
                var secondMars = 0
                var totalTurns = 0L

                repeat(pairsPerMatchup) { pair ->
                    val pairSeed = seed.toLong() +
                        (i * 1009L + j * 10007L) * 104729L +
                        pair.toLong() * 130363L

                    val firstAsWhite = playGame(
                        first, second, firstAsWhite = true,
                        seed = pairSeed, nova64 = nova64, orion128 = orion128, alice = alice,
                        maxTurns = maxTurnsPerGame
                    )
                    val secondAsWhite = playGame(
                        first, second, firstAsWhite = false,
                        seed = pairSeed, model64 = model64, model128 = model128, alice = alice,
                        maxTurns = maxTurnsPerGame
                    )

                    for (result in listOf(firstAsWhite, secondAsWhite)) {
                        completed++
                        totalTurns += result.turns
                        if (result.winner == first) {
                            firstWins++
                            if (result.winnerSide == Side.WHITE) firstWhiteWins++ else firstBlackWins++
                            if (result.mars) firstMars++
                        } else {
                            secondWins++
                            if (result.mars) secondMars++
                        }
                    }
                }

                matchups += Matchup(
                    first = first,
                    second = second,
                    pairs = pairsPerMatchup,
                    firstWins = firstWins,
                    secondWins = secondWins,
                    firstWhiteWins = firstWhiteWins,
                    firstBlackWins = firstBlackWins,
                    firstMars = firstMars,
                    secondMars = secondMars,
                    averageTurns = totalTurns.toDouble() / (pairsPerMatchup * 2)
                )
            }
        }
        return Report(pairsPerMatchup, completed, matchups)
    }

    private fun playGame(
        first: Player,
        second: Player,
        firstAsWhite: Boolean,
        seed: Long,
        nova64: NeuralPositionEvaluator,
        orion128: NeuralPositionEvaluator,
        alice: AliceEnsembleEvaluator,
        maxTurns: Int
    ): GameResult {
        Bot.resetOpponentStyle()
        val diceRandom = Random(seed)
        val moveRandom = Random(seed xor 0x5EED5EEDL)
        var position = Position.initial()
        var openingA = diceRandom.nextInt(1, 7)
        var openingB = diceRandom.nextInt(1, 7)
        while (openingA == openingB) {
            openingA = diceRandom.nextInt(1, 7)
            openingB = diceRandom.nextInt(1, 7)
        }
        val openingSide = if (openingA > openingB) Side.WHITE else Side.BLACK
        var side = openingSide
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
            val remainingDice = dice.toMutableList()
            var guard = 0
            while (paths.isNotEmpty() && paths.any { it.isNotEmpty() } && guard++ < 4) {
                val legalFirstMoves = paths.mapNotNull { it.firstOrNull() }.distinct()
                if (legalFirstMoves.isEmpty()) break
                val player = playerAt(side, first, second, firstAsWhite)
                val chosen = when (player) {
                    Player.BOT1 -> Bot.chooseMove(
                        position, side, legalFirstMoves, remainingDice,
                        headMoves, 1, allowTwoFromHead, random = moveRandom
                    )
                    Player.BOT5 -> Bot.chooseMove(
                        position, side, legalFirstMoves, remainingDice,
                        headMoves, 5, allowTwoFromHead
                    )
                    Player.NOVA64 -> NeuralExpectiminimax.chooseMove(
                        position, side, remainingDice, headMoves, allowTwoFromHead,
                        legalFirstMoves, nova64, depth = 1
                    )
                    Player.ORION128 -> NeuralExpectiminimax.chooseMove(
                        position, side, remainingDice, headMoves, allowTwoFromHead,
                        legalFirstMoves, orion128, depth = 1
                    )
                    Player.ALICE64 -> NeuralExpectiminimax.chooseMove(
                        position, side, remainingDice, headMoves, allowTwoFromHead,
                        legalFirstMoves, alice, depth = 1
                    )
                }

                val matching = paths.filter { it.firstOrNull() == chosen }
                if (matching.isEmpty()) error(player.name + " selected a move outside legal paths")
                position = Rules.apply(position, side, chosen)
                paths = matching.map { it.drop(1) }
                check(remainingDice.remove(chosen.die)) { "Chosen die was not available" }
                if (chosen.from == side.head) headMoves++

                if (position.off(side) >= 15) {
                    Bot.resetOpponentStyle()
                    val result = Rules.classifyResult(position, side.opponent())
                    return GameResult(
                        winner = player,
                        winnerSide = side,
                        mars = result.points > 1,
                        turns = turns + 1
                    )
                }
            }

            turns++
            side = side.opponent()
            val a = diceRandom.nextInt(1, 7)
            val b = diceRandom.nextInt(1, 7)
            dice = if (a == b) listOf(a, a, a, a) else listOf(a, b)
        }
        Bot.resetOpponentStyle()
        error("Game exceeded maxTurns=" + maxTurns + " for " + first.name + " vs " + second.name)
    }

    private fun playerAt(
        side: Side,
        first: Player,
        second: Player,
        firstAsWhite: Boolean
    ): Player {
        val firstSide = if (firstAsWhite) Side.WHITE else Side.BLACK
        return if (side == firstSide) first else second
    }

    private fun choose128(
        position: Position,
        side: Side,
        dice: List<Int>,
        headMoves: Int,
        allowTwoFromHead: Boolean,
        legalFirstMoves: List<Move>,
        paths: List<List<Move>>,
        evaluator: NeuralValueNetworkV2
    ): Move {
        val candidates = paths.filter { it.isNotEmpty() && it.first() in legalFirstMoves }
            .distinctBy { path ->
                var next = position
                for (move in path) next = Rules.apply(next, side, move)
                listOf(next.points, next.whiteOff, next.blackOff)
            }
        val best = candidates.maxByOrNull { path ->
            var next = position
            for (move in path) next = Rules.apply(next, side, move)
            if (next.off(side) >= 15) 1.0 else evaluator.probability(next, side)
        }
        return best?.firstOrNull()?.takeIf { it in legalFirstMoves } ?: legalFirstMoves.first()
    }
}
