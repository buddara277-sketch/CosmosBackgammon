package ru.cosmosa27.backgammon

import kotlin.random.Random

/** Same V5 weights, different search depth. Search itself consumes no randomness. */
// Kept as a bounded screening runner; do not use for full-scale confirmation.
internal object NeuralDepthComparisonTournament {
    data class Result(
        val games: Int,
        val completed: Int,
        val depth2Wins: Int,
        val depth1Wins: Int,
        val depth2WhiteWins: Int,
        val depth2BlackWins: Int,
        val tiedPairs: Int,
        val decisivePairs: Int,
        val averageTurns: Double
    )

    fun run(
        snapshot: String,
        games: Int,
        seed: Int,
        maxTurns: Int = 700,
        pairOffset: Int = 0
    ): Result {
        require(games >= 2 && games % 2 == 0)
        val model = NeuralValueNetworkV2.deserialize(snapshot)
        var completed = 0
        var depth2Wins = 0
        var depth1Wins = 0
        var whiteWins = 0
        var blackWins = 0
        var tiedPairs = 0
        var decisivePairs = 0
        var totalTurns = 0

        repeat(games / 2) { pair ->
            val before = depth2Wins
            val pairSeed = seed + (pairOffset + pair) * 104729
            for (depth2Side in listOf(Side.WHITE, Side.BLACK)) {
                val result = play(model, depth2Side, Random(pairSeed), maxTurns) ?: continue
                completed++
                totalTurns += result.second
                if (result.first == depth2Side) {
                    depth2Wins++
                    if (depth2Side == Side.WHITE) whiteWins++ else blackWins++
                } else {
                    depth1Wins++
                }
            }
            if (depth2Wins - before == 1) tiedPairs++ else decisivePairs++
        }
        return Result(
            games, completed, depth2Wins, depth1Wins, whiteWins, blackWins,
            tiedPairs, decisivePairs,
            if (completed == 0) 0.0 else totalTurns.toDouble() / completed
        )
    }

    private fun play(
        model: NeuralValueNetworkV2,
        depth2Side: Side,
        random: Random,
        maxTurns: Int
    ): Pair<Side, Int>? {
        var position = Position.initial()
        var a = random.nextInt(1, 7)
        var b = random.nextInt(1, 7)
        while (a == b) {
            a = random.nextInt(1, 7)
            b = random.nextInt(1, 7)
        }
        val openingSide = if (a > b) Side.WHITE else Side.BLACK
        var side = openingSide
        var secondPlayerFirstTurnPending = true
        var dice = listOf(a, b)
        var turns = 0

        while (turns < maxTurns) {
            val isDouble = dice.distinct().size == 1
            val isSecondFirst = secondPlayerFirstTurnPending && side == openingSide.opponent()
            val allowTwoFromHead = isSecondFirst && isDouble && dice[0] in setOf(3, 4, 6)
            if (isSecondFirst) secondPlayerFirstTurnPending = false

            var paths = Rules.legalMovePaths(position, side, dice, 0, allowTwoFromHead)
            var remainingDice = dice.toMutableList()
            var headMoves = 0
            var guard = 0
            while (paths.isNotEmpty() && paths.any { it.isNotEmpty() } && guard++ < 4) {
                val legalFirstMoves = paths.mapNotNull { it.firstOrNull() }.distinct()
                if (legalFirstMoves.isEmpty()) break
                val depth = if (side == depth2Side) 2 else 1
                val chosen = NeuralExpectiminimax.chooseMove(
                    position = position,
                    side = side,
                    dice = remainingDice,
                    headMoves = headMoves,
                    allowTwoFromHead = allowTwoFromHead,
                    legalFirstMoves = legalFirstMoves,
                    evaluator = model,
                    depth = depth
                )
                val matching = paths.filter { it.firstOrNull() == chosen }
                if (matching.isEmpty()) break
                position = Rules.apply(position, side, chosen)
                paths = matching.map { it.drop(1) }
                remainingDice.remove(chosen.die)
                if (chosen.from == side.head) headMoves++
                if (position.off(side) >= 15) return side to (turns + 1)
            }
            turns++
            side = side.opponent()
            a = random.nextInt(1, 7)
            b = random.nextInt(1, 7)
            dice = if (a == b) listOf(a, a, a, a) else listOf(a, b)
        }
        return null
    }
}
