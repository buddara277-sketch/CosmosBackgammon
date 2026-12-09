package ru.cosmosa27.backgammon

import org.junit.Assume.assumeTrue
import org.junit.Test
import java.util.Random

/**
 * Автоматический турнир ботов на production Rules и Bot, без UI.
 * Каждая пара уровней играет две партии с одной последовательностью костей,
 * меняясь цветами. Число пар задаётся свойством cosmos.bot.benchmark.pairs
 * или переменной COSMOS_BOT_BENCHMARK_PAIRS.
 */
class BotStrengthBenchmarkTest {

    private data class Outcome(
        val winnerLevel: Int,
        val points: Int,
        val mars: Boolean,
        val turns: Int
    )

    private data class Totals(
        var wins: Int = 0,
        var losses: Int = 0,
        var mars: Int = 0,
        var points: Int = 0,
        var turns: Long = 0
    ) {
        val games: Int get() = wins + losses
        val winRate: Double get() = if (games == 0) 0.0 else wins.toDouble() / games
    }

    @Test
    fun runPairedRoundRobinBenchmark() {
        val requestedPairs = (
            System.getProperty("cosmos.bot.benchmark.pairs")
                ?: System.getenv("COSMOS_BOT_BENCHMARK_PAIRS")
                ?: "0"
            ).toIntOrNull() ?: 0
        assumeTrue(
            "Long bot tournament is opt-in. Set -Dcosmos.bot.benchmark.pairs=N to run it.",
            requestedPairs > 0
        )
        require(requestedPairs in 1..100) { "Benchmark pairs must be between 1 and 100" }
        val pairs = requestedPairs

        val levels = (
            System.getProperty("cosmos.bot.benchmark.levels")
                ?: System.getenv("COSMOS_BOT_BENCHMARK_LEVELS")
                ?: "5,6"
            ).split(",").mapNotNull { it.trim().toIntOrNull() }
            .filter { it in 1..6 }.distinct().sorted()
        require(levels.size >= 2) { "At least two valid levels are required" }

        if (6 in levels) {
            val snapshot = javaClass.getResourceAsStream("/orion128.txt")?.bufferedReader()?.use {
                it.readText()
            } ?: error("Orion128 model resource is missing")
            NeuralModelProvider.injectForTesting(NeuralPositionEvaluator.deserialize(snapshot))
        } else {
            NeuralModelProvider.injectForTesting(null)
        }

        try {
            val overall = levels.associateWith { Totals() }.toMutableMap()
            println("")
            println("========== COSMOS BOT STRENGTH BENCHMARK ==========")
            println("Levels: $levels")
            println("Paired dice sequences per matchup: $pairs")
            println("Each pair = 2 games, same dice, colors swapped.")
            println("")

            for (i in levels.indices) {
                for (j in i + 1 until levels.size) {
                    val a = levels[i]
                    val b = levels[j]
                    val aStats = Totals()
                    val bStats = Totals()

                    repeat(pairs) { pair ->
                        val seed = 20261205L + a * 100_000L + b * 1_000L + pair
                        val dice = diceSequence(seed)

                        val first = playGame(a, b, dice)
                        record(first, a, b, aStats, bStats, overall)

                        val second = playGame(b, a, dice)
                        record(second, b, a, bStats, aStats, overall)
                    }

                    val totalGames = aStats.games + bStats.games
                    val averageTurns = if (totalGames == 0) 0.0
                        else (aStats.turns + bStats.turns).toDouble() / totalGames
                    println(
                        "Level $a vs $b: " +
                            "$a=${aStats.wins}/${aStats.games} (${percent(aStats.winRate)}%), " +
                            "mars=${aStats.mars}; " +
                            "$b=${bStats.wins}/${bStats.games} (${percent(bStats.winRate)}%), " +
                            "mars=${bStats.mars}; avg turns=${"%.1f".format(averageTurns)}"
                    )
                }
            }

            println("")
            println("OVERALL (all opponents; not an Elo rating):")
            for (level in levels) {
                val t = overall.getValue(level)
                val average = if (t.games == 0) 0.0 else t.turns.toDouble() / t.games
                println(
                    "Level $level: ${t.wins}W-${t.losses}L, " +
                        "win=${percent(t.winRate)}%, mars=${t.mars}, " +
                        "points=${t.points}, avg turns=${"%.1f".format(average)}"
                )
            }
            println("===================================================")
            println("NOTE: $pairs paired samples per matchup are an initial diagnostic, not a statistically conclusive strength rating.")
            println("")
        } finally {
            NeuralModelProvider.injectForTesting(null)
        }
    }

    private fun record(
        outcome: Outcome,
        firstLevel: Int,
        secondLevel: Int,
        firstStats: Totals,
        secondStats: Totals,
        overall: Map<Int, Totals>
    ) {
        val winnerStats = if (outcome.winnerLevel == firstLevel) firstStats else secondStats
        val loserStats = if (outcome.winnerLevel == firstLevel) secondStats else firstStats
        val winnerOverall = overall.getValue(outcome.winnerLevel)
        val loserLevel = if (outcome.winnerLevel == firstLevel) secondLevel else firstLevel
        val loserOverall = overall.getValue(loserLevel)

        winnerStats.wins++
        winnerStats.mars += if (outcome.mars) 1 else 0
        winnerStats.points += outcome.points
        winnerStats.turns += outcome.turns
        loserStats.losses++
        loserStats.turns += outcome.turns

        winnerOverall.wins++
        winnerOverall.mars += if (outcome.mars) 1 else 0
        winnerOverall.points += outcome.points
        winnerOverall.turns += outcome.turns
        loserOverall.losses++
        loserOverall.turns += outcome.turns
    }

    private fun playGame(
        whiteLevel: Int,
        blackLevel: Int,
        dice: List<Pair<Int, Int>>
    ): Outcome {
        Bot.resetOpponentStyle()
        var diceIndex = 0
        fun nextRoll(): Pair<Int, Int> {
            check(diceIndex < dice.size) { "Dice stream exhausted" }
            return dice[diceIndex++]
        }

        var opening = nextRoll()
        while (opening.first == opening.second) opening = nextRoll()

        val openingWinner = if (opening.first > opening.second) Side.WHITE else Side.BLACK
        var side = openingWinner
        var openingDicePending = true
        var secondPlayerFirstTurnPending = true
        var position = Position.initial()
        var completedTurns = 0

        while (completedTurns < 10_000) {
            val rolled = if (openingDicePending) {
                openingDicePending = false
                opening
            } else {
                nextRoll()
            }

            val isDouble = rolled.first == rolled.second
            val allowTwoFromHead = secondPlayerFirstTurnPending &&
                side != openingWinner &&
                isDouble &&
                rolled.first in setOf(3, 4, 6)

            if (secondPlayerFirstTurnPending && side != openingWinner) {
                secondPlayerFirstTurnPending = false
            }

            val turnDice = (if (isDouble) {
                listOf(rolled.first, rolled.first, rolled.first, rolled.first)
            } else {
                listOf(rolled.first, rolled.second)
            }).toMutableList()

            var headMoves = 0
            var paths = Rules.legalMovePaths(position, side, turnDice, headMoves, allowTwoFromHead)

            while (paths.isNotEmpty()) {
                val legalFirstMoves = paths.mapNotNull { it.firstOrNull() }.distinct()
                if (legalFirstMoves.isEmpty()) break

                val level = if (side == Side.WHITE) whiteLevel else blackLevel
                val chosen = Bot.chooseMove(
                    position = position,
                    side = side,
                    moves = legalFirstMoves,
                    dice = turnDice,
                    headMoves = headMoves,
                    difficulty = level,
                    allowTwoFromHead = allowTwoFromHead
                )
                check(chosen in legalFirstMoves) {
                    "Level $level selected an illegal move: $chosen; legal=$legalFirstMoves"
                }

                paths = paths
                    .filter { it.firstOrNull() == chosen }
                    .map { it.drop(1) }

                position = Rules.apply(position, side, chosen)
                check(position.checkers(Side.WHITE) == 15 && position.checkers(Side.BLACK) == 15) {
                    "Checker count changed after legal move $chosen"
                }

                if (chosen.from == side.head) headMoves++
                check(turnDice.remove(chosen.die)) { "Selected die was not available: $chosen" }

                if (position.off(side) == 15) {
                    val result = Rules.classifyResult(position, side.opponent())
                    return Outcome(
                        winnerLevel = level,
                        points = result.points,
                        mars = result.points > 1,
                        turns = completedTurns + 1
                    )
                }
            }

            side = side.opponent()
            completedTurns++
        }

        error("Game exceeded 10,000 turns: white=$whiteLevel, black=$blackLevel")
    }

    private fun diceSequence(seed: Long): List<Pair<Int, Int>> {
        val random = Random(seed)
        return List(20_000) {
            random.nextInt(1, 7) to random.nextInt(1, 7)
        }
    }

    private fun percent(value: Double): String = "%.1f".format(value * 100.0)
}
