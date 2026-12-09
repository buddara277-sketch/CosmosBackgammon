package ru.cosmosa27.backgammon

import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File
import java.util.Locale
import java.util.Random

/**
 * Deterministic paired benchmark for production Rules and Bot, without UI.
 *
 * Explicit matchups use "5v6,6v5". Each matchup plays the requested number
 * of games; consecutive games use the same dice seed with colours swapped.
 * With no matchup property, the legacy round-robin 1v2..4v5 is retained.
 */
class BotStrengthBenchmarkTest {

    private data class Outcome(
        val winnerLevel: Int,
        val points: Int,
        val mars: Boolean,
        val oin: Boolean,
        val turns: Int
    )

    private data class Totals(
        var wins: Int = 0,
        var losses: Int = 0,
        var mars: Int = 0,
        var oins: Int = 0,
        var points: Int = 0,
        var turns: Long = 0
    ) {
        val games: Int get() = wins + losses
        val winRate: Double get() = if (games == 0) 0.0 else wins.toDouble() / games
    }

    private data class MatchupReport(
        val firstLevel: Int,
        val secondLevel: Int,
        val games: Int,
        val seeds: List<Long>,
        val first: Totals,
        val second: Totals
    )

    @Test
    fun runRequestedMatchups() {
        val enabled = System.getProperty("cosmos.bot.benchmark.enabled")
            ?.equals("true", ignoreCase = true)
            ?: System.getenv("COSMOS_BOT_BENCHMARK_ENABLED")
                ?.equals("true", ignoreCase = true)
        assumeTrue(
            "Bot benchmark is disabled by default. Set -Dcosmos.bot.benchmark.enabled=true to opt in.",
            enabled == true
        )

        val newGames = System.getProperty("cosmos.bot.benchmark.games")
            ?: System.getenv("COSMOS_BOT_BENCHMARK_GAMES")
        val legacyPairs = System.getProperty("cosmos.bot.benchmark.pairs")
            ?.toIntOrNull()
        val requestedGames = newGames?.toIntOrNull()
            ?: legacyPairs?.times(2)
            ?: 0

        assumeTrue(
            "Bot tournament is opt-in. Set cosmos.bot.benchmark.games=N.",
            requestedGames > 0
        )
        require(requestedGames in 1..200) {
            "Games per matchup must be between 1 and 200"
        }

        val rawMatchups = System.getProperty("cosmos.bot.benchmark.levels")
            ?: System.getenv("COSMOS_BOT_BENCHMARK_LEVELS")
        val matchups = parseMatchups(rawMatchups)
        val rawSeedBase = System.getProperty("cosmos.bot.benchmark.seedBase")
            ?: System.getenv("COSMOS_BOT_BENCHMARK_SEED_BASE")
        val seedBase = rawSeedBase?.takeIf { it.isNotBlank() }?.toLongOrNull()
        require(rawSeedBase.isNullOrBlank() || seedBase != null) {
            "seedBase must be a valid 64-bit integer"
        }

        if (matchups.any { it.first == 6 || it.second == 6 }) {
            val snapshotFile = findRepositoryFile("app/src/main/assets/orion128.txt")
            require(snapshotFile.isFile && snapshotFile.length() > 0L) {
                "Orion128 control model app/src/main/assets/orion128.txt is missing; level 6 must not fall back silently"
            }
            val snapshot = snapshotFile.readText(Charsets.UTF_8)
            require(snapshot.lineSequence().firstOrNull() == "COSMOS_NARDE_MLP_NARDEAI_V1") {
                "Unexpected Orion128 control model format"
            }
            val evaluator = NeuralPositionEvaluator.deserialize(snapshot)
            require(evaluator.hiddenSize() == 128) {
                "Orion128 control model must contain 128 hidden units"
            }
            NeuralModelProvider.injectForTesting(evaluator)
        } else {
            NeuralModelProvider.injectForTesting(null)
        }

        try {
            val allLevels = matchups.flatMap { listOf(it.first, it.second) }.distinct()
            val overall = allLevels.associateWith { Totals() }.toMutableMap()
            val reports = mutableListOf<MatchupReport>()

            println()
            println("========== COSMOS BOT STRENGTH BENCHMARK ==========")
            println("Matchups: ${matchups.joinToString { "${it.first}v${it.second}" }}")
            println("Games per matchup: $requestedGames")
            println("Seed mode: ${if (seedBase == null) "legacy fixed seeds" else "seedBase=$seedBase, seedBase+i per paired sequence"}")
            println("Each adjacent pair uses the same dice sequence with colours swapped.")
            println()

            for ((a, b) in matchups) {
                val aStats = Totals()
                val bStats = Totals()
                val seeds = mutableListOf<Long>()
                var gamesPlayed = 0
                var sampleIndex = 0

                while (gamesPlayed < requestedGames) {
                    val seed = seedBase?.plus(sampleIndex.toLong())
                        ?: (20261205L + a * 100_000L + b * 1_000L + sampleIndex)
                    seeds += seed
                    val dice = diceSequence(seed)

                    if (gamesPlayed < requestedGames) {
                        val first = playGame(a, b, dice)
                        record(first, a, b, aStats, bStats, overall)
                        gamesPlayed++
                    }
                    if (gamesPlayed < requestedGames) {
                        val second = playGame(b, a, dice)
                        record(second, b, a, bStats, aStats, overall)
                        gamesPlayed++
                    }
                    sampleIndex++
                }

                val totalGames = gamesPlayed
                val averageTurns = if (totalGames == 0) 0.0
                    else aStats.turns.toDouble() / totalGames
                println(
                    "Level $a vs $b: " +
                        "$a=${aStats.wins}/${aStats.games}, score=${aStats.points}, " +
                        "mars=${aStats.mars}, oins=${aStats.oins}; " +
                        "$b=${bStats.wins}/${bStats.games}, score=${bStats.points}, " +
                        "mars=${bStats.mars}, oins=${bStats.oins}; " +
                        "avg turns=${format(averageTurns)}"
                )
                reports += MatchupReport(a, b, totalGames, seeds, aStats, bStats)
            }

            println()
            println("OVERALL (not an Elo rating):")
            for (level in allLevels) {
                val stats = overall.getValue(level)
                val average = if (stats.games == 0) 0.0
                    else stats.turns.toDouble() / stats.games
                println(
                    "Level $level: ${stats.wins}W-${stats.losses}L, " +
                        "score=${stats.points}, mars=${stats.mars}, " +
                        "oins=${stats.oins}, avg turns=${format(average)}"
                )
            }

            val reportFile = File(
                System.getProperty("cosmos.bot.benchmark.report")
                    ?: "app/build/reports/bot-benchmark/benchmark-report.json"
            )
            reportFile.parentFile?.mkdirs()
            reportFile.writeText(toJson(reports, seedBase), Charsets.UTF_8)
            println()
            println("JSON report: ${reportFile.absolutePath}")
            println("NOTE: this is a deterministic diagnostic sample, not a statistically conclusive rating.")
            println("===================================================")
        } finally {
            NeuralModelProvider.injectForTesting(null)
        }
    }

    private fun parseMatchups(raw: String?): List<Pair<Int, Int>> {
        if (raw.isNullOrBlank()) {
            return buildList {
                for (first in 1..5) {
                    for (second in first + 1..5) add(first to second)
                }
            }
        }

        val parsed = raw.split(",").map { token ->
            val parts = token.trim().lowercase().split("v")
            require(parts.size == 2) {
                "Invalid matchup '$token'; expected format such as 5v6"
            }
            val first = parts[0].trim().toIntOrNull()
                ?: error("Invalid first level in matchup '$token'")
            val second = parts[1].trim().toIntOrNull()
                ?: error("Invalid second level in matchup '$token'")
            require(first in 1..6 && second in 1..6 && first != second) {
                "Matchup levels must be different values from 1 to 6: '$token'"
            }
            first to second
        }
        require(parsed.isNotEmpty()) { "No valid benchmark matchups requested" }
        return parsed.distinct()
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
        winnerStats.oins += if (outcome.oin) 1 else 0
        winnerStats.points += outcome.points
        winnerStats.turns += outcome.turns
        loserStats.losses++
        loserStats.turns += outcome.turns

        winnerOverall.wins++
        winnerOverall.mars += if (outcome.mars) 1 else 0
        winnerOverall.oins += if (outcome.oin) 1 else 0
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
                    val points = result.points
                    return Outcome(
                        winnerLevel = level,
                        points = points,
                        mars = points == 2,
                        oin = points >= 3,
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

    private fun toJson(reports: List<MatchupReport>, seedBase: Long?): String {
        val matchupsJson = reports.joinToString(",\n") { report ->
            """{
  "matchup": "${report.firstLevel}v${report.secondLevel}",
  "games": ${report.games},
  "seeds": [${report.seeds.joinToString(",")}],
  "first": ${totalsJson(report.firstLevel, report.first)},
  "second": ${totalsJson(report.secondLevel, report.second)}
}"""
        }
        return """{
  "seedBase": ${seedBase?.toString() ?: "null"},
  "matchups": [
$matchupsJson
  ]
}
"""
    }

    private fun totalsJson(level: Int, stats: Totals): String {
        val averageTurns = if (stats.games == 0) 0.0
            else stats.turns.toDouble() / stats.games
        return """{"level":$level,"wins":${stats.wins},"losses":${stats.losses},"scorePoints":${stats.points},"mars":${stats.mars},"oins":${stats.oins},"averageTurns":${format(averageTurns)}}"""
    }

    private fun format(value: Double): String = String.format(Locale.US, "%.2f", value)
    private fun findRepositoryFile(relativePath: String): File {
        var current: File? = File(System.getProperty("user.dir")).canonicalFile
        while (current != null) {
            val candidate = File(current, relativePath)
            if (candidate.isFile) return candidate
            current = current.parentFile
        }
        error("Repository file not found from working directory: $relativePath")
    }

}
