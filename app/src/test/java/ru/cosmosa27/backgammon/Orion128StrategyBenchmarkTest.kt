package ru.cosmosa27.backgammon

import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File
import java.util.Locale
import kotlin.random.Random

/**
 * Supports 100-game paired-seed confirmation runs.
 * Side-by-side A/B: both players use the same Orion128 weights, but one uses
 * GREEDY (one-ply) and the other FULL_TURN (all legal paths for the current roll).
 * Every paired seed is played twice with colours swapped.
 */
class Orion128StrategyBenchmarkTest {
    private data class GameResult(
        val pairIndex: Int,
        val seed: Long,
        val whiteStrategy: OrionStrategy,
        val blackStrategy: OrionStrategy,
        val winnerStrategy: OrionStrategy,
        val winnerColor: Side,
        val points: Int,
        val mars: Boolean,
        val oin: Boolean,
        val turns: Int,
        val whiteStrategyCalls: Int,
        val blackStrategyCalls: Int
    )

    private data class Stats(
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

    @Test
    fun runOrion128GreedyVsFullTurn() {
        val enabled = System.getProperty("cosmos.orion.ab.enabled")
            ?.equals("true", ignoreCase = true)
            ?: System.getenv("COSMOS_ORION_AB_ENABLED")?.equals("true", ignoreCase = true)
        assumeTrue(
            "Orion128 A/B benchmark is opt-in. Set -Dcosmos.orion.ab.enabled=true.",
            enabled == true
        )

        val games = (System.getProperty("cosmos.orion.ab.games")
            ?: System.getenv("COSMOS_ORION_AB_GAMES")
            ?: "20").toInt()
        require(games in 2..100 && games % 2 == 0) {
            "games_per_pair must be an even number from 2 to 100"
        }
        val seedBase = (System.getProperty("cosmos.orion.ab.seedBase")
            ?: System.getenv("COSMOS_ORION_AB_SEED_BASE")
            ?: "20261209").toLong()

        val modelFile = findRepositoryFile("app/src/main/assets/orion128.txt")
        require(modelFile.isFile && modelFile.length() > 0L) {
            "Orion128 model app/src/main/assets/orion128.txt is missing; refusing silent fallback"
        }
        val snapshot = modelFile.readText(Charsets.UTF_8)
        require(snapshot.lineSequence().firstOrNull() == "COSMOS_NARDE_MLP_NARDEAI_V1") {
            "Unexpected Orion128 model format"
        }
        val evaluator = NeuralPositionEvaluator.deserialize(snapshot)
        require(evaluator.hiddenSize() == 128) {
            "A/B requires the same Orion128 model with 128 hidden units"
        }

        NeuralModelProvider.injectForTesting(evaluator)
        try {
            val results = mutableListOf<GameResult>()
            val pairs = games / 2
            println()
            println("========== ORION128 GREEDY vs FULL-TURN A/B ==========")
            println("Model: app/src/main/assets/orion128.txt (128 hidden units)")
            println("Games: $games ($pairs paired seeds; colours swapped)")
            println("Seed rule: seedBase + pairIndex; seedBase=$seedBase")
            println("GREEDY: one-ply first-move evaluation")
            println("FULL_TURN: exhaustive legal paths for the current dice roll")
            println()

            repeat(pairs) { pairIndex ->
                val seed = seedBase + pairIndex
                val dice = diceSequence(seed)
                results += playGame(
                    pairIndex, seed, OrionStrategy.GREEDY, OrionStrategy.FULL_TURN, dice
                )
                results += playGame(
                    pairIndex, seed, OrionStrategy.FULL_TURN, OrionStrategy.GREEDY, dice
                )
            }

            // Hard guard: each game must contain both strategies, and paired games must
            // use the same seed with colours reversed. Also prove both sides made moves.
            require(results.size == games)
            require(results.all { it.whiteStrategy != it.blackStrategy }) {
                "Invalid A/B assignment: a game did not contain both strategies"
            }
            require(results.all { it.whiteStrategyCalls > 0 && it.blackStrategyCalls > 0 }) {
                "Invalid A/B game: one of the assigned players made no strategy calls"
            }
            for (pairIndex in 0 until pairs) {
                val pair = results.filter { it.pairIndex == pairIndex }
                require(pair.size == 2 && pair[0].seed == pair[1].seed)
                require(pair[0].whiteStrategy == pair[1].blackStrategy &&
                    pair[0].blackStrategy == pair[1].whiteStrategy) {
                    "Paired seed $pairIndex did not swap player colours"
                }
            }

            val greedy = Stats()
            val fullTurn = Stats()
            results.forEach { result ->
                val winner = if (result.winnerStrategy == OrionStrategy.GREEDY) greedy else fullTurn
                val loser = if (result.winnerStrategy == OrionStrategy.GREEDY) fullTurn else greedy
                winner.wins++
                winner.mars += if (result.mars) 1 else 0
                winner.oins += if (result.oin) 1 else 0
                winner.points += result.points
                winner.turns += result.turns
                loser.losses++
                loser.turns += result.turns
            }

            println("GREEDY: ${greedy.wins}W-${greedy.losses}L, win rate=${format(greedy.winRate * 100)}%, points=${greedy.points}, mars=${greedy.mars}, oins=${greedy.oins}")
            println("FULL_TURN: ${fullTurn.wins}W-${fullTurn.losses}L, win rate=${format(fullTurn.winRate * 100)}%, points=${fullTurn.points}, mars=${fullTurn.mars}, oins=${fullTurn.oins}")
            println("Per-game results:")
            results.forEachIndexed { index, game ->
                println("#${index + 1}: seed=${game.seed}, W=${game.whiteStrategy}, B=${game.blackStrategy}, winner=${game.winnerStrategy} (${game.winnerColor}), points=${game.points}, turns=${game.turns}")
            }

            val report = File(
                System.getProperty("cosmos.orion.ab.report")
                    ?: "app/build/reports/orion128-ab/orion128-ab-report.json"
            )
            report.parentFile?.mkdirs()
            report.writeText(toJson(seedBase, games, results, greedy, fullTurn), Charsets.UTF_8)
            println("JSON report: ${report.absolutePath}")
            println("A/B assignment verified: $games/$games games; both strategies called in every game.")
            println("======================================================")
        } finally {
            NeuralModelProvider.injectForTesting(null)
        }
    }

    private fun playGame(
        pairIndex: Int,
        seed: Long,
        whiteStrategy: OrionStrategy,
        blackStrategy: OrionStrategy,
        dice: List<Pair<Int, Int>>
    ): GameResult {
        require(whiteStrategy != blackStrategy) { "A/B game must assign different strategies" }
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
        var whiteCalls = 0
        var blackCalls = 0

        while (completedTurns < 10_000) {
            val rolled = if (openingDicePending) {
                openingDicePending = false
                opening
            } else nextRoll()

            val isDouble = rolled.first == rolled.second
            val allowTwoFromHead = secondPlayerFirstTurnPending &&
                side != openingWinner && isDouble && rolled.first in setOf(3, 4, 6)
            if (secondPlayerFirstTurnPending && side != openingWinner) {
                secondPlayerFirstTurnPending = false
            }

            val turnDice = (if (isDouble) {
                listOf(rolled.first, rolled.first, rolled.first, rolled.first)
            } else listOf(rolled.first, rolled.second)).toMutableList()
            var headMoves = 0
            var paths = Rules.legalMovePaths(position, side, turnDice, headMoves, allowTwoFromHead)

            while (paths.isNotEmpty()) {
                val legalFirstMoves = paths.mapNotNull { it.firstOrNull() }.distinct()
                if (legalFirstMoves.isEmpty()) break
                val strategy = if (side == Side.WHITE) whiteStrategy else blackStrategy
                if (side == Side.WHITE) whiteCalls++ else blackCalls++
                val chosen = Bot.chooseMove(
                    position = position,
                    side = side,
                    moves = legalFirstMoves,
                    dice = turnDice,
                    headMoves = headMoves,
                    // Keep the search level constant; the explicit strategy must select the real branch.
                    difficulty = 7,
                    allowTwoFromHead = allowTwoFromHead,
                    orionStrategy = strategy
                )
                check(Bot.lastOrionStrategyUsed == strategy) {
                    "A/B dispatch mismatch: requested=$strategy, used=${Bot.lastOrionStrategyUsed}"
                }
                check(chosen in legalFirstMoves) {
                    "$strategy selected illegal move: $chosen; legal=$legalFirstMoves"
                }

                paths = paths.filter { it.firstOrNull() == chosen }.map { it.drop(1) }
                position = Rules.apply(position, side, chosen)
                check(position.checkers(Side.WHITE) == 15 && position.checkers(Side.BLACK) == 15) {
                    "Checker count changed after legal move $chosen"
                }
                if (chosen.from == side.head) headMoves++
                check(turnDice.remove(chosen.die)) { "Selected die was not available: $chosen" }

                if (position.off(side) == 15) {
                    val resultType = Rules.classifyResult(position, side.opponent())
                    val winnerStrategy = if (side == Side.WHITE) whiteStrategy else blackStrategy
                    return GameResult(
                        pairIndex, seed, whiteStrategy, blackStrategy, winnerStrategy, side,
                        resultType.points, resultType.points > 1, resultType == GameResultType.COX,
                        completedTurns + 1, whiteCalls, blackCalls
                    )
                }
            }
            side = side.opponent()
            completedTurns++
        }
        error("Game exceeded 10,000 turns: white=$whiteStrategy, black=$blackStrategy, seed=$seed")
    }

    private fun diceSequence(seed: Long): List<Pair<Int, Int>> {
        val random = Random(seed)
        return List(20_000) { random.nextInt(1, 7) to random.nextInt(1, 7) }
    }

    private fun toJson(
        seedBase: Long,
        games: Int,
        results: List<GameResult>,
        greedy: Stats,
        fullTurn: Stats
    ): String {
        val gameJson = results.mapIndexed { index, game ->
            """    {"game":${index + 1},"pairIndex":${game.pairIndex},"seed":${game.seed},"whiteStrategy":"${game.whiteStrategy}","blackStrategy":"${game.blackStrategy}","winnerStrategy":"${game.winnerStrategy}","winnerColor":"${game.winnerColor}","points":${game.points},"mars":${game.mars},"oin":${game.oin},"turns":${game.turns},"whiteStrategyCalls":${game.whiteStrategyCalls},"blackStrategyCalls":${game.blackStrategyCalls}}"""
        }.joinToString(",\n")
        return """{
  "benchmark": "Orion128 GREEDY vs FULL_TURN",
  "model": "app/src/main/assets/orion128.txt",
  "hiddenUnits": 128,
  "seedBase": $seedBase,
  "games": $games,
  "pairedSeeds": ${games / 2},
  "assignmentVerified": true,
  "summary": {
    "GREEDY": {"wins":${greedy.wins},"losses":${greedy.losses},"winRate":${format(greedy.winRate)},"points":${greedy.points},"mars":${greedy.mars},"oins":${greedy.oins}},
    "FULL_TURN": {"wins":${fullTurn.wins},"losses":${fullTurn.losses},"winRate":${format(fullTurn.winRate)},"points":${fullTurn.points},"mars":${fullTurn.mars},"oins":${fullTurn.oins}}
  },
  "gamesDetail": [
$gameJson
  ]
}
"""
    }

    private fun format(value: Double): String = String.format(Locale.US, "%.4f", value)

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
