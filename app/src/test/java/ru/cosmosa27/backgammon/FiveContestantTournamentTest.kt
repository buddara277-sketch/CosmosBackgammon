package ru.cosmosa27.backgammon

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File

/**
 * Paired round-robin: Bot1, Bot5, Nova64, Orion128 and Alice64.
 * Uses the exact frozen model snapshots packaged with the Android app.
 * Tests deserialize and infer only; they never train or rewrite model weights.
 */
class FiveContestantTournamentTest {
    private fun asset(name: String): File =
        findRepositoryFile("app/src/main/assets/$name")

    @Test
    fun allFiveContestantsLoadAndEvaluate() {
        val novaFile = asset("nova64.txt")
        val orionFile = asset("orion128.txt")
        val aliceFile = asset("alice64.txt")

        assertTrue("Nova64 packaged model is missing: ${novaFile.absolutePath}", novaFile.isFile)
        assertTrue("Orion128 packaged model is missing: ${orionFile.absolutePath}", orionFile.isFile)
        assertTrue("Alice64 packaged model is missing: ${aliceFile.absolutePath}", aliceFile.isFile)

        val evaluators: List<Pair<String, PositionValueEvaluator>> = listOf(
            "Nova64" to NeuralPositionEvaluator.deserialize(novaFile.readText()),
            "Orion128" to NeuralPositionEvaluator.deserialize(orionFile.readText()),
            "Alice64" to AliceEnsembleEvaluator.deserialize(aliceFile.readText())
        )
        val initial = Position.initial()
        for (side in Side.values()) {
            for ((name, evaluator) in evaluators) {
                val value = evaluator.value(initial, side)
                assertTrue("$name returned a non-finite value for $side", value.isFinite())
                assertTrue("$name output is outside [-1, 1] for $side", value in -1.0..1.0)
            }
        }

        // Verify both non-neural contestants return legal moves on production rules.
        val dice = listOf(1, 2)
        val legalMoves = Rules.legalMoves(initial, Side.WHITE, dice, 0)
        assertTrue("Initial position must have legal moves", legalMoves.isNotEmpty())
        val bot1Move = Bot.chooseMove(initial, Side.WHITE, legalMoves, dice, 0, 1, random = kotlin.random.Random(1))
        val bot5Move = Bot.chooseMove(initial, Side.WHITE, legalMoves, dice, 0, 5)
        assertTrue("Bot 1 selected an illegal move", bot1Move in legalMoves)
        assertTrue("Bot 5 selected an illegal move", bot5Move in legalMoves)
        println("FIVE_CONTESTANT_PREFLIGHT_PASS: Nova64, Orion128, Alice64, Bot1 and Bot5 loaded/evaluated")
    }

    @Test
    fun runFiveContestantTournamentWhenRequested() {
        val pairs = System.getProperty("cosmos.four.tournament.pairs")?.toIntOrNull() ?: 0
        assumeTrue("Set -Dcosmos.four.tournament.pairs to run the five-contestant tournament", pairs > 0)

        val novaFile = asset("nova64.txt")
        val orionFile = asset("orion128.txt")
        val aliceFile = asset("alice64.txt")
        assertTrue("Nova64 packaged model is missing", novaFile.isFile)
        assertTrue("Orion128 packaged model is missing", orionFile.isFile)
        assertTrue("Alice64 packaged model is missing", aliceFile.isFile)

        val seed = System.getProperty("cosmos.four.tournament.seed")?.toIntOrNull() ?: 20261209
        val maxTurns = System.getProperty("cosmos.four.tournament.maxTurns")?.toIntOrNull() ?: 700
        val report = FiveContestantTournament.run(
            neural64Snapshot = novaFile.readText(),
            neural128Snapshot = orionFile.readText(),
            aliceSnapshot = aliceFile.readText(),
            pairsPerMatchup = pairs,
            seed = seed,
            maxTurnsPerGame = maxTurns
        )
        val expectedGames = pairs * 2 * 10
        assertEquals("All ten pairings must be included", 10, report.matchups.size)
        assertEquals("Every paired game must finish", expectedGames, report.completedGames)

        val reportDirectory = File("build/reports")
        assertTrue("Could not create tournament report directory", reportDirectory.mkdirs() || reportDirectory.isDirectory)
        val reportFile = File(reportDirectory, "five-contestant-tournament-report.txt")
        reportFile.writeText(report.asText())
        println(report.asText())
        assertTrue("Tournament report must be saved", reportFile.isFile && reportFile.length() > 0)
    }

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
