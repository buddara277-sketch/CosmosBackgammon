package ru.cosmosa27.backgammon

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File

/** Paired round-robin: Bot1, Bot5, Nova64, Orion128, Aika256 and frozen Alice64. */
class FiveContestantTournamentTest {
    @Test
    fun allSixContestantsLoadAndEvaluate() {
        val directory = findRepositoryPath("app/build/nardeai-student-models")
        val neural64File = File(directory, "cosmos-narde-mlp-64.txt")
        val neural128File = File(directory, "cosmos-narde-mlp-128.txt")
        val aika256File = File(directory, "cosmos-narde-mlp-256.txt")
        val aliceFile = findRepositoryFile("models/alice/cosmos-narde-mlp-v2-logit.txt")

        assertTrue("Frozen Neural64 model is missing: ${neural64File.absolutePath}", neural64File.isFile)
        assertTrue("Neural128 model is missing: ${neural128File.absolutePath}", neural128File.isFile)
        assertTrue("Aika256 model is missing: ${aika256File.absolutePath}", aika256File.isFile)
        assertTrue("Alice64 model is missing: ${aliceFile.absolutePath}", aliceFile.isFile)

        val evaluators: List<Pair<String, PositionValueEvaluator>> = listOf(
            "Nova64" to NeuralPositionEvaluator.deserialize(neural64File.readText()),
            "Orion128" to NeuralPositionEvaluator.deserialize(neural128File.readText()),
            "Aika256" to NeuralPositionEvaluator.deserialize(aika256File.readText()),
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
        // Verify both non-neural contestants return legal moves on the production rules.
        val dice = listOf(1, 2)
        val legalMoves = Rules.legalMoves(initial, Side.WHITE, dice, 0)
        assertTrue("Initial position must have legal moves", legalMoves.isNotEmpty())
        val bot1Move = Bot.chooseMove(initial, Side.WHITE, legalMoves, dice, 0, 1, random = kotlin.random.Random(1))
        val bot5Move = Bot.chooseMove(initial, Side.WHITE, legalMoves, dice, 0, 5)
        assertTrue("Bot 1 selected an illegal move", bot1Move in legalMoves)
        assertTrue("Bot 5 selected an illegal move", bot5Move in legalMoves)
        println("SIX_CONTESTANT_PREFLIGHT_PASS: Nova64, Orion128, Aika256, frozen Alice64, Bot1 and Bot5 loaded/evaluated")
    }

    @Test
    fun runSixContestantTournamentWhenRequested() {
        val pairs = System.getProperty("cosmos.four.tournament.pairs")?.toIntOrNull() ?: 0
        assumeTrue("Set -Dcosmos.four.tournament.pairs to run the six-contestant tournament", pairs > 0)

        val directory = findRepositoryPath("app/build/nardeai-student-models")
        val neural64File = File(directory, "cosmos-narde-mlp-64.txt")
        val neural128File = File(directory, "cosmos-narde-mlp-128.txt")
        val aika256File = File(directory, "cosmos-narde-mlp-256.txt")
        val aliceFile = findRepositoryFile("models/alice/cosmos-narde-mlp-v2-logit.txt")

        assertTrue("Frozen Neural64 model is missing: ${neural64File.absolutePath}", neural64File.isFile)
        assertTrue("Neural128 model is missing: ${neural128File.absolutePath}", neural128File.isFile)
        assertTrue("Aika256 model is missing: ${aika256File.absolutePath}", aika256File.isFile)
        assertTrue("Alice64 model is missing: ${aliceFile.absolutePath}", aliceFile.isFile)

        val seed = System.getProperty("cosmos.four.tournament.seed")?.toIntOrNull() ?: 20261209
        val maxTurns = System.getProperty("cosmos.four.tournament.maxTurns")?.toIntOrNull() ?: 700
        val report = FiveContestantTournament.run(
            neural64Snapshot = neural64File.readText(),
            neural128Snapshot = neural128File.readText(),
            aliceSnapshot = aliceFile.readText(),
            aika256Snapshot = aika256File.readText(),
            pairsPerMatchup = pairs,
            seed = seed,
            maxTurnsPerGame = maxTurns
        )
        val expectedGames = pairs * 2 * 15
        assertEquals("All fifteen pairings must be included", 15, report.matchups.size)
        assertEquals("Every paired game must finish", expectedGames, report.completedGames)

        val reportFile = File(directory, "six-contestant-tournament-report.txt")
        reportFile.writeText(report.asText())
        println(report.asText())
        assertTrue("Tournament report must be saved", reportFile.isFile && reportFile.length() > 0)
    }

    private fun findRepositoryPath(relativePath: String): File {
        var current: File? = File(System.getProperty("user.dir")).canonicalFile
        while (current != null) {
            val candidate = File(current, relativePath)
            if (candidate.exists()) return candidate
            current = current.parentFile
        }
        error("Required repository path not found from working directory: $relativePath")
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
