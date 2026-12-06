package ru.cosmosa27.backgammon

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File

/** Paired round-robin for frozen Neural64, trained Neural128, and Alice64. */
class FourContestantTournamentTest {
    @Test
    fun existingNeuralModelsLoadBeforeTournament() {
        val directory = File("build/neural-training-128")
        val controlFile = File(directory, "control/cosmos-narde-mlp.txt")
        val model128File = File(directory, "cosmos-narde-mlp-v2.txt")
        val aliceFile = findRepositoryFile("models/alice/cosmos-narde-mlp-v2-logit.txt")

        assertTrue("Frozen Neural64 model is missing", controlFile.isFile)
        assertTrue("Neural128 model is missing", model128File.isFile)
        assertTrue("Alice64 model is missing", aliceFile.isFile)

        // Deserialize each frozen snapshot and verify real inference, not just file parsing.
        val neural64 = NeuralPositionEvaluator.deserialize(controlFile.readText())
        val neural128 = NeuralValueNetworkV2.deserialize(model128File.readText())
        val alice64 = AliceEnsembleEvaluator.deserialize(aliceFile.readText())

        // All three frozen networks expose one shared [-1, 1] evaluator contract.
        val evaluators: List<Pair<String, PositionValueEvaluator>> = listOf(
            "Neural64" to neural64,
            "Neural128" to neural128,
            "Alice64" to alice64
        )
        val initial = Position.initial()
        for (side in Side.values()) {
            for ((name, evaluator) in evaluators) {
                val value = evaluator.value(initial, side)
                assertTrue("$name returned a non-finite value for $side", value.isFinite())
                assertTrue("$name output is outside [-1, 1] for $side", value in -1.0..1.0)
            }
            val probability128 = neural128.probability(initial, side)
            assertTrue("Neural128 probability is outside [0, 1] for $side",
                probability128.isFinite() && probability128 in 0.0..1.0)
        }
    }

    @Test
    fun runThreeNeuralNetworkTournamentWhenRequested() {
        val pairs = System.getProperty("cosmos.neural.tournament.pairs")?.toIntOrNull() ?: 0
        assumeTrue("Set -Dcosmos.neural.tournament.pairs=200 to run the three-neural tournament", pairs > 0)

        val directory = File("build/neural-training-128")
        val controlFile = File(directory, "control/cosmos-narde-mlp.txt")
        val model128File = File(directory, "cosmos-narde-mlp-v2.txt")
        val aliceFile = findRepositoryFile("models/alice/cosmos-narde-mlp-v2-logit.txt")
        assertTrue("Frozen Neural64 model is missing", controlFile.isFile)
        assertTrue("Neural128 model is missing", model128File.isFile)
        assertTrue("Alice64 model is missing", aliceFile.isFile)

        val seed = System.getProperty("cosmos.neural.tournament.seed")?.toIntOrNull() ?: 20261209
        val maxTurns = System.getProperty("cosmos.neural.tournament.maxTurns")?.toIntOrNull() ?: 700
        val report = FourContestantTournament.run(
            neural64Snapshot = controlFile.readText(),
            neural128Snapshot = model128File.readText(),
            aliceSnapshot = aliceFile.readText(),
            pairsPerMatchup = pairs,
            seed = seed,
            maxTurnsPerGame = maxTurns
        )
        val expectedGames = pairs * 2 * 3
        assertEquals("All three neural matchups must be included", 3, report.matchups.size)
        assertEquals("Every paired game must finish", expectedGames, report.completedGames)

        val reportFile = File(directory, "three-neural-tournament-report.txt")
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
