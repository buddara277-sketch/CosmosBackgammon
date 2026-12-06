package ru.cosmosa27.backgammon

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File

/** Final paired round-robin: Bot 1, Bot 5, frozen 64x64, trained 128x128 and Alice 64x64 ensemble. */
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

        NeuralPositionEvaluator.deserialize(controlFile.readText())
        NeuralValueNetworkV2.deserialize(model128File.readText())
        AliceEnsembleEvaluator.deserialize(aliceFile.readText())
    }

    @Test
    fun runThreeNeuralNetworkTournamentWhenRequested() {
        val pairs = System.getProperty("cosmos.four.tournament.pairs")?.toIntOrNull() ?: 0
        assumeTrue("Set -Dcosmos.four.tournament.pairs=200 to run the final tournament", pairs > 0)

        val directory = File("build/neural-training-128")
        val controlFile = File(directory, "control/cosmos-narde-mlp.txt")
        val model128File = File(directory, "cosmos-narde-mlp-v2.txt")
        val aliceFile = findRepositoryFile("models/alice/cosmos-narde-mlp-v2-logit.txt")
        assertTrue("Frozen Neural64 model is missing", controlFile.isFile)
        assertTrue("Neural128 model is missing", model128File.isFile)
        assertTrue("Alice64 model is missing", aliceFile.isFile)

        val seed = System.getProperty("cosmos.four.tournament.seed")?.toIntOrNull() ?: 20261209
        val maxTurns = System.getProperty("cosmos.four.tournament.maxTurns")?.toIntOrNull() ?: 700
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
