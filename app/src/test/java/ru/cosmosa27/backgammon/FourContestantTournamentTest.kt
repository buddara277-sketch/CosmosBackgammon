package ru.cosmosa27.backgammon

import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File

/**
 * Compatibility checks for the packaged neural contestants and the optional
 * standalone V2 training checkpoint. The checkpoint is not an Android asset:
 * it is produced by the separate training workflow and is never overwritten here.
 */
class FourContestantTournamentTest {
    private fun repositoryFile(relativePath: String): File {
        var current: File? = File(System.getProperty("user.dir")).canonicalFile
        while (current != null) {
            val candidate = File(current, relativePath)
            if (candidate.isFile) return candidate
            current = current.parentFile
        }
        return File(System.getProperty("user.dir"), relativePath)
    }

    @Test
    fun packagedNeuralModelsLoadBeforeTournament() {
        val novaFile = repositoryFile("app/src/main/assets/nova64.txt")
        val orionFile = repositoryFile("app/src/main/assets/orion128.txt")
        val aliceFile = repositoryFile("app/src/main/assets/alice64.txt")

        assertTrue("Packaged Nova64 model is missing", novaFile.isFile)
        assertTrue("Packaged Orion128 model is missing", orionFile.isFile)
        assertTrue("Packaged Alice64 model is missing", aliceFile.isFile)

        // Deserialize the exact frozen snapshots shipped in the app and run inference.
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
    }

    @Test
    fun runThreeNeuralNetworkTournamentWhenRequested() {
        val pairs = System.getProperty("cosmos.neural.tournament.pairs")?.toIntOrNull() ?: 0
        assumeTrue("Set -Dcosmos.neural.tournament.pairs to run the optional V2 tournament", pairs > 0)

        val novaFile = repositoryFile("app/src/main/assets/nova64.txt")
        val aliceFile = repositoryFile("app/src/main/assets/alice64.txt")
        val model128File = repositoryFile("app/build/neural-training-128/cosmos-narde-mlp-v2.txt")

        assertTrue("Packaged Nova64 model is missing", novaFile.isFile)
        assertTrue("Packaged Alice64 model is missing", aliceFile.isFile)

        // This V2 checkpoint and its Adam state remain owned by the training workflow.
        // If that workflow has not supplied the checkpoint to this checkout, skip rather
        // than fail the APK test suite or initialize replacement/random weights.
        assumeTrue(
            "Optional V2 training checkpoint is not present; preserving the separate training artifact",
            model128File.isFile
        )

        val seed = System.getProperty("cosmos.neural.tournament.seed")?.toIntOrNull() ?: 20261209
        val maxTurns = System.getProperty("cosmos.neural.tournament.maxTurns")?.toIntOrNull() ?: 700
        val report = FourContestantTournament.run(
            neural64Snapshot = novaFile.readText(),
            neural128Snapshot = model128File.readText(),
            aliceSnapshot = aliceFile.readText(),
            pairsPerMatchup = pairs,
            seed = seed,
            maxTurnsPerGame = maxTurns
        )
        val expectedGames = pairs * 2 * 3
        assertTrue("All three neural matchups must be included", report.matchups.size == 3)
        assertTrue("Every paired game must finish", report.completedGames == expectedGames)

        val reportDirectory = File("build/reports")
        assertTrue("Could not create tournament report directory", reportDirectory.mkdirs() || reportDirectory.isDirectory)
        val reportFile = File(reportDirectory, "three-neural-tournament-report.txt")
        reportFile.writeText(report.asText())
        println(report.asText())
        assertTrue("Tournament report must be saved", reportFile.isFile && reportFile.length() > 0)
    }
}
