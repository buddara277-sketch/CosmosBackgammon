package ru.cosmosa27.backgammon

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File

class CosmosAliceTrainPreparationTest {
    @Test
    fun createsAndTrainsAnIndependentAliceCopy() {
        val games = System.getProperty("cosmos.alice.train.games")?.toIntOrNull() ?: 0
        assumeTrue(
            "Alice-Train model preparation is opt-in. Set -Dcosmos.alice.train.games=N to run it.",
            games > 0
        )
        require(games in 1..1000) { "Alice-Train games must be between 1 and 1000" }

        val repositoryRoot = findRepositoryRoot()
        val source = File(repositoryRoot, "models/alice/cosmos-narde-mlp-v2-logit.txt")
        require(source.isFile) { "Frozen Alice64 snapshot is missing: ${source.absolutePath}" }

        val original = AliceEnsembleEvaluator.deserialize(source.readText())
        val initialCopySnapshot = original.toTrainableSnapshot()
        val initialCopy = NeuralPositionEvaluator.deserialize(initialCopySnapshot)
        val validationPositions = listOf(
            Position.initial(),
            Position(
                points = List(24) { index ->
                    when (index) {
                        0 -> 8
                        3 -> 3
                        12 -> -7
                        18 -> -8
                        else -> 0
                    }
                },
                whiteOff = 4,
                blackOff = 7
            )
        )
        for (position in validationPositions) {
            for (side in Side.values()) {
                assertEquals(
                    "Alice-Train must match frozen Alice64 before learning",
                    original.value(position, side),
                    initialCopy.value(position, side),
                    0.00001
                )
            }
        }

        val trained = CosmosArenaTrainer.train(
            config = CosmosArenaTrainer.Config(
                games = games,
                seed = 20261207,
                maxTurnsPerGame = 700,
                hidden = 64,
                searchDepth = 1,
                teacherPlies = 2,
                learningRate = 0.00015,
                replayCapacity = 20000,
                replayBatchSize = 512
            ),
            initialModelSnapshot = initialCopySnapshot
        )
        assertEquals(games, trained.requestedGames)
        assertTrue("Alice-Train must complete actual training games", trained.completedGames > 0)
        assertTrue("Alice-Train must start from Alice64 weights", trained.initializedFromCheckpoint)

        val outputDir = File(repositoryRoot, "app/build/nardeai-student-models")
        check(outputDir.mkdirs() || outputDir.isDirectory)
        val output = File(outputDir, "cosmos-alice-train.txt")
        output.writeText(trained.modelSnapshot)
        val reloaded = NeuralPositionEvaluator.deserialize(output.readText())
        for (position in validationPositions) {
            for (side in Side.values()) {
                assertTrue(
                    "Trained Alice-Train must return finite values",
                    reloaded.value(position, side).isFinite()
                )
            }
        }
        println(
            "Alice-Train prepared: games=${trained.completedGames}, " +
                "positions=${trained.positions}, learnerPositions=${trained.learnerPositions}, " +
                "trainingMSE=${trained.meanSquaredTrainingError}, snapshot=${output.absolutePath}"
        )
    }

    private fun findRepositoryRoot(): File {
        var current: File? = File(System.getProperty("user.dir")).canonicalFile
        while (current != null) {
            if (File(current, "settings.gradle.kts").isFile) return current
            current = current.parentFile
        }
        error("Repository root not found from the test working directory")
    }
}
