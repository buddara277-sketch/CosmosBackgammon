package ru.cosmosa27.backgammon

import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File

/**
 * Не запускается в обычном CI. Для локального обучения:
 * gradle testDebugUnitTest -Dcosmos.neural.selfplay.games=20
 *
 * Снимок весов появится в app/build/neural-training/cosmos-narde-mlp.txt.
 */
class NeuralSelfPlayTrainingTest {

    @Test
    fun trainValueNetworkFromCompletedSelfPlayGamesWhenRequested() {
        val games = System.getProperty("cosmos.neural.selfplay.games")?.toIntOrNull() ?: 0
        assumeTrue("Set -Dcosmos.neural.selfplay.games=N to run offline training", games > 0)

        val seed = System.getProperty("cosmos.neural.selfplay.seed")?.toIntOrNull() ?: 20261205
        val epochs = System.getProperty("cosmos.neural.selfplay.epochs")?.toIntOrNull() ?: 3
        val maxTurns = System.getProperty("cosmos.neural.selfplay.maxTurns")?.toIntOrNull() ?: 500
        val output = File("build/neural-training/cosmos-narde-mlp.txt")
        val previousModel = output.takeIf { it.isFile }?.readText()
        val report = NeuralSelfPlayTrainer.train(
            games = games,
            seed = seed,
            epochs = epochs,
            maxTurnsPerGame = maxTurns,
            initialModelSnapshot = previousModel
        )

        output.parentFile?.mkdirs()
        output.writeText(report.modelSnapshot)

        println(
            "NEURAL_SELFPLAY completed=${report.completedGames}/${report.requestedGames}, " +
                "positions=${report.positions}, whiteWins=${report.whiteWins}, " +
                "blackWins=${report.blackWins}, avgTurns=${report.averageTurns}, " +
                "mse=${report.meanSquaredTrainingError}, continuedFromCheckpoint=${report.initializedFromCheckpoint}, model=${output.absolutePath}"
        )
        assertTrue("At least one game must complete", report.completedGames > 0)
        assertTrue("Training set must contain positions", report.positions > 0)
        assertTrue(output.isFile && output.length() > 0)
    }
}
