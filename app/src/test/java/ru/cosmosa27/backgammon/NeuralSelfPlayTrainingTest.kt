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
        val maxTurns = System.getProperty("cosmos.neural.selfplay.maxTurns")?.toIntOrNull() ?: 700
        val teacherLimit = System.getProperty("cosmos.neural.selfplay.teacherLimit")?.toIntOrNull() ?: 3000
        val teacherBudget = System.getProperty("cosmos.neural.selfplay.teacherBudgetMs")?.toLongOrNull() ?: 18L
        val output = File("build/neural-training/cosmos-narde-mlp.txt")
        val previousModel = output.takeIf { it.isFile }?.readText()
        val report = NeuralSelfPlayTrainer.train(
            games = games,
            seed = seed,
            epochs = epochs,
            maxTurnsPerGame = maxTurns,
            initialModelSnapshot = previousModel,
            teacherLimit = teacherLimit,
            teacherBudgetMillis = teacherBudget
        )

        output.parentFile?.mkdirs()
        output.writeText(report.modelSnapshot)
        val metrics = buildString {
            appendLine("completedGames=${report.completedGames}/${report.requestedGames}")
            appendLine("positions=${report.positions}")
            appendLine("teacherPositions=${report.teacherPositions}")
            appendLine("replayBufferPositions=${report.replayBufferPositions}")
            appendLine("validationPositions=${report.validationPositions}")
            appendLine("huberTrainingLoss=${report.meanHuberTrainingLoss}")
            appendLine("validationMseBefore=${report.validationMseBefore}")
            appendLine("validationMseAfter=${report.validationMseAfter}")
            appendLine("bestMoveAgreementBefore=${report.bestMoveAgreementBefore}")
            appendLine("bestMoveAgreementAfter=${report.bestMoveAgreementAfter}")
            appendLine("legacyControlMse=${report.legacyControlMse}")
            appendLine("legacyControlAgreement=${report.legacyControlAgreement}")
            appendLine("continuedFromCheckpoint=${report.initializedFromCheckpoint}")
        }
        File("build/neural-training/neural-training-report.txt").writeText(metrics)

        println(
            "NEURAL_SELFPLAY completed=${report.completedGames}/${report.requestedGames}, " +
                "positions=${report.positions}, whiteWins=${report.whiteWins}, " +
                "blackWins=${report.blackWins}, avgTurns=${report.averageTurns}, " +
                "huberLoss=${report.meanHuberTrainingLoss}, teacherPositions=${report.teacherPositions}, replayBuffer=${report.replayBufferPositions}, validationPositions=${report.validationPositions}, validationMseBefore=${report.validationMseBefore}, validationMseAfter=${report.validationMseAfter}, bestMoveAgreementBefore=${report.bestMoveAgreementBefore}, bestMoveAgreementAfter=${report.bestMoveAgreementAfter}, legacyControlMse=${report.legacyControlMse}, legacyControlAgreement=${report.legacyControlAgreement}, continuedFromCheckpoint=${report.initializedFromCheckpoint}, model=${output.absolutePath}"
        )
        assertTrue("At least one game must complete", report.completedGames > 0)
        assertTrue("Training set must contain positions", report.positions > 0)
        assertTrue(output.isFile && output.length() > 0)
    }
}
