package ru.cosmosa27.backgammon

import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File

/** Opt-in long-running 128x128 training; never runs in ordinary unit-test CI. */
class Neural128TrainingTest {
    @Test
    fun train128NetworkWithTeacherTdLambdaAndReplayWhenRequested() {
        val games = System.getProperty("cosmos.neural128.games")?.toIntOrNull() ?: 0
        assumeTrue("Set -Dcosmos.neural128.games=600 to run training", games > 0)

        val teacherCount = System.getProperty("cosmos.neural128.teacher")?.toIntOrNull() ?: 400
        val validationCount = System.getProperty("cosmos.neural128.validation")?.toIntOrNull() ?: 400
        val epochs = System.getProperty("cosmos.neural128.epochs")?.toIntOrNull() ?: 5
        val maxTurns = System.getProperty("cosmos.neural128.maxTurns")?.toIntOrNull() ?: 700
        val seed = System.getProperty("cosmos.neural128.seed")?.toIntOrNull() ?: 20261207

        val directory = File("build/neural-training-128")
        directory.mkdirs()
        val modelFile = File(directory, "cosmos-narde-mlp-v2.txt")
        val previous = modelFile.takeIf { it.isFile }?.readText()
        val report = Neural128Training.train(
            selfPlayGames = games,
            teacherCount = teacherCount,
            validationCount = validationCount,
            teacherEpochs = epochs,
            seed = seed,
            maxTurnsPerGame = maxTurns,
            initialSnapshot = previous
        )

        modelFile.writeText(report.modelSnapshot)
        File(directory, "cosmos-narde-mlp-v2-latest.txt").writeText(report.latestSnapshot)
        val reportText = buildString {
            appendLine("COSMOS 128x128 TRAINING")
            appendLine("architecture=194-128-128-1")
            appendLine("output=win_probability")
            appendLine("optimizer=Adam")
            appendLine("loss=BCEWithLogits")
            appendLine("learningRate=CosineDecay")
            appendLine("teacherPositions=" + report.teacherPositions)
            appendLine("validationPositions=" + report.validationPositions)
            appendLine("requestedSelfPlayGames=" + report.requestedSelfPlayGames)
            appendLine("completedSelfPlayGames=" + report.completedSelfPlayGames)
            appendLine("selfPlayPositions=" + report.selfPlayPositions)
            appendLine("baselineBrier=" + report.baselineBrier)
            appendLine("bestValidationBrier=" + report.bestValidationBrier)
            appendLine("finalValidationBrier=" + report.finalValidationBrier)
            appendLine("teacherMoveAgreement=" + report.moveAgreement)
            appendLine("validationOutputMin=" + report.outputMin)
            appendLine("validationOutputMax=" + report.outputMax)
            appendLine("validationOutputMean=" + report.outputMean)
            appendLine()
            appendLine("DIAGNOSTICS")
            append(report.diagnostics)
        }
        File(directory, "neural-128-training-report.txt").writeText(reportText)
        println(reportText)

        assertTrue("At least one self-play game must complete", report.completedSelfPlayGames > 0)
        assertTrue("Teacher dataset must be populated", report.teacherPositions >= teacherCount / 2)
        assertTrue("Validation set must be populated", report.validationPositions >= validationCount / 2)
        assertTrue("Best checkpoint must be a V2 model", report.modelSnapshot.startsWith("COSMOS_NARDE_MLP_V2"))
        assertTrue("Training report must exist", File(directory, "neural-128-training-report.txt").length() > 0)
    }
}
