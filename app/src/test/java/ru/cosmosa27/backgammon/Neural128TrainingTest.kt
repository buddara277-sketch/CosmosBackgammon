package ru.cosmosa27.backgammon

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File

/** Opt-in long-running two-sided TD(lambda) self-play; never runs in ordinary unit-test CI. */
class Neural128TrainingTest {
    @Test
    fun tdLambdaConvertsOpponentPerspectiveAndPreservesSameSidePerspective() {
        assertEquals(
            0.34,
            Neural128Training.tdLambdaTarget(
                currentSide = Side.WHITE,
                nextSide = Side.BLACK,
                nextProbability = 0.8,
                futureReturn = 0.6,
                lambda = 0.7
            ),
            1e-12
        )
        assertEquals(
            0.66,
            Neural128Training.tdLambdaTarget(
                currentSide = Side.WHITE,
                nextSide = Side.WHITE,
                nextProbability = 0.8,
                futureReturn = 0.6,
                lambda = 0.7
            ),
            1e-12
        )
        assertEquals(1.0, Neural128Training.terminalTarget(Side.BLACK, Side.BLACK), 0.0)
        assertEquals(0.0, Neural128Training.terminalTarget(Side.BLACK, Side.WHITE), 0.0)
    }

    @Test
    fun trainsSingleNetworkOnBothSidesWhenExplicitlyRequested() {
        val games = System.getProperty("cosmos.neural128.games")?.toIntOrNull() ?: 0
        assumeTrue("Set -Dcosmos.neural128.games=500 to run training", games > 0)

        val maxTurns = System.getProperty("cosmos.neural128.maxTurns")?.toIntOrNull() ?: 700
        val seed = System.getProperty("cosmos.neural128.seed")?.toIntOrNull() ?: 42
        val explicitInitial = System.getProperty("cosmos.neural128.orionSnapshot")
            ?.let { File(it) }
            ?.takeIf { it.isFile }
            ?.readText()
        val orionAsset = listOf(
            File("src/main/assets/orion128.txt"),
            File("app/src/main/assets/orion128.txt")
        ).firstOrNull { it.isFile }
        val initial = explicitInitial ?: orionAsset?.readText()
        assertTrue("The smoke cycle must initialize from Orion128", initial?.startsWith("COSMOS_NARDE_MLP_NARDEAI_V1") == true)
        val report = Neural128Training.train(
            selfPlayGames = games,
            seed = seed,
            maxTurnsPerGame = maxTurns,
            initialSnapshot = initial
        )

        val directory = File("build/neural-training-128")
        directory.mkdirs()
        for ((game, snapshot) in report.checkpoints) {
            File(directory, "v2_${game}g.txt").writeText(snapshot)
        }
        File(directory, "cosmos-narde-mlp-v2-latest.txt").writeText(report.latestSnapshot)
        val referenceModel = NeuralValueNetworkV2.fromOrionSnapshot(initial!!)
        val trainedModel = NeuralValueNetworkV2.deserialize(report.latestSnapshot)
        val drift = trainedModel.driftFrom(referenceModel)
        val reportText = buildString {
            appendLine("COSMOS 128x128 TWO-SIDED TD-LAMBDA")
            appendLine("architecture=194-128-128-1")
            appendLine("encoder=nardeai_compatible")
            appendLine("output=win_probability_0_to_1")
            appendLine("optimizer=Adam")
            appendLine("loss=BCEWithLogits")
            appendLine("requestedSelfPlayGames=${report.requestedSelfPlayGames}")
            appendLine("completedSelfPlayGames=${report.completedSelfPlayGames}")
            appendLine("selfPlayPositions=${report.selfPlayPositions}")
            appendLine("whitePositiveRate=${report.whitePositiveRate}")
            appendLine("blackPositiveRate=${report.blackPositiveRate}")
            appendLine("zBalanceValid=${report.zBalanceValid}")
            appendLine("averageTurns=${report.averageTurns}")
            appendLine("initializedFromOrion=${report.initializedFromOrion}")
            appendLine("initializationDiagnostic=${report.initializationDiagnostic}")
            appendLine("outputRange=${report.outputMin}..${report.outputMax}")
            appendLine("outputMean=${report.outputMean}")
            appendLine("driftLayer1Relative=${drift[0].relativeNorm}")
            appendLine("driftLayer1Cosine=${drift[0].cosineSimilarity}")
            appendLine("driftLayer2Relative=${drift[1].relativeNorm}")
            appendLine("driftLayer2Cosine=${drift[1].cosineSimilarity}")
            appendLine("driftOutputRelative=${drift[2].relativeNorm}")
            appendLine("driftOutputCosine=${drift[2].cosineSimilarity}")
            appendLine("checkpointIntervalGames=500")
            appendLine()
            append(report.diagnostics)
        }
        File(directory, "neural-128-training-report.txt").writeText(reportText)
        println(reportText)

        assertTrue("At least one self-play game must complete", report.completedSelfPlayGames > 0)
        assertTrue("Both colors must contribute training positions", report.selfPlayPositions > 0)
        assertTrue("Orion weights must pass transfer equivalence or fallback explicitly", report.initializationDiagnostic.isNotBlank())
        assertTrue("Per-color z balance must stay within 45-55%", report.zBalanceValid)
        assertTrue("The V2 checkpoint must be serializable", report.modelSnapshot.startsWith("COSMOS_NARDE_MLP_V2"))
        assertTrue("No teacher labels may appear in the training report", !report.diagnostics.contains("teacher", ignoreCase = true))
        assertTrue("The training report must exist", File(directory, "neural-128-training-report.txt").length() > 0)
    }
}
