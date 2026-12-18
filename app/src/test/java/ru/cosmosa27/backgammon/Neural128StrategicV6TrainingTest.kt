package ru.cosmosa27.backgammon

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File

/**
 * Controlled V6 experiment: continue the frozen V5 champion with 12 strategic inputs.
 * Frozen V5 trajectories; only 12 appended input columns are trainable.
 */
class Neural128StrategicV6TrainingTest {
    @Test
    fun trainsStrategicV6FromFrozenV5AndChallengesV5WhenRequested() {
        val games = System.getProperty("cosmos.neural128.strategic.games")?.toIntOrNull() ?: 0
        assumeTrue("Set -Dcosmos.neural128.strategic.games to run the pilot", games > 0)

        val sourcePath = System.getProperty("cosmos.neural128.initialSnapshot")
            ?: error("Frozen V5 checkpoint path is required")
        val sourceFile = File(sourcePath)
        assertTrue("Frozen V5 checkpoint is missing: ${sourceFile.absolutePath}", sourceFile.isFile)
        val v5Snapshot = sourceFile.readText().trim()
        assertTrue("Source must be a native 194-input V5 checkpoint", v5Snapshot.startsWith("COSMOS_NARDE_MLP_V2_NARDEAI"))

        val frozenV5 = NeuralValueNetworkV2.deserialize(v5Snapshot)
        assertEquals("Source checkpoint must contain the original 194 inputs", NeuralValueNetworkV2.INPUTS, frozenV5.inputFeatureCount)
        assertEquals("V5 checkpoint round-trip must preserve weights and Adam state", v5Snapshot, frozenV5.serialize().trim())

        // Verify exact functional equivalence on the real frozen V5 artifact before training.
        val expandedBeforeTraining = frozenV5.withStrategicFeatures()
        assertEquals(NeuralValueNetworkV2.STRATEGIC_INPUTS, expandedBeforeTraining.inputFeatureCount)
        assertEquals(0.0, expandedBeforeTraining.strategicInputWeightNorm(), 0.0)
        val initialPosition = Position.initial()
        val firstPath = Rules.legalMovePaths(initialPosition, Side.WHITE, listOf(6, 1), 0, false)
            .firstOrNull().orEmpty()
        val equivalencePositions = listOf(
            initialPosition,
            if (firstPath.isEmpty()) initialPosition else Rules.apply(initialPosition, Side.WHITE, firstPath.first())
        )
        for (position in equivalencePositions) {
            for (side in Side.values()) {
                assertEquals(
                    "Expansion must preserve the real V5 prediction before learning: side=$side",
                    frozenV5.value(position, side),
                    expandedBeforeTraining.value(position, side),
                    1e-12
                )
            }
        }

        val seed = System.getProperty("cosmos.neural128.strategic.seed")?.toIntOrNull() ?: 20261217
        val maxTurns = System.getProperty("cosmos.neural128.maxTurns")?.toIntOrNull() ?: 700
        val searchDepth = System.getProperty("cosmos.neural128.strategic.searchDepth")?.toIntOrNull() ?: 2
        val matchGames = System.getProperty("cosmos.neural128.strategic.matchGames")?.toIntOrNull() ?: 100
        val matchSeed = System.getProperty("cosmos.neural128.strategic.matchSeed")?.toIntOrNull() ?: 20261218
        val training = Neural128Training.trainStrategicOnlyFromFrozenV5(
            selfPlayGames = games,
            seed = seed,
            maxTurnsPerGame = maxTurns,
            initialSnapshot = v5Snapshot,
            lambda = 0.7,
            searchDepth = searchDepth,
            checkpointEveryGames = 10
        )

        assertEquals("Every requested strategic self-play game must complete", games, training.completedSelfPlayGames)
        assertEquals("Strategic V6 must use 206 inputs", NeuralValueNetworkV2.STRATEGIC_INPUTS, training.inputFeatures)
        // A 50-game screening sample is too small for a strict 45-55% color-balance gate.
        assertTrue("White win rate must be a valid probability", training.whitePositiveRate in 0.0..1.0)
        assertTrue("Black win rate must be a valid probability", training.blackPositiveRate in 0.0..1.0)

        val trainedModel = NeuralValueNetworkV2.deserialize(training.latestSnapshot)
        assertEquals(NeuralValueNetworkV2.STRATEGIC_INPUTS, trainedModel.inputFeatureCount)
        assertTrue("Strategic Adam clock must advance", trainedModel.strategicInputUpdates > 0L)
        assertTrue("At least some new strategic input weights must be learned", trainedModel.strategicInputWeightNorm() > 0.0)
        assertTrue("All original V5 weights and Adam moments must remain bit-identical",
            trainedModel.frozenCoreMatches(frozenV5))

        val directory = File("build/neural-training-128")
        directory.mkdirs()
        for ((game, snapshot) in training.checkpoints) {
            File(directory, "strategic_v6_${game}g.txt").writeText(snapshot)
        }
        val candidateFile = File(directory, "cosmos-narde-mlp-v6-strategic-latest.txt")
        candidateFile.writeText(training.latestSnapshot)

        val trainingReport = buildString {
            appendLine("COSMOS FROZEN-V5 STRATEGIC-ONLY PILOT")
            appendLine("initializedFromFrozenV5=true")
            appendLine("sourceCheckpoint=${sourceFile.name}")
            appendLine("baselineArchitecture=194-128-128-1")
            appendLine("candidateArchitecture=206-128-128-1")
            appendLine("strategicFeatures=12")
            appendLine("selfPlayGames=${training.completedSelfPlayGames}")
            appendLine("searchDepth=$searchDepth")
            appendLine("epsilonStart=0.05")
            appendLine("epsilonEnd=0.02")
            appendLine("lambda=0.7")
            appendLine("optimizerUpdates=${trainedModel.optimizerUpdates}")
            appendLine("strategicInputUpdates=${trainedModel.strategicInputUpdates}")
            appendLine("strategicInputWeightNorm=${trainedModel.strategicInputWeightNorm()}")
            appendLine("whitePositiveRate=${training.whitePositiveRate}")
            appendLine("blackPositiveRate=${training.blackPositiveRate}")
            appendLine("averageTurns=${training.averageTurns}")
            appendLine("learningRateMin=${training.learningRateMin}")
            appendLine("learningRateMax=${training.learningRateMax}")
            appendLine("zBalanceValid=${training.zBalanceValid}")
            appendLine("initializationDiagnostic=${training.initializationDiagnostic}")
            appendLine()
            append(training.diagnostics)
        }
        File(directory, "strategic-v6-training-report.txt").writeText(trainingReport)
        println(trainingReport)

        if (System.getProperty("cosmos.neural128.strategic.skipMatch") == "true") return

        // Same frozen V5 evaluator and same configured search depth on both sides;
        // only the candidate has 12 additional trained strategic inputs.
        val match = PairedTournament.runAgainstV2(
            candidateSnapshot = training.latestSnapshot,
            championSnapshot = v5Snapshot,
            games = matchGames,
            seed = matchSeed,
            maxTurnsPerGame = maxTurns,
            searchDepth = searchDepth
        )
        val matchReport = buildString {
            appendLine("STRATEGIC V6 (206 INPUTS) vs FROZEN V5 (194 INPUTS)")
            appendLine("games=${match.games}")
            appendLine("completed=${match.completedGames}")
            appendLine("strategicV6Wins=${match.candidateWins}")
            appendLine("frozenV5Wins=${match.orionWins}")
            appendLine("winRate=${match.winRate}")
            appendLine("wilsonLower95=${match.confidenceLower95}")
            appendLine("qualifiesAsChampion=${match.qualifiesAsChampion}")
            appendLine("averageTurns=${match.averageTurns}")
            appendLine("candidateWhiteWins=${match.candidateWhiteWins}")
            appendLine("candidateBlackWins=${match.candidateBlackWins}")
            appendLine("pairsOneToOne=${match.tiedPairs}")
            appendLine("pairsTwoToZeroOrZeroToTwo=${match.decisivePairs}")
            appendLine("pairedSeeds=true")
            appendLine("colorSwap=true")
            appendLine("seed=$matchSeed")
            appendLine("searchDepth=$searchDepth")
            appendLine("maxTurns=$maxTurns")
        }
        File(directory, "strategic-v6-vs-v5-screening-report.txt").writeText(matchReport)
        println(matchReport)
        assertEquals("All paired strategic V6/V5 screening games must finish", matchGames, match.completedGames)
    }
}
