package ru.cosmosa27.backgammon

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import kotlin.random.Random

/**
 * Focused Alice64 diagnostics. This is intentionally not a championship:
 * it evaluates three controlled positions and records 50 positions from one
 * deterministic Alice-vs-Orion game trajectory.
 */
class Alice64DiagnosticTest {

    @Test
    fun printsExtremeSymmetryAndRealGamePositionDiagnostics() {
        val root = findRepositoryRoot()
        val modelDirectory = File(root, "app/build/nardeai-student-models")
        val aliceFile = File(root, "models/alice/cosmos-narde-mlp-v2-logit.txt")
        val orionFile = File(modelDirectory, "cosmos-narde-mlp-128.txt")
        assertTrue("Alice checkpoint is missing: ${aliceFile.absolutePath}", aliceFile.isFile)
        assertTrue("Orion checkpoint is missing: ${orionFile.absolutePath}", orionFile.isFile)

        val aliceSnapshot = aliceFile.readText()
        val orionSnapshot = orionFile.readText()
        assertTrue("Expected NardeAI-compatible Orion checkpoint header", orionSnapshot.startsWith("COSMOS_NARDE_MLP_NARDEAI_V1\n"))
        println("ALICE_DIAG modelHeaders alice=${aliceSnapshot.lineSequence().first()} orion=${orionSnapshot.lineSequence().first()}")
        val alice = AliceEnsembleEvaluator.deserialize(aliceSnapshot)
        val orion = NeuralPositionEvaluator.deserialize(orionSnapshot)

        // A: White has borne off 14 checkers and has one checker on its first home point.
        // Black's 15 checkers remain together on its starting point.
        val pointsA = MutableList(24) { 0 }
        pointsA[23] = 1
        pointsA[12] = -15
        val positionA = Position(pointsA, whiteOff = 14, blackOff = 0)
        val positionB = mirror(positionA)

        assertEquals(15, positionA.checkers(Side.WHITE))
        assertEquals(15, positionA.checkers(Side.BLACK))
        assertEquals(15, positionB.checkers(Side.WHITE))
        assertEquals(15, positionB.checkers(Side.BLACK))
        // White moves 23 -> bear-off (1 pip); Black is still at its head (24 pips/checker).
        assertEquals(1, pipCount(positionA, Side.WHITE))
        assertEquals(360, pipCount(positionA, Side.BLACK))

        val encodedA = NeuralPositionEvaluator.encode(positionA, Side.WHITE)
        val encodedB = NeuralPositionEvaluator.encode(positionB, Side.BLACK)
        val nardeAiEncodedA = NeuralPositionEvaluator.encodeNardeAiCompatible(positionA, Side.WHITE)
        val mirrorFeatureDelta = maxAbsDifference(encodedA, encodedB)
        val legacyVsNardeAiFeatureDelta = maxAbsDifference(encodedA, nardeAiEncodedA)
        assertTrue("Canonical encoder differs on mirrored A/B: $mirrorFeatureDelta", mirrorFeatureDelta < 1e-6)

        val positionC = Position.initial()
        println("ALICE_DIAG A AliceLegacy=${fmt(alice.diagnosticValue(positionA, Side.WHITE))} Orion=${fmt(orion.diagnosticValue(positionA, Side.WHITE))}")
        println("ALICE_DIAG A compatible Alice=${fmt(alice.diagnosticValueFromInput(nardeAiEncodedA))} Orion=${fmt(orion.valueFeatures(nardeAiEncodedA))}")
        val encodedBCompatible = NeuralPositionEvaluator.encodeNardeAiCompatible(positionB, Side.BLACK)
        val encodedCCompatible = NeuralPositionEvaluator.encodeNardeAiCompatible(positionC, Side.WHITE)
        println("ALICE_DIAG B AliceLegacy=${fmt(alice.diagnosticValue(positionB, Side.BLACK))} Orion=${fmt(orion.diagnosticValue(positionB, Side.BLACK))}")
        println("ALICE_DIAG B compatible Alice=${fmt(alice.diagnosticValueFromInput(encodedBCompatible))} Orion=${fmt(orion.valueFeatures(encodedBCompatible))}")
        println("ALICE_DIAG C AliceLegacy=${fmt(alice.diagnosticValue(positionC, Side.WHITE))} Orion=${fmt(orion.diagnosticValue(positionC, Side.WHITE))}")
        println("ALICE_DIAG C compatible Alice=${fmt(alice.diagnosticValueFromInput(encodedCCompatible))} Orion=${fmt(orion.valueFeatures(encodedCCompatible))}")
        println("ALICE_DIAG mirrorFeatureMaxAbsDelta=$mirrorFeatureDelta")
        println("ALICE_DIAG legacyVsNardeAiFeatureMaxAbsDelta=$legacyVsNardeAiFeatureDelta")
        println("ALICE_DIAG explicitPipCountFeature=false inputFeatures=${NeuralPositionEvaluator.INPUTS}")

        val trajectory = playAliceVsOrionAndCapture(
            alice = alice,
            orion = orion,
            seed = 20261208,
            captureLimit = 50
        )
        assertTrue("Expected at least one captured position from the Alice-vs-Orion game", trajectory.positions.isNotEmpty())
        assertTrue("Diagnostic game did not finish", trajectory.completed)

        val aliceValues = trajectory.positions.map { (position, side) ->
            alice.diagnosticValue(position, side)
        }
        val aliceCompatibleValues = trajectory.positions.map { (position, side) ->
            alice.diagnosticValueFromInput(NeuralPositionEvaluator.encodeNardeAiCompatible(position, side))
        }
        val orionValues = trajectory.positions.map { (position, side) ->
            orion.diagnosticValue(position, side)
        }
        val orionCompatibleValues = trajectory.positions.map { (position, side) ->
            orion.valueFeatures(NeuralPositionEvaluator.encodeNardeAiCompatible(position, side))
        }
        val maxStacks = trajectory.positions.map { (position, _) ->
            (0 until 24).maxOf { kotlin.math.abs(position.points[it]) }
        }
        val pipAdvantages = trajectory.positions.map { (position, side) ->
            (pipCount(position, side.opponent()) - pipCount(position, side)).toDouble()
        }
        val calmIndices = maxStacks.indices.filter { maxStacks[it] < 5 }
        val crowdedIndices = maxStacks.indices.filter { maxStacks[it] >= 5 }

        println("ALICE_DIAG trajectory seed=20261208 turns=${trajectory.turns} captured=${trajectory.positions.size} result=${trajectory.result}")
        println("ALICE_DIAG sample_index side alice_legacy alice_compatible_input orion_compatible")
        trajectory.positions.forEachIndexed { index, (position, side) ->
            println(
                "ALICE_DIAG sample=${index + 1} side=$side " +
                    "aliceLegacy=${fmt(aliceValues[index])} " +
                    "aliceCompatibleInput=${fmt(aliceCompatibleValues[index])} " +
                    "orionCompatible=${fmt(orionCompatibleValues[index])} " +
                    "maxStack=${maxStacks[index]} pipAdvantage=${pipAdvantages[index]} " +
                    "whiteOff=${position.whiteOff} blackOff=${position.blackOff}"
            )
        }
        println("ALICE_DIAG AliceLegacyStats ${stats(aliceValues)}")
        println("ALICE_DIAG AliceOnCompatibleInputCounterfactualStats ${stats(aliceCompatibleValues)}")
        println("ALICE_DIAG OrionCompatibleStats ${stats(orionCompatibleValues)}")
        println("ALICE_DIAG corr_calm aliceLegacy/orionCompatible=${fmt(correlationAt(aliceValues, orionCompatibleValues, calmIndices))}")
        println("ALICE_DIAG corr_crowded aliceLegacy/orionCompatible=${fmt(correlationAt(aliceValues, orionCompatibleValues, crowdedIndices))}")
        println("ALICE_DIAG corr_calm aliceCompatible/orionCompatible=${fmt(correlationAt(aliceCompatibleValues, orionCompatibleValues, calmIndices))}")
        println("ALICE_DIAG corr_crowded aliceCompatible/orionCompatible=${fmt(correlationAt(aliceCompatibleValues, orionCompatibleValues, crowdedIndices))}")
        println("ALICE_DIAG corr_pip aliceLegacy=${fmt(pearson(aliceValues, pipAdvantages))} aliceCompatible=${fmt(pearson(aliceCompatibleValues, pipAdvantages))} orionCompatible=${fmt(pearson(orionCompatibleValues, pipAdvantages))}")
        val orionNativeEncodingDelta = maxAbsDifference(
            orionValues.map { it.toFloat() }.toFloatArray(),
            orionCompatibleValues.map { it.toFloat() }.toFloatArray()
        )
        println("ALICE_DIAG orionNativeVsCompatibleMaxAbsDelta=$orionNativeEncodingDelta")
        println("ALICE_DIAG calmPositions=${calmIndices.size} crowdedPositions=${crowdedIndices.size} maxStackThreshold=5")
    }

    private data class CapturedPosition(val position: Position, val side: Side)

    private data class Trajectory(
        val positions: List<CapturedPosition>,
        val completed: Boolean,
        val turns: Int,
        val result: String
    )

    private fun playAliceVsOrionAndCapture(
        alice: AliceEnsembleEvaluator,
        orion: NeuralPositionEvaluator,
        seed: Int,
        captureLimit: Int
    ): Trajectory {
        val diceRandom = Random(seed)
        var position = Position.initial()
        var openingA = diceRandom.nextInt(1, 7)
        var openingB = diceRandom.nextInt(1, 7)
        while (openingA == openingB) {
            openingA = diceRandom.nextInt(1, 7)
            openingB = diceRandom.nextInt(1, 7)
        }
        val openingSide = if (openingA > openingB) Side.WHITE else Side.BLACK
        var side = openingSide
        var secondPlayersFirstTurnPending = true
        var dice = listOf(openingA, openingB)
        var turns = 0
        val captured = mutableListOf<CapturedPosition>()
        val aliceSearchEvaluator = silentEvaluator(alice)
        val orionSearchEvaluator = silentEvaluator(orion)

        while (turns < 700 && position.whiteOff < 15 && position.blackOff < 15) {
            // Keep the opening, then sample every fifth turn to cover later game phases.
            if (captured.size < captureLimit && (turns < 20 || turns % 5 == 0)) {
                captured += CapturedPosition(position, side)
            }

            val isDouble = dice.distinct().size == 1
            val isSecondPlayersFirstTurn =
                secondPlayersFirstTurnPending && side == openingSide.opponent()
            val allowTwoFromHead = isSecondPlayersFirstTurn &&
                isDouble && dice[0] in setOf(3, 4, 6)
            if (isSecondPlayersFirstTurn) secondPlayersFirstTurnPending = false

            var headMoves = 0
            var paths = Rules.legalMovePaths(position, side, dice, headMoves, allowTwoFromHead)
            val remainingDice = dice.toMutableList()
            var guard = 0
            while (paths.isNotEmpty() && paths.any { it.isNotEmpty() } && guard++ < 4) {
                val legalFirstMoves = paths.mapNotNull { it.firstOrNull() }.distinct()
                if (legalFirstMoves.isEmpty()) break
                val evaluator = if (side == Side.WHITE) aliceSearchEvaluator else orionSearchEvaluator
                val chosen = NeuralExpectiminimax.chooseMove(
                    position = position,
                    side = side,
                    dice = remainingDice,
                    headMoves = headMoves,
                    allowTwoFromHead = allowTwoFromHead,
                    legalFirstMoves = legalFirstMoves,
                    evaluator = evaluator,
                    depth = 1
                )
                val matching = paths.filter { it.firstOrNull() == chosen }
                check(matching.isNotEmpty()) { "Selected move is not part of a legal path" }
                position = Rules.apply(position, side, chosen)
                paths = matching.map { it.drop(1) }
                check(remainingDice.remove(chosen.die))
                if (chosen.from == side.head) headMoves++
                if (position.off(side) >= 15) break
            }

            turns++
            if (position.whiteOff >= 15 || position.blackOff >= 15) break
            side = side.opponent()
            val a = diceRandom.nextInt(1, 7)
            val b = diceRandom.nextInt(1, 7)
            dice = if (a == b) listOf(a, a, a, a) else listOf(a, b)
        }

        val completed = position.whiteOff >= 15 || position.blackOff >= 15
        val result = when {
            position.whiteOff >= 15 -> "Alice/WHITE"
            position.blackOff >= 15 -> "Orion/BLACK"
            else -> "unfinished"
        }
        return Trajectory(captured, completed, turns, result)
    }

    private fun silentEvaluator(delegate: AliceEnsembleEvaluator): PositionValueEvaluator =
        object : PositionValueEvaluator {
            override fun value(position: Position, sideToMove: Side): Double =
                delegate.diagnosticValue(position, sideToMove)

            override fun value(position: Position, sideToMove: Side, perspective: Side): Double =
                delegate.diagnosticValue(position, perspective)
        }

    private fun silentEvaluator(delegate: NeuralPositionEvaluator): PositionValueEvaluator =
        object : PositionValueEvaluator {
            override fun value(position: Position, sideToMove: Side): Double =
                delegate.diagnosticValue(position, sideToMove)

            override fun value(position: Position, sideToMove: Side, perspective: Side): Double =
                delegate.diagnosticValue(position, perspective)
        }

    private fun mirror(position: Position): Position {
        val points = MutableList(24) { 0 }
        for (index in 0 until 24) points[(index + 12) % 24] = -position.points[index]
        return Position(points, whiteOff = position.blackOff, blackOff = position.whiteOff)
    }

    private fun maxAbsDifference(first: FloatArray, second: FloatArray): Float {
        require(first.size == second.size)
        return first.indices.maxOf { kotlin.math.abs(first[it] - second[it]) }
    }

    private fun correlationAt(xs: List<Double>, ys: List<Double>, indices: List<Int>): Double =
        if (indices.size < 2) Double.NaN else pearson(indices.map { xs[it] }, indices.map { ys[it] })

    private fun pearson(xs: List<Double>, ys: List<Double>): Double {
        require(xs.size == ys.size)
        if (xs.size < 2) return Double.NaN
        val mx = xs.average()
        val my = ys.average()
        var covariance = 0.0
        var varianceX = 0.0
        var varianceY = 0.0
        for (i in xs.indices) {
            val dx = xs[i] - mx
            val dy = ys[i] - my
            covariance += dx * dy
            varianceX += dx * dx
            varianceY += dy * dy
        }
        return if (varianceX == 0.0 || varianceY == 0.0) Double.NaN
        else covariance / kotlin.math.sqrt(varianceX * varianceY)
    }

    /** Remaining movement pips to bear-off; checkers already borne off contribute zero. */
    private fun pipCount(position: Position, side: Side): Int =
        position.points.indices.sumOf { point ->
            maxOf(0, position.points[point] * side.sign) * (24 - side.progress(point))
        }

    private fun stats(values: List<Double>): String {
        val mean = values.average()
        val variance = values.sumOf { (it - mean) * (it - mean) } / values.size
        return "min=${fmt(values.minOrNull() ?: 0.0)} " +
            "max=${fmt(values.maxOrNull() ?: 0.0)} mean=${fmt(mean)} " +
            "sd=${fmt(kotlin.math.sqrt(variance))}"
    }

    private fun fmt(value: Double): String = "%.6f".format(java.util.Locale.US, value)

    private fun findRepositoryRoot(): File {
        var current: File? = File(System.getProperty("user.dir")).canonicalFile
        while (current != null) {
            if (File(current, "settings.gradle.kts").isFile) return current
            current = current.parentFile
        }
        error("Repository root not found from the test working directory")
    }
}
