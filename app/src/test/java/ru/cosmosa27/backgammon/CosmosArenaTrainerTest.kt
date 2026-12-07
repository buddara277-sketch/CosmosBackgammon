package ru.cosmosa27.backgammon

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Test

class CosmosArenaTrainerTest {
    @Test
    fun lambdaOneUsesAlternatingTerminalReturn() {
        val targets = CosmosArenaTrainer.computeLambdaTargets(
            values = listOf(0.1, -0.2, 0.3),
            sides = listOf(Side.WHITE, Side.BLACK, Side.WHITE),
            winner = Side.WHITE,
            lambda = 1.0
        )

        assertArrayEquals(doubleArrayOf(1.0, -1.0, 1.0), targets, 1e-9)
    }

    @Test
    fun lambdaZeroUsesOneStepBootstrap() {
        val targets = CosmosArenaTrainer.computeLambdaTargets(
            values = listOf(0.1, -0.2, 0.3),
            sides = listOf(Side.WHITE, Side.BLACK, Side.WHITE),
            winner = Side.WHITE,
            lambda = 0.0
        )

        assertArrayEquals(doubleArrayOf(0.2, -0.3, 1.0), targets, 1e-9)
    }

    @Test
    fun intermediateLambdaMixesBootstrapAndSampledContinuation() {
        val targets = CosmosArenaTrainer.computeLambdaTargets(
            values = listOf(0.0, 0.0, 0.0),
            sides = listOf(Side.WHITE, Side.BLACK, Side.WHITE),
            winner = Side.WHITE,
            lambda = 0.5
        )

        assertArrayEquals(doubleArrayOf(0.25, -0.5, 1.0), targets, 1e-9)
    }

    @Test
    fun teacherSupportsOpponentToMoveFromOtherPerspective() {
        val value = LongNardeTeacherEvaluator(plies = 1)
            .value(Position.initial(), Side.BLACK, Side.WHITE)
        assertEquals(true, value in -1.0..1.0)
    }

    @Test
    fun teacherValueIsBoundedForInitialPosition() {
        val value = LongNardeTeacherEvaluator(plies = 1)
            .value(Position.initial(), Side.WHITE)
        assertEquals(true, value in -1.0..1.0)
    }
    @Test
    fun arenaUsesFeatureEncodingMatchingLoadedCheckpoint() {
        val position = Position.initial()
        val legacy = NeuralPositionEvaluator(hidden = 8, seed = 1)
        val nardeAi = NeuralPositionEvaluator(
            hidden = 8,
            seed = 1,
            nardeAiCompatibleEncoding = true
        )

        assertArrayEquals(
            NeuralPositionEvaluator.encode(position, Side.WHITE),
            legacy.encodePosition(position, Side.WHITE),
            0f
        )
        assertArrayEquals(
            NeuralPositionEvaluator.encodeNardeAiCompatible(position, Side.WHITE),
            nardeAi.encodePosition(position, Side.WHITE),
            0f
        )
    }

}
