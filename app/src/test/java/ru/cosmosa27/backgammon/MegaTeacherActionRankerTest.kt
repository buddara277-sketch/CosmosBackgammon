package ru.cosmosa27.backgammon

import org.junit.Assert.assertEquals
import org.junit.Test

class MegaTeacherActionRankerTest {
    @Test
    fun encodesCandidatesAfterOneDieHasAlreadyBeenPlayed() {
        val position = Position.initial()
        val singleDiePaths = Rules.legalMovePaths(position, Side.WHITE, listOf(2), 0)
        val singleDiePath = singleDiePaths.firstOrNull { it.isNotEmpty() }
            ?: error("Expected a legal move with one remaining die")
        val singleDieFeatures = MegaTeacherFeatureEncoder.encodeCandidate(
            position, Side.WHITE, listOf(2), 0, false, singleDiePath
        )
        assertEquals(MegaTeacherActionRanker.FEATURE_COUNT, singleDieFeatures.size)

        val threeDoublePaths = Rules.legalMovePaths(position, Side.WHITE, listOf(2, 2, 2), 0)
        val threeDoublePath = threeDoublePaths.firstOrNull { it.isNotEmpty() }
            ?: error("Expected a legal move with three remaining dice from a double")
        val threeDoubleFeatures = MegaTeacherFeatureEncoder.encodeCandidate(
            position, Side.WHITE, listOf(2, 2, 2), 0, false, threeDoublePath
        )
        assertEquals(MegaTeacherActionRanker.FEATURE_COUNT, threeDoubleFeatures.size)
    }
}
