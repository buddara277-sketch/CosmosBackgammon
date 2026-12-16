package ru.cosmosa27.backgammon

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

class FourChampionModelsTest {
    private fun readAsset(name: String): String {
        val file = File("src/main/assets/$name")
        assertTrue("Missing packaged model: ${file.absolutePath}", file.isFile)
        return file.readText()
    }

    @Test
    fun allFourChampionSnapshotsLoadAndEvaluate() {
        val orion = NeuralPositionEvaluator.deserialize(readAsset("orion128.txt"))
        val v3 = NeuralValueNetworkV2.deserialize(readAsset("v3.txt"))
        val v4 = NeuralValueNetworkV2.deserialize(readAsset("v4.txt"))
        val v5 = NeuralValueNetworkV2.deserialize(readAsset("v5.txt"))
        val initial = Position.initial()

        assertTrue(orion.value(initial, Side.WHITE).isFinite())
        for ((name, model) in listOf("V3" to v3, "V4" to v4, "V5" to v5)) {
            assertEquals("$name input feature count", 194, model.inputFeatureCount)
            assertTrue("$name must return a finite value", model.value(initial, Side.WHITE).isFinite())
        }
    }
}
