package ru.cosmosa27.backgammon

import org.junit.Assert.assertEquals
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File

/**
 * Independent differential check: production Rules and Bot5 are compared
 * against the published long-nardy-engine package through its public Game API.
 */
class Bot5LongNardyOracleTest {
    @Test
    fun bot5AndProductionLegalMovesMatchIndependentEngineOnInitialRolls() {
        val script = File("tools/bot5-oracle/compare.mjs")
        assumeTrue("Node oracle script is available in CI", script.isFile)
        val nodeAvailable = try {
            ProcessBuilder("node", "--version").start().waitFor() == 0
        } catch (_: Exception) {
            false
        }
        assumeTrue("Node.js is required for the independent npm oracle", nodeAvailable)

        val process = ProcessBuilder("node", script.absolutePath)
            .directory(File(System.getProperty("user.dir")))
            .redirectErrorStream(true)
            .start()
        val writer = process.outputStream.bufferedWriter()
        val reader = process.inputStream.bufferedReader()

        try {
            for (side in Side.values()) {
                for (a in 1..6) {
                    for (b in a..6) {
                        val dice = if (a == b) listOf(a, a, a, a) else listOf(a, b)
                        val allowTwo = a == b && a in setOf(3, 4, 6)
                        val position = Position.initial()
                        val legal = Rules.legalMoves(position, side, dice, 0, allowTwo)
                        if (legal.isEmpty()) continue

                        val chosen = Bot.chooseMove(
                            position, side, legal, dice, 0,
                            difficulty = 5,
                            allowTwoFromHead = allowTwo
                        )
                        val expected = legal.joinToString(";") { "${it.from},${it.to},${it.die}" }
                        val chosenText = "${chosen.from},${chosen.to},${chosen.die}"
                        val line = listOf(
                            position.points.joinToString(","),
                            position.whiteOff.toString(),
                            position.blackOff.toString(),
                            side.name,
                            dice.joinToString(","),
                            "0",
                            if (allowTwo) "1" else "0",
                            expected,
                            chosenText
                        ).joinToString("|")

                        writer.write(line)
                        writer.newLine()
                        writer.flush()
                        val response = reader.readLine()
                        assertEquals(
                            "Independent oracle mismatch for $side, dice=$dice: $response",
                            "OK",
                            response
                        )
                    }
                }
            }
            writer.close()
            assertEquals("Oracle process must exit cleanly", 0, process.waitFor())
        } finally {
            if (process.isAlive) process.destroyForcibly()
            reader.close()
        }
    }
}
