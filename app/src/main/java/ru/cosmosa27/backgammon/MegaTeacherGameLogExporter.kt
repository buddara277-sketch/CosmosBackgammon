package ru.cosmosa27.backgammon

/** Stable JSONL serializer: one independently attributable record per captured turn. */
internal object MegaTeacherGameLogExporter {
    internal data class GameProvenance(val gameId: String, val source: String, val sourceReference: String, val engineVersion: String, val sourceCommit: String, val whitePlayerId: String, val blackPlayerId: String, val diceSeed: Long, val result: String, val completed: Boolean)
    internal data class CapturedTurn(val plyIndex: Int, val position: Position, val sideToMove: Side, val dice: List<Int>, val headMoves: Int, val allowTwoFromHead: Boolean)

    fun encodeCompletedGame(provenance: GameProvenance, turns: List<CapturedTurn>): List<String> {
        require(provenance.gameId.isNotBlank() && provenance.source.isNotBlank())
        require(provenance.sourceReference.isNotBlank() && provenance.engineVersion.isNotBlank() && provenance.sourceCommit.isNotBlank())
        require(provenance.whitePlayerId.isNotBlank() && provenance.blackPlayerId.isNotBlank())
        require(provenance.result == "WHITE_WIN" || provenance.result == "BLACK_WIN")
        require(provenance.completed) { "Only completed games can be exported" }
        require(turns.isNotEmpty()) { "A completed game must contain captured turns" }
        return turns.mapIndexed { index, turn ->
            require(turn.plyIndex >= 0 && turn.headMoves >= 0)
            require(turn.dice.isNotEmpty() && turn.dice.all { it in 1..6 })
            val points = turn.position.points.joinToString(",")
            val dice = turn.dice.joinToString(",")
            buildString {
                append("{\"schema\":\"cosmos_mega_teacher_turn_v1\",\"game\":{")
                append("\"gameId\":").append(json(provenance.gameId)).append(",")
                append("\"source\":").append(json(provenance.source)).append(",")
                append("\"sourceReference\":").append(json(provenance.sourceReference)).append(",")
                append("\"engineVersion\":").append(json(provenance.engineVersion)).append(",")
                append("\"sourceCommit\":").append(json(provenance.sourceCommit)).append(",")
                append("\"whitePlayerId\":").append(json(provenance.whitePlayerId)).append(",")
                append("\"blackPlayerId\":").append(json(provenance.blackPlayerId)).append(",")
                append("\"diceSeed\":").append(provenance.diceSeed).append(",")
                append("\"result\":").append(json(provenance.result)).append(",\"completed\":true},\"turn\":{")
                append("\"recordIndex\":").append(index).append(",")
                append("\"plyIndex\":").append(turn.plyIndex).append(",")
                append("\"sideToMove\":").append(json(turn.sideToMove.name)).append(",")
                append("\"points\":[").append(points).append("],")
                append("\"offMe\":").append(turn.position.off(turn.sideToMove)).append(",")
                append("\"offOpponent\":").append(turn.position.off(turn.sideToMove.opponent())).append(",")
                append("\"dice\":[").append(dice).append("],")
                append("\"headMoves\":").append(turn.headMoves).append(",")
                append("\"allowTwoFromHead\":").append(turn.allowTwoFromHead).append("}}")
            }
        }
    }

    private fun json(value: String): String = buildString {
        append('"')
        value.forEach { ch -> when (ch) {
            '"' -> append("\\\"")
            '\\' -> append("\\\\")
            '\n' -> append("\\n")
            '\r' -> append("\\r")
            '\t' -> append("\\t")
            else -> if (ch.code < 0x20) { append("\\u"); append(ch.code.toString(16).padStart(4, '0')) } else append(ch)
        } }
        append('"')
    }
}
