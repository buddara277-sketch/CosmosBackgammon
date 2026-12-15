package ru.cosmosa27.backgammon

/** Deterministic JSONL encoder. Uses production Rules; never mutates game state or starts work. */
object MegaTeacherGameLogExporter {
    data class GameProvenance(
        val gameId: String, val source: String, val sourceReference: String,
        val engineVersion: String, val sourceCommit: String,
        val whitePlayerId: String, val blackPlayerId: String,
        val diceSeed: Long, val result: String, val completed: Boolean,
        val whiteCheckpointSha256: String? = null,
        val blackCheckpointSha256: String? = null
    )

    data class CapturedTurn(
        val plyIndex: Int, val position: Position, val sideToMove: Side,
        val dice: List<Int>, val headMoves: Int, val allowTwoFromHead: Boolean
    )

    /** No-move turns are omitted: the analysis contract requires at least one candidate. */
    fun encodeCompletedGame(game: GameProvenance, turns: List<CapturedTurn>): List<String> {
        require(game.gameId.isNotBlank())
        require(game.source in setOf("tournament", "self_play", "human", "generated_test"))
        require(game.sourceReference.isNotBlank())
        require(game.engineVersion.isNotBlank() && game.sourceCommit.isNotBlank())
        require(game.whitePlayerId.isNotBlank() && game.blackPlayerId.isNotBlank())
        require(game.diceSeed >= 0)
        require(game.result in setOf("WHITE_WIN", "BLACK_WIN", "DRAW"))
        require(game.completed) { "only completed games can be exported" }
        validateOptionalHash(game.whiteCheckpointSha256)
        validateOptionalHash(game.blackCheckpointSha256)

        val ordered = turns.sortedBy { it.plyIndex }
        require(ordered.map { it.plyIndex }.distinct().size == ordered.size) {
            "duplicate ply_index in game ${game.gameId}"
        }
        require(ordered.all { it.plyIndex >= 0 }) { "ply_index cannot be negative" }

        return ordered.mapNotNull { turn ->
            require(turn.dice.size == 2 || turn.dice.size == 4) {
                "dice must contain two values or four values for doubles"
            }
            require(turn.dice.all { it in 1..6 }) { "dice values must be in [1, 6]" }
            require(turn.dice.size != 4 || turn.dice.distinct().size == 1) {
                "four dice values must represent a double"
            }
            require(turn.headMoves in 0..2) { "headMoves must be in [0, 2]" }

            val paths = Rules.legalMovePaths(
                turn.position, turn.sideToMove, turn.dice, turn.headMoves, turn.allowTwoFromHead
            ).filter { it.isNotEmpty() }.distinct()
            if (paths.isEmpty()) return@mapNotNull null

            val positionId = "${game.gameId}-ply-${turn.plyIndex}"
            val candidates = paths.mapIndexed { index, path ->
                mapOf(
                    "candidate_id" to "path-${index}-" + path.joinToString("_") {
                        "${it.from}-${if (it.to == -1) 24 else it.to}-${it.die}"
                    },
                    "moves" to path.map { move ->
                        mapOf(
                            "from_point" to move.from,
                            "to_point" to if (move.to == -1) 24 else move.to,
                            "die" to move.die
                        )
                    }
                )
            }

            val gameJson = mapOf(
                "game_id" to game.gameId, "source" to game.source,
                "source_reference" to game.sourceReference, "engine_version" to game.engineVersion,
                "source_commit" to game.sourceCommit, "white_player_id" to game.whitePlayerId,
                "black_player_id" to game.blackPlayerId, "dice_seed" to game.diceSeed,
                "result" to game.result, "completed" to game.completed,
                "white_checkpoint_sha256" to game.whiteCheckpointSha256,
                "black_checkpoint_sha256" to game.blackCheckpointSha256
            )
            val analysisJson = mapOf(
                "position_id" to positionId, "game_id" to game.gameId,
                "board" to turn.position.points, "white_off" to turn.position.whiteOff,
                "black_off" to turn.position.blackOff, "side_to_move" to turn.sideToMove.name,
                "dice" to turn.dice, "seed" to game.diceSeed,
                "head_moves" to turn.headMoves, "allow_two_from_head" to turn.allowTwoFromHead,
                "candidates" to candidates
            )
            val positionJson = mapOf(
                "schema_version" to 1, "record_id" to positionId,
                "game_id" to game.gameId, "ply_index" to turn.plyIndex,
                "analysis" to analysisJson, "teacher_labels" to emptyList<Any>()
            )
            json(
                mapOf(
                    "schema" to "cosmos-mega-teacher-jsonl", "schema_version" to 1,
                    "game" to gameJson, "position" to positionJson
                )
            )
        }
    }

    private fun validateOptionalHash(value: String?) {
        require(value == null || value.matches(Regex("[0-9a-f]{64}"))) {
            "checkpoint hashes must be 64 lowercase hexadecimal characters"
        }
    }

    private fun json(value: Any?): String = when (value) {
        null -> "null"
        is String -> "\"" + value.map { ch ->
            when (ch) {
                '\\' -> "\\\\"
                '"' -> "\\\""
                '\b' -> "\\b"
                '\u000C' -> "\\f"
                '\n' -> "\\n"
                '\r' -> "\\r"
                '\t' -> "\\t"
                else -> if (ch.code < 0x20) "\\u%04x".format(ch.code) else ch.toString()
            }
        }.joinToString("") + "\""
        is Boolean, is Int, is Long -> value.toString()
        is List<*> -> value.joinToString(separator = ",", prefix = "[", postfix = "]") { json(it) }
        is Map<*, *> -> value.entries.sortedBy { it.key as String }
            .joinToString(separator = ",", prefix = "{", postfix = "}") { (key, item) ->
                json(key as String) + ":" + json(item)
            }
        else -> error("unsupported JSON value type: ${value::class.java.name}")
    }
}
