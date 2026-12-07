package ru.cosmosa27.backgammon

import java.util.UUID

/**
 * In-memory recorder for a human-vs-human training session.
 * A completed game is exported as one JSONL record; no model weights are touched.
 */
internal class HumanTrainingSession(
    private val gameId: String = UUID.randomUUID().toString(),
    private val startedAtEpochMs: Long = System.currentTimeMillis()
) {
    private data class TurnRecord(
        val number: Int,
        val position: Position,
        val side: Side,
        val dice: List<Int>,
        val legalPaths: List<List<Move>>,
        val chosenMoves: MutableList<Move> = mutableListOf()
    )

    private val turns = mutableListOf<TurnRecord>()
    private var currentTurn: TurnRecord? = null

    val hasData: Boolean get() = turns.isNotEmpty() || currentTurn?.chosenMoves?.isNotEmpty() == true
    val hasOpenTurn: Boolean get() = currentTurn != null

    fun beginTurn(
        position: Position,
        side: Side,
        dice: List<Int>,
        legalPaths: List<List<Move>>
    ) {
        if (currentTurn != null || dice.isEmpty() || legalPaths.isEmpty()) return
        currentTurn = TurnRecord(
            number = turns.size + 1,
            position = position,
            side = side,
            dice = dice.toList(),
            legalPaths = legalPaths.map { it.toList() }
        )
    }

    fun recordChosenMoves(moves: List<Move>) {
        if (moves.isEmpty()) return
        currentTurn?.chosenMoves?.addAll(moves)
    }

    fun completeTurn() {
        val completed = currentTurn ?: return
        if (completed.chosenMoves.isNotEmpty()) turns += completed
        currentTurn = null
    }

    fun toJsonLine(
        winner: Side?,
        resultType: GameResultType?,
        completedGame: Boolean
    ): String {
        completeTurn()
        val allTurns = turns.joinToString(",") { turn ->
            val outcome = winner?.let { if (it == turn.side) 1 else -1 }?.toString() ?: "null"
            val features = NeuralPositionEvaluator.encode(turn.position, turn.side)
                .joinToString(",") { it.toString() }
            """{"turn":${turn.number},"side":"${turn.side.name}","position":${intArrayJson(turn.position.points)},"white_off":${turn.position.whiteOff},"black_off":${turn.position.blackOff},"dice":${intListJson(turn.dice)},"features":[${features}],"legal_paths":${pathsJson(turn.legalPaths)},"chosen_moves":${movesJson(turn.chosenMoves)},"outcome":${outcome}}"""
        }
        val winnerJson = winner?.let { quote(it.name) } ?: "null"
        val resultJson = resultType?.let { quote(it.name) } ?: "null"
        return """{"schema":"cosmos-human-games-v1","game_id":${quote(gameId)},"started_at_ms":${startedAtEpochMs},"completed":${completedGame},"winner":${winnerJson},"result_type":${resultJson},"turn_count":${turns.size},"turns":[${allTurns}]}"""
    }

    private fun pathsJson(paths: List<List<Move>>): String =
        paths.joinToString(prefix = "[", postfix = "]") { movesJson(it) }

    private fun movesJson(moves: List<Move>): String =
        moves.joinToString(prefix = "[", postfix = "]") {
            """{"from":${it.from},"to":${it.to},"die":${it.die}}"""
        }

    private fun intArrayJson(values: List<Int>): String =
        values.joinToString(prefix = "[", postfix = "]")

    private fun intListJson(values: List<Int>): String =
        values.joinToString(prefix = "[", postfix = "]")

    private fun quote(value: String): String =
        "\"" + value.replace("\\", "\\\\").replace("\"", "\\\"")
            .replace("\n", "\\n").replace("\r", "\\r") + "\""
}
