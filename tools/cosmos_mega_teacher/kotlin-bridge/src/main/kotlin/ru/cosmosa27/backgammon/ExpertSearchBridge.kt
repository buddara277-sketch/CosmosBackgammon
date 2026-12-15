package ru.cosmosa27.backgammon

import kotlin.math.tanh

/** One-line TSV bridge. See tools/cosmos_mega_teacher/README.md for the protocol. */
fun main() {
    while (true) {
        val line = readLine() ?: break
        try {
        val fields = line.split('\t')
        require(fields.size == 8) { "expected 8 TSV fields, got ${fields.size}" }
        val side = Side.valueOf(fields[0])
        val dice = fields[1].split(',').map(String::toInt)
        val headMoves = fields[2].toInt()
        val allowTwoFromHead = fields[3].toBooleanStrict()
        val board = fields[4].split(',').map(String::toInt)
        require(board.size == 24) { "board must have 24 points" }
        val position = Position(board, fields[5].toInt(), fields[6].toInt())

        val supplied = fields[7].split('|').map { encoded ->
            val parts = encoded.split('=', limit = 2)
            require(parts.size == 2) { "invalid candidate encoding" }
            val moves = parts[1].split(';').map { moveText ->
                val values = moveText.split(',').map(String::toInt)
                require(values.size == 3) { "invalid move encoding" }
                Move(values[0], if (values[1] == 24) -1 else values[1], values[2])
            }
            parts[0] to moves
        }
        require(supplied.isNotEmpty()) { "no candidates supplied" }
        require(supplied.map { it.first }.distinct().size == supplied.size) {
            "candidate IDs must be unique"
        }

        val legalKeys = Rules.legalMovePaths(position, side, dice, headMoves, allowTwoFromHead)
            .map(::pathKey).toSet()
        supplied.forEach { (id, path) ->
            require(pathKey(path) in legalKeys) { "candidate $id is not a legal full-turn path" }
        }

        // ExpertSearch collapses move-order duplicates that reach the same board.
        // Share that board's score with every supplied path that reaches it.
        val idsByPosition = supplied.groupBy(
            { positionKey(applyPath(position, side, it.second)) },
            { it.first }
        )
        val analyses = ExpertSearch.analyzeCandidates(position, side, dice, headMoves, allowTwoFromHead)
        val scores = analyses.flatMap { analysis ->
            idsByPosition[positionKey(applyPath(position, side, analysis.path))].orEmpty().map { id ->
                id + "=" + "%.8f".format(java.util.Locale.ROOT, tanh(analysis.rawScore / 500.0))
            }
        }
        val depth = analyses.maxOfOrNull { it.searchedDepth } ?: 0
        val nodes = analyses.maxOfOrNull { it.nodes } ?: 0
        val considered = analyses.maxOfOrNull { it.rootCandidatesConsidered } ?: 0
        println(listOf("OK", depth, nodes, considered, scores.joinToString("|")).joinToString("\t"))
        } catch (error: Throwable) {
            println("ERROR\t${error.message ?: error::class.java.simpleName}")
        }
    }
}

private fun applyPath(start: Position, side: Side, path: List<Move>): Position {
    var current = start
    for (move in path) current = Rules.apply(current, side, move)
    return current
}

private fun positionKey(position: Position): String =
    position.points.joinToString(",") + "|" + position.whiteOff + "|" + position.blackOff

private fun pathKey(path: List<Move>): String =
    path.joinToString(";") { "${it.from},${it.to},${it.die}" }
