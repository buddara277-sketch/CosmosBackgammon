package ru.cosmosa27.backgammon

/** Small deterministic contract check; this is not a game simulation or training run. */
fun main() {
    val board = MutableList(24) { 0 }
    board[23] = 15
    board[0] = -15
    val position = Position(board, 0, 0)
    val game = MegaTeacherGameLogExporter.GameProvenance(
        gameId = "export-contract-test",
        source = "generated_test",
        sourceReference = "unit-test",
        engineVersion = "rules-contract",
        sourceCommit = "test-commit",
        whitePlayerId = "fixture-white",
        blackPlayerId = "fixture-black",
        diceSeed = 7L,
        result = "WHITE_WIN",
        completed = true
    )
    val turn = MegaTeacherGameLogExporter.CapturedTurn(
        plyIndex = 0,
        position = position,
        sideToMove = Side.WHITE,
        dice = listOf(5, 6),
        headMoves = 0,
        allowTwoFromHead = false
    )
    val first = MegaTeacherGameLogExporter.encodeCompletedGame(game, listOf(turn))
    val second = MegaTeacherGameLogExporter.encodeCompletedGame(game, listOf(turn))
    check(first.size == 1) { "expected one analysis-ready position" }
    check(first == second) { "JSONL serialization must be deterministic" }
    check(first.single().contains("\"schema\":\"cosmos-mega-teacher-jsonl\""))
    check(first.single().contains("\"to_point\":24")) {
        "borne-off destination must use the interchange value 24"
    }
    check(first.single().contains("\"side_to_move\":\"WHITE\""))
    println("Mega Teacher exporter contract: OK")
    // CI extracts this exact production-encoder output and feeds it to Python's reader.
    println("JSONL_FIXTURE:${first.single()}")
}
