package ru.cosmosa27.backgammon

/**
 * Изолированный поиск-кандидат для проверки нейросетевого оценщика.
 * Все ходы и переходы позиций проходят через production Rules.
 *
 * Здесь намеренно нет подключения к Bot: до обучения и турнира эксперимент
 * не должен менять поведение игрового уровня «Мастер».
 */
internal object ExperimentalNeuralSearch {
    fun chooseMove(
        position: Position,
        side: Side,
        dice: List<Int>,
        headMoves: Int,
        allowTwoFromHead: Boolean,
        legalFirstMoves: List<Move>,
        evaluator: NeuralPositionEvaluator,
        candidateLimit: Int = 8
    ): Move {
        require(legalFirstMoves.isNotEmpty())
        val fullPaths = Rules.legalMovePaths(
            position, side, dice, headMoves, allowTwoFromHead
        ).filter { it.isNotEmpty() && it.first() in legalFirstMoves }
        if (fullPaths.isEmpty()) return legalFirstMoves.first()

        val ranked = fullPaths
            .map { path -> path to applyPath(position, side, path) }
            .sortedByDescending { (_, next) -> evaluator.value(next, side.opponent()) * -1.0 }
            .take(candidateLimit.coerceAtLeast(1))

        // Пока это только root scoring. Следующий этап добавит 21-исходный
        // expectiminimax после появления обученной модели.
        val bestPath = ranked.maxByOrNull { (_, next) ->
            evaluator.value(next, side.opponent()) * -1.0
        }?.first

        return bestPath?.firstOrNull()?.takeIf { it in legalFirstMoves }
            ?: legalFirstMoves.first()
    }

    private fun applyPath(start: Position, side: Side, path: List<Move>): Position {
        var current = start
        for (move in path) current = Rules.apply(current, side, move)
        return current
    }
}
