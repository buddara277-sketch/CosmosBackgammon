package ru.cosmosa27.backgammon

/**
 * Правила длинных нард:
 * - обе стороны движутся в одном направлении по кругу доски;
 * - бить шашки нельзя, занятый пункт соперника закрыт;
 * - с головы обычно снимается одна шашка;
 * - шесть подряд занятых пунктов не могут запереть все 15 шашек соперника;
 * - обязательное использование максимального числа костей и корректный вынос.
 */
object Rules {
    fun legalMovePaths(
        position: Position,
        side: Side,
        dice: List<Int>,
        headMoves: Int,
        allowTwoFromHead: Boolean = false
    ): List<List<Move>> {
        if (dice.isEmpty()) return emptyList()
        val all = sequences(position, side, dice, headMoves, allowTwoFromHead)
        val maxLength = all.maxOfOrNull { it.size } ?: 0
        if (maxLength == 0) return emptyList()
        var best = all.filter { it.size == maxLength }
        if (maxLength == 1 && dice.distinct().size == 2) {
            val high = dice.maxOrNull()!!
            val highPaths = best.filter { it.firstOrNull()?.die == high }
            if (highPaths.isNotEmpty()) best = highPaths
        }
        return best
    }

    /** Первые элементарные шаги остаются доступны боту; интерфейс может показать конечные точки всего маршрута. */
    fun legalMoves(
        position: Position,
        side: Side,
        dice: List<Int>,
        headMoves: Int,
        allowTwoFromHead: Boolean = false
    ): List<Move> = legalMovePaths(position, side, dice, headMoves, allowTwoFromHead)
        .mapNotNull { it.firstOrNull() }.distinct()

    /**
     * Every selectable prefix of a legal turn that starts with the requested checker.
     * A full turn may switch checkers; the UI still needs to expose the first checker's
     * consecutive steps before the turn continues with another checker.
     */
    fun checkerPrefixes(paths: List<List<Move>>, from: Int): List<List<Move>> {
        val result = mutableListOf<List<Move>>()
        for (path in paths) {
            if (path.firstOrNull()?.from != from) continue
            val prefix = mutableListOf<Move>()
            for (move in path) {
                if (prefix.isEmpty()) {
                    if (move.from != from) break
                } else if (prefix.last().to != move.from) {
                    break
                }
                prefix += move
                result += prefix.toList()
            }
        }
        return result.distinctBy { path ->
            path.joinToString("|") { "${it.from}>${it.to}:${it.die}" }
        }
    }

    /**
     * True only when every die continues moving the same checker.
     * A legal turn may contain moves by different checkers; the UI must not
     * animate or apply such a turn as one combined tap.
     */
    fun isSingleCheckerPath(path: List<Move>): Boolean =
        path.isNotEmpty() && path.zipWithNext().all { (current, next) ->
            current.to >= 0 && current.to == next.from
        }

    /** Определяет результат для проигравшей стороны по согласованной шкале. */
    fun classifyResult(position: Position, loser: Side): GameResultType {
        if (position.off(loser) > 0) return GameResultType.ORDINARY
        val homeCheckers = position.points.indices
            .filter { loser.progress(it) in 18..23 }
            .sumOf { maxOf(0, position.points[it] * loser.sign) }
        if (homeCheckers == 15) return GameResultType.HOME_MARS

        val checkersInStartingQuarter = position.points.indices.any { point ->
            loser.progress(point) in 0..5 && position.points[point] * loser.sign > 0
        }
        if (checkersInStartingQuarter) return GameResultType.COX
        return GameResultType.MARS
    }

    fun apply(position: Position, side: Side, move: Move): Position {
        require(move.from in 0..23 && move.die in 1..6)
        val board = position.points.toMutableList()
        board[move.from] -= side.sign
        var whiteOff = position.whiteOff
        var blackOff = position.blackOff
        if (move.to == -1) {
            if (side == Side.WHITE) whiteOff++ else blackOff++
        } else {
            require(move.to in 0..23)
            board[move.to] += side.sign
        }
        return Position(board, whiteOff, blackOff)
    }

    private fun sequences(
        position: Position,
        side: Side,
        dice: List<Int>,
        headMoves: Int,
        allowTwoFromHead: Boolean
    ): List<List<Move>> {
        if (dice.isEmpty()) return listOf(emptyList())
        val result = mutableListOf<List<Move>>()
        for (die in dice.distinct()) {
            val remaining = dice.toMutableList().also { it.remove(die) }
            for (move in atomicMoves(position, side, die, headMoves, allowTwoFromHead)) {
                val next = apply(position, side, move)
                val nextHeadMoves = headMoves + if (move.from == side.head) 1 else 0
                for (tail in sequences(next, side, remaining, nextHeadMoves, allowTwoFromHead)) {
                    result += listOf(move) + tail
                }
            }
        }
        return if (result.isEmpty()) listOf(emptyList()) else result
    }

    private fun atomicMoves(
        position: Position,
        side: Side,
        die: Int,
        headMoves: Int,
        allowTwoFromHead: Boolean
    ): List<Move> {
        val board = position.points
        val headLimit = if (allowTwoFromHead) 2 else 1
        val result = mutableListOf<Move>()

        // По правилу выброса сначала обязательно выполняются все доступные
        // перемещения внутри дома. Снятие шашек разрешается только тогда,
        // когда ни одной такой перестановки не осталось ни на одну из костей.
        val hasHomeMove = allInHome(board, side) && hasAnyHomeMove(
            position, side, listOf(die), headMoves, allowTwoFromHead
        )

        for (from in 0..23) {
            if (board[from] * side.sign <= 0) continue
            if (from == side.head && headMoves >= headLimit) continue

            // У обеих сторон движение идёт вперёд по одному и тому же круговому маршруту.
            val targetProgress = side.progress(from) + die
            if (targetProgress < 24) {
                val to = side.pointAt(targetProgress)
                if (board[to] * side.sign >= 0) {
                    val move = Move(from, to, die)
                    val next = apply(position, side, move)
                    if (!createsForbiddenSixBlock(next, side, to)) result += move
                }
            } else if (allInHome(board, side) && !hasHomeMove && canBearOff(board, side, from, die)) {
                result += Move(from, -1, die)
            }
        }
        return result
    }

    private fun allInHome(board: List<Int>, side: Side): Boolean =
        board.indices.all { board[it] * side.sign <= 0 || side.progress(it) >= 18 }

    /**
     * Есть ли ход этой костью, который перемещает шашку внутри дома.
     * Пока такой ход существует, выброс этой костью запрещён.
     */
    private fun hasAnyHomeMove(
        position: Position,
        side: Side,
        dice: List<Int>,
        headMoves: Int,
        allowTwoFromHead: Boolean
    ): Boolean {
        val board = position.points
        val headLimit = if (allowTwoFromHead) 2 else 1
        return dice.distinct().any { die ->
            (18..23).any { progress ->
                val from = side.pointAt(progress)
                if (board[from] * side.sign <= 0) return@any false
                if (from == side.head && headMoves >= headLimit) return@any false
                val targetProgress = progress + die
                if (targetProgress !in 18..23) return@any false
                val to = side.pointAt(targetProgress)
                if (board[to] * side.sign < 0) return@any false
                val next = apply(position, side, Move(from, to, die))
                !createsForbiddenSixBlock(next, side, to)
            }
        }
    }

    private fun canBearOff(board: List<Int>, side: Side, from: Int, die: Int): Boolean {
        val pointNumber = side.homePointNumber(from) ?: return false
        if (die < pointNumber) return false
        if (die == pointNumber) return true

        // При переборе: шашку можно снять только с самого дальнего
        // занятого пункта. Если кубик больше номера пункта, все пункты
        // с большим номером должны быть пустыми (как в эталонном движке
        // LongBackgammon v1.8.0).
        val hasCheckerOnHigherPoint = board.indices.any { point ->
            val number = side.homePointNumber(point)
            board[point] * side.sign > 0 && number != null && number > pointNumber
        }
        return !hasCheckerOnHigherPoint
    }

    /**
     * Проверяет правило шести: блок из шести последовательных пунктов разрешён,
     * только если хотя бы одна шашка соперника уже прошла его.
     * Проверка выполняется после каждого отдельного шага, поэтому нельзя
     * временно создать запрещённый блок и тут же разобрать его вторым кубиком.
     */
    private fun createsForbiddenSixBlock(position: Position, owner: Side, createdAt: Int): Boolean {
        val opponent = owner.opponent()
        val board = position.points
        val targetProgress = opponent.progress(createdAt)

        // Новый блок может появиться только среди шести последовательностей,
        // в которые входит пункт, куда только что пришла шашка.
        val firstStart = maxOf(0, targetProgress - 5)
        val lastStart = minOf(targetProgress, 18)
        for (start in firstStart..lastStart) {
            val block = (0..5).map { opponent.pointAt(start + it) }
            if (!block.all { board[it] * owner.sign > 0 }) continue

            val opponentHasPassed = position.off(opponent) > 0 || board.indices.any { point ->
                board[point] * opponent.sign > 0 && opponent.progress(point) > start + 5
            }
            if (!opponentHasPassed) return true
        }
        return false
    }
}
