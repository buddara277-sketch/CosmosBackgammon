package ru.cosmosa27.backgammon

/**
 * Поиск для экспертного уровня.
 *
 * Все переходы и полные допустимые последовательности берутся из production Rules.
 * Узел поиска — полный ход стороны после одного из 21 равновероятных исходов костей.
 * Таблица хранит только точные значения; ключ включает всю позицию, сторону,
 * глубину и перспективу. Поэтому частичные/ограниченные оценки не выдаются за точные.
 */
internal object ExpertSearch {
    private data class DiceRoll(val dice: List<Int>, val weight: Int)
    private data class Key(
        val points: List<Int>,
        val whiteOff: Int,
        val blackOff: Int,
        val side: Side,
        val perspective: Side,
        val turnsLeft: Int
    )
    private data class Entry(val value: Double)

    private class SearchTimeout : RuntimeException()

    private val rolls: List<DiceRoll> = buildList {
        for (a in 1..6) for (b in a..6) {
            add(DiceRoll(if (a == b) listOf(a, a, a, a) else listOf(a, b), if (a == b) 1 else 2))
        }
    }

    private const val THINK_TIME_NANOS = 35_000_000L
    private const val MAX_TURNS = 3
    private const val TABLE_LIMIT = 40_000

    private var deadline = 0L
    private var nodes = 0
    private val table = LinkedHashMap<Key, Entry>(1024, 0.75f, true)

    fun chooseMove(
        position: Position,
        side: Side,
        dice: List<Int>,
        headMoves: Int,
        allowTwoFromHead: Boolean,
        legalFirstMoves: List<Move>
    ): Move {
        val fullPaths = Rules.legalMovePaths(position, side, dice, headMoves, allowTwoFromHead)
            .filter { it.isNotEmpty() }
            .sortedByDescending { path -> evaluate(applyPath(position, side, path), side) }
        if (fullPaths.isEmpty()) return legalFirstMoves.first()

        // Надёжный запасной выбор готов до запуска поиска: полные ходы оцениваются,
        // а не отдельные промежуточные шаги.
        var bestPath = fullPaths.maxByOrNull { path ->
            evaluate(applyPath(position, side, path), side)
        } ?: return legalFirstMoves.first()

        deadline = System.nanoTime() + THINK_TIME_NANOS
        nodes = 0
        table.clear()

        // Итеративное углубление: используем только полностью завершённый слой.
        // Если время истекло посреди слоя, остаётся лучший результат предыдущего.
        for (depth in 1..MAX_TURNS) {
            var iterationBest: List<Move>? = null
            var iterationValue = Double.NEGATIVE_INFINITY
            try {
                for (path in fullPaths) {
                    checkTime()
                    val afterOwnTurn = applyPath(position, side, path)
                    val value = search(afterOwnTurn, side.opponent(), side, depth)
                    if (value > iterationValue) {
                        iterationValue = value
                        iterationBest = path
                    }
                }
                if (iterationBest != null) bestPath = iterationBest
            } catch (_: SearchTimeout) {
                break
            }
        }

        return bestPath.firstOrNull()?.takeIf { it in legalFirstMoves } ?: legalFirstMoves.first()
    }

    private fun search(position: Position, side: Side, perspective: Side, turnsLeft: Int): Double {
        checkTime()
        if (position.off(perspective) >= 15) return 1_000_000.0
        if (position.off(perspective.opponent()) >= 15) return -1_000_000.0
        if (turnsLeft <= 0) return evaluate(position, perspective)

        val key = Key(position.points, position.whiteOff, position.blackOff, side, perspective, turnsLeft)
        table[key]?.let { return it.value }

        var expected = 0.0
        var totalWeight = 0
        for (roll in rolls) {
            checkTime()
            val paths = Rules.legalMovePaths(position, side, roll.dice, 0, false)
            val outcome = if (paths.isEmpty()) {
                search(position, side.opponent(), perspective, turnsLeft - 1)
            } else {
                var best = if (side == perspective) Double.NEGATIVE_INFINITY else Double.POSITIVE_INFINITY
                for (path in paths) {
                    checkTime()
                    val next = applyPath(position, side, path)
                    val value = search(next, side.opponent(), perspective, turnsLeft - 1)
                    if (side == perspective) {
                        if (value > best) best = value
                    } else {
                        if (value < best) best = value
                    }
                    // Терминальная позиция не может быть улучшена дальнейшими вариантами.
                    if ((side == perspective && best >= 1_000_000.0) ||
                        (side != perspective && best <= -1_000_000.0)) break
                }
                best
            }
            expected += outcome * roll.weight
            totalWeight += roll.weight
        }

        val result = if (totalWeight == 0) evaluate(position, perspective)
            else expected / totalWeight
        if (table.size >= TABLE_LIMIT) {
            val first = table.entries.iterator()
            if (first.hasNext()) {
                first.next()
                first.remove()
            }
        }
        table[key] = Entry(result)
        return result
    }

    private fun applyPath(start: Position, side: Side, path: List<Move>): Position {
        var result = start
        for (move in path) result = Rules.apply(result, side, move)
        return result
    }

    private fun checkTime() {
        nodes++
        if ((nodes and 31) == 0 && System.nanoTime() >= deadline) throw SearchTimeout()
    }

    private fun evaluate(position: Position, perspective: Side): Double {
        if (position.off(perspective) >= 15) return 1_000_000.0
        if (position.off(perspective.opponent()) >= 15) return -1_000_000.0
        return sideScore(position, perspective) - sideScore(position, perspective.opponent())
    }

    /** Стратегическая оценка: темп, праймы, удержание опорных пунктов и качество выноса. */
    private fun sideScore(position: Position, side: Side): Double {
        var pip = 0.0
        var made = 0
        var occupied = 0
        var prime = 0
        var longestPrime = 0
        var primeValue = 0.0
        var homeCheckers = 0
        var homePoints = 0
        var homeGaps = 0
        var advancedAnchors = 0
        var trappedBehindPrime = 0
        var isolated = 0
        var excessStack = 0
        var furthestHome = -1
        val opponent = side.opponent()

        for (progress in 0..23) {
            val point = side.pointAt(progress)
            val count = maxOf(0, position.points[point] * side.sign)
            if (count > 0) occupied++
            if (count >= 2) {
                made++
                prime++
                longestPrime = maxOf(longestPrime, prime)
                if (progress in 6..14) advancedAnchors++
                if (progress >= 18) homePoints++
                val enemyBehind = (0..23).sumOf { enemyProgress ->
                    val enemyPoint = opponent.pointAt(enemyProgress)
                    if (enemyProgress < opponent.progress(point)) {
                        maxOf(0, position.points[enemyPoint] * opponent.sign)
                    } else 0
                }
                trappedBehindPrime += enemyBehind
            } else {
                if (prime >= 2) primeValue += prime * prime * 1.25
                prime = 0
            }
            if (count == 1) isolated++
            if (count > 2) excessStack += count - 2
            if (count > 0) {
                pip += count * (24 - progress)
                if (progress >= 18) {
                    homeCheckers += count
                    furthestHome = maxOf(furthestHome, progress)
                }
            }
        }
        if (prime >= 2) primeValue += prime * prime * 1.25

        if (furthestHome >= 18) {
            for (p in 18..furthestHome) {
                if (position.points[side.pointAt(p)] * side.sign <= 0) homeGaps++
            }
        }

        val off = position.off(side)
        val remaining = 15 - off
        val allHome = homeCheckers == remaining
        val homeDistribution = if (allHome) {
            // Чем равномернее шашки распределены по домашним пунктам, тем больше вариантов выноса.
            var spread = 0.0
            for (p in 18..23) {
                val n = maxOf(0, position.points[side.pointAt(p)] * side.sign)
                spread += minOf(n, 2) * 1.4 - maxOf(0, n - 3) * 1.1
            }
            spread
        } else 0.0

        val bearOff = if (allHome) off * 13.0 + homePoints * 2.0 + homeDistribution else 0.0
        val stage = if (allHome) 1.0 else 0.0
        val headPenalty = maxOf(0, position.points[side.head] * side.sign) * 2.0

        return -pip * (if (allHome) 0.82 else 1.08) +
            off * 38.0 +
            made * 7.0 +
            occupied * 0.7 +
            primeValue +
            longestPrime * longestPrime * 1.7 +
            advancedAnchors * 4.0 +
            trappedBehindPrime * 0.22 +
            homeCheckers * 1.8 +
            homePoints * 2.6 +
            bearOff +
            homeDistribution * stage -
            homeGaps * if (allHome) 2.6 else 0.65 -
            isolated * 0.35 -
            excessStack * 0.9 -
            headPenalty
    }
}
