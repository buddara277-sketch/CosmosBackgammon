package ru.cosmosa27.backgammon

/**
 * Bot5 Pro — неизменный эталон бескомпромиссной стратегии.
 *
 * Стратегия фиксирована: 40% темп продвижения к дому, 30% широкое покрытие
 * доски и рассредоточение, 20% блоки, 10% безопасность.
 *
 * Никакой адаптации под конкретного соперника, обучения по ходу турнира,
 * смягчения стратегии или автоматической перенастройки весов. Изменения
 * допускаются только отдельным осознанным обновлением версии стратегии.
 */
internal object Bot5ProSearch {
    private data class DiceRoll(val dice: List<Int>, val weight: Int)
    private data class Key(
        val points: List<Int>,
        val whiteOff: Int,
        val blackOff: Int,
        val side: Side,
        val perspective: Side,
        val turnsLeft: Int
    )
    private data class PositionKey(
        val points: List<Int>,
        val whiteOff: Int,
        val blackOff: Int
    )
    private data class RankedPath(val path: List<Move>, val position: Position, val score: Double)
    private data class Entry(val value: Double)

    private class SearchTimeout : RuntimeException()

    private val rolls: List<DiceRoll> = buildList {
        for (a in 1..6) for (b in a..6) {
            add(DiceRoll(if (a == b) listOf(a, a, a, a) else listOf(a, b), if (a == b) 1 else 2))
        }
    }

    // Fixed strategy contract. Do not tune per opponent or during a championship.
    internal const val PROGRESS_WEIGHT = 40.0
    internal const val COVERAGE_WEIGHT = 30.0
    internal const val BLOCKADE_WEIGHT = 20.0
    internal const val SAFETY_WEIGHT = 10.0

    // 120 ms is a bounded mobile budget; iterative deepening keeps a completed result.
    private const val THINK_TIME_NANOS = 120_000_000L
    private const val MAX_TURNS = 3
    private const val ROOT_BRANCHES = 18
    private const val SEARCH_BRANCHES = 8
    private const val TABLE_LIMIT = 60_000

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
        if (legalFirstMoves.isEmpty()) return error("ExpertSearch requires a legal move")

        val rootPaths = Rules.legalMovePaths(position, side, dice, headMoves, allowTwoFromHead)
            .filter { it.isNotEmpty() && it.first() in legalFirstMoves }
        val fullPaths = rankPaths(rootPaths, position, side, side, ROOT_BRANCHES)
            .map { it.path }
        if (fullPaths.isEmpty()) return legalFirstMoves.first()

        var bestPath = fullPaths.first()
        deadline = System.nanoTime() + THINK_TIME_NANOS
        nodes = 0
        table.clear()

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
            val rawPaths = Rules.legalMovePaths(position, side, roll.dice, 0, false)
                .filter { it.isNotEmpty() }
            val paths = rankPaths(rawPaths, position, side, perspective, SEARCH_BRANCHES)
            val outcome = if (paths.isEmpty()) {
                search(position, side.opponent(), perspective, turnsLeft - 1)
            } else {
                var best = if (side == perspective) Double.NEGATIVE_INFINITY else Double.POSITIVE_INFINITY
                for (candidate in paths) {
                    checkTime()
                    val value = search(candidate.position, side.opponent(), perspective, turnsLeft - 1)
                    if (side == perspective) {
                        if (value > best) best = value
                    } else if (value < best) {
                        best = value
                    }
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
            val iterator = table.entries.iterator()
            if (iterator.hasNext()) {
                iterator.next()
                iterator.remove()
            }
        }
        table[key] = Entry(result)
        return result
    }

    private fun rankPaths(
        paths: List<List<Move>>,
        start: Position,
        side: Side,
        perspective: Side,
        limit: Int
    ): List<RankedPath> {
        val ranked = paths.map { path ->
            val next = applyPath(start, side, path)
            RankedPath(path, next, evaluate(next, perspective))
        }.distinctBy { candidate ->
            PositionKey(candidate.position.points, candidate.position.whiteOff, candidate.position.blackOff)
        }
        val ordered = if (side == perspective) {
            ranked.sortedByDescending { it.score }
        } else {
            ranked.sortedBy { it.score }
        }
        return ordered.take(limit)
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
        return strategicScore(position, perspective) -
            strategicScore(position, perspective.opponent())
    }

    /**
     * Coverage is deliberately anti-clustering, not just a count of occupied points:
     * it rewards distinct points and all four route sectors, then penalizes piling
     * checkers on one point or concentrating nearly the whole army in one sector.
     */
    internal fun coverageScore(position: Position, side: Side): Double {
        val sectorCheckers = IntArray(4)
        val sectorOccupied = BooleanArray(4)
        var occupiedPoints = 0
        var maxPointStack = 0

        for (progress in 0..23) {
            val count = maxOf(0, position.points[side.pointAt(progress)] * side.sign)
            if (count == 0) continue
            occupiedPoints++
            maxPointStack = maxOf(maxPointStack, count)
            val sector = progress / 6
            sectorCheckers[sector] += count
            sectorOccupied[sector] = true
        }

        val occupiedSectors = sectorOccupied.count { it }
        val maxSectorLoad = sectorCheckers.maxOrNull() ?: 0

        val distinctPointSpread = (occupiedPoints / 15.0).coerceIn(0.0, 1.0)
        val routeSectorSpread = occupiedSectors / 4.0
        val sectorBalance = (1.0 - maxSectorLoad / 15.0).coerceIn(0.0, 1.0)
        val pointBalance = (1.0 - maxPointStack / 15.0).coerceIn(0.0, 1.0)

        // Fixed 40/30/20/10 contract: these four terms form the 30% coverage block.
        val quality = 0.40 * distinctPointSpread +
            0.25 * routeSectorSpread +
            0.20 * sectorBalance +
            0.15 * pointBalance
        return quality * COVERAGE_WEIGHT
    }

    /** Test-visible strategic score; production evaluation uses the same function. */
    internal fun strategicScore(position: Position, side: Side): Double {
        var pip = 0.0
        var made = 0
        var isolated = 0
        var currentPrime = 0
        var longestPrime = 0

        for (progress in 0..23) {
            val count = maxOf(0, position.points[side.pointAt(progress)] * side.sign)
            if (count > 0) pip += count * (24 - progress)
            if (count >= 2) {
                made++
                currentPrime++
                longestPrime = maxOf(longestPrime, currentPrime)
            } else {
                currentPrime = 0
                if (count == 1) isolated++
            }
        }

        val progressScore = -(pip / 360.0).coerceIn(0.0, 1.0) * PROGRESS_WEIGHT
        val blockadeScore = (
            0.7 * (made / 12.0).coerceIn(0.0, 1.0) +
                0.3 * (longestPrime / 6.0).coerceIn(0.0, 1.0)
            ) * BLOCKADE_WEIGHT
        val safetyScore = (1.0 - isolated / 15.0).coerceIn(0.0, 1.0) * SAFETY_WEIGHT

        return progressScore + coverageScore(position, side) + blockadeScore + safetyScore
    }
}
