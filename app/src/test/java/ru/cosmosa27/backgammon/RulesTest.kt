package ru.cosmosa27.backgammon

import org.junit.Assert.*
import org.junit.Test

class RulesTest {
    @Test fun combinedTapPathMustMoveTheSameCheckerThroughout() {
        val continuous = listOf(
            Move(from = 4, to = 7, die = 3),
            Move(from = 7, to = 12, die = 5)
        )
        val twoDifferentCheckers = listOf(
            Move(from = 4, to = 7, die = 3),
            Move(from = 9, to = 14, die = 5)
        )

        assertTrue(Rules.isSingleCheckerPath(continuous))
        assertFalse("A route cannot switch to another checker midway",
            Rules.isSingleCheckerPath(twoDifferentCheckers))
    }

    @Test fun applyingOneMoveFromAStackOfTwoLeavesOneCheckerBehind() {
        val position = Position(List(24) { i -> when (i) {
            4 -> 2
            12 -> -15
            20 -> 13
            else -> 0
        } })

        val after = Rules.apply(position, Side.WHITE, Move(from = 4, to = 7, die = 3))

        assertEquals(1, after.points[4])
        assertEquals(1, after.points[7])
        assertEquals(15, after.checkers(Side.WHITE))
    }

    @Test fun initialPositionHasFifteenCheckersPerSide() {
        val p = Position.initial()
        assertEquals(15, p.checkers(Side.WHITE))
        assertEquals(15, p.checkers(Side.BLACK))
        assertEquals(15, p.points[0])
        assertEquals(-15, p.points[12])
    }

    @Test fun bothSidesMoveForwardAlongTheSameBoardRoute() {
        val p = Position(List(24) { i -> when (i) { 4 -> 2; 18 -> -2; else -> 0 } })
        val whiteMoves = Rules.legalMoves(p, Side.WHITE, listOf(2), 1)
        val blackMoves = Rules.legalMoves(p, Side.BLACK, listOf(2), 1)
        assertTrue(whiteMoves.any { it.from == 4 && it.to == 6 })
        assertTrue(blackMoves.any { it.from == 18 && it.to == 20 })
    }

    @Test fun longBackgammonDoesNotHitOrLandOnOpponentCheckers() {
        val p = Position(List(24) { i -> when (i) { 4 -> 2; 7 -> -2; 10 -> 2; else -> 0 } })
        val whiteMoves = Rules.legalMoves(p, Side.WHITE, listOf(3), 1)
        val blackMoves = Rules.legalMoves(p, Side.BLACK, listOf(3), 1)
        assertFalse(whiteMoves.any { it.from == 4 && it.to == 7 })
        assertFalse(blackMoves.any { it.from == 7 && it.to == 10 })
    }

    @Test fun anyCheckerAlreadyOnTheBoardCanStartAValidRoute() {
        val p = Position(List(24) { i -> when (i) {
            4 -> 2
            8 -> 2
            12 -> -15
            else -> 0
        } })
        val paths = Rules.legalMovePaths(p, Side.WHITE, listOf(1, 2), 1)

        assertTrue("The checker on point 20 must have legal continuations",
            paths.any { it.firstOrNull()?.from == 4 })
        assertTrue("The checker on point 16 must also remain selectable",
            paths.any { it.firstOrNull()?.from == 8 })
    }

    @Test fun ordinaryRollAllowsOnlyOneCheckerFromHead() {
        val start = Position.initial()
        val first = Rules.legalMoves(start, Side.WHITE, listOf(2, 5), 0).first { it.from == 0 }
        val after = Rules.apply(start, Side.WHITE, first)
        val remaining = mutableListOf(2, 5).also { it.remove(first.die) }
        val next = Rules.legalMoves(after, Side.WHITE, remaining, 1)
        assertFalse(next.any { it.from == 0 })
    }

    @Test fun onlySpecialSecondPlayerDoubleAllowsTwoCheckersFromHead() {
        val start = Position.initial()
        val first = Rules.legalMoves(start, Side.WHITE, listOf(4, 4, 4, 4), 0, true)
            .first { it.from == 0 }
        val after = Rules.apply(start, Side.WHITE, first)
        val next = Rules.legalMoves(after, Side.WHITE, listOf(4, 4, 4), 1, true)
        assertTrue(next.any { it.from == 0 && it.die == 4 })

        val ordinaryDouble = Rules.legalMoves(after, Side.WHITE, listOf(4, 4, 4), 1, false)
        assertFalse(ordinaryDouble.any { it.from == 0 })
    }

    @Test fun whiteAndBlackHomeBoardsUseTheirOwnLastSixRoutePoints() {
        val whiteHome = Position(List(24) { i -> when (i) { 23 -> 15; 12 -> -15; else -> 0 } })
        val blackHome = Position(List(24) { i -> when (i) { 0 -> 15; 11 -> -15; else -> 0 } })
        assertTrue(Rules.legalMoves(whiteHome, Side.WHITE, listOf(1), 0).any { it.from == 23 && it.to == -1 })
        assertTrue(Rules.legalMoves(blackHome, Side.BLACK, listOf(1), 0).any { it.from == 11 && it.to == -1 })
    }

    @Test fun bearingOffRequiresAllCheckersInHomeBoard() {
        val p = Position(List(24) { i -> when (i) { 17 -> 1; 22 -> 14; 12 -> -15; else -> 0 } })
        val moves = Rules.legalMoves(p, Side.WHITE, listOf(2), 0)
        assertFalse(moves.any { it.to == -1 })
    }

    @Test fun higherDieIsRequiredWhenOnlyOneOfTwoCanBePlayed() {
        val p = Position(List(24) { i -> when (i) { 18 -> 15; 19 -> -1; 12 -> -14; else -> 0 } })
        val moves = Rules.legalMoves(p, Side.WHITE, listOf(1, 6), 0)
        if (moves.isNotEmpty()) assertTrue(moves.all { it.die == 6 })
    }

    @Test fun rulesRequireUsingBothDiceWhenAContinuationExists() {
        val p = Position(List(24) { i -> when (i) { 5 -> 1; 6 -> -2; else -> 0 } })
        val firstMoves = Rules.legalMoves(p, Side.WHITE, listOf(1, 2), 1)
        assertTrue(firstMoves.isNotEmpty())
        assertTrue(firstMoves.all { it.from == 5 && it.to == 7 && it.die == 2 })
        val afterFirst = Rules.apply(p, Side.WHITE, firstMoves.first())
        val continuation = Rules.legalMoves(afterFirst, Side.WHITE, listOf(1), 1)
        assertTrue(continuation.any { it.from == 7 && it.to == 8 && it.die == 1 })
    }

    @Test fun sixPointBlockCannotLockAllOpponentCheckersBehindIt() {
        val p = Position(List(24) { i ->
            when (i) {
                12 -> -15
                13, 15, 16, 17, 18, 19 -> 1
                else -> 0
            }
        })
        val moves = Rules.legalMoves(p, Side.WHITE, listOf(1), 1)
        assertFalse(moves.any { it.from == 13 && it.to == 14 })
    }

    @Test fun sixPointBlockIsAllowedAfterAnOpponentCheckerHasPassedIt() {
        val p = Position(List(24) { i ->
            when (i) {
                12 -> -14
                20 -> -1
                13, 15, 16, 17, 18, 19 -> 1
                else -> 0
            }
        })
        val moves = Rules.legalMoves(p, Side.WHITE, listOf(1), 1)
        assertTrue(moves.any { it.from == 13 && it.to == 14 })
    }

    @Test fun sixPointBlockRuleAlsoAppliesToBlack() {
        val p = Position(List(24) { i ->
            when (i) {
                0 -> 15
                2, 3, 4, 5, 6, 19 -> -1
                else -> 0
            }
        })
        val moves = Rules.legalMoves(p, Side.BLACK, listOf(6), 1)
        assertFalse(moves.any { it.from == 19 && it.to == 1 })
    }

    @Test fun botOnlyReceivesMovesInItsLongBackgammonDirection() {
        val p = Position(List(24) { i -> when (i) { 18 -> -2; 4 -> 2; else -> 0 } })
        val moves = Rules.legalMoves(p, Side.BLACK, listOf(3, 5), 1)
        assertTrue(moves.isNotEmpty())
        assertTrue(moves.all { it.to == -1 || it.to > it.from })
        val selected = Bot.chooseMove(p, Side.BLACK, moves, listOf(3, 5), 1, 3)
        assertTrue(moves.contains(selected))
    }
    @Test fun sixPointBlockAcrossTheBoardCornerIsCountedAlongOpponentRoute() {
        val p = Position(List(24) { i ->
            when (i) {
                12 -> -15
                0, 1, 2, 15, 22, 23 -> 1
                else -> 0
            }
        })
        val moves = Rules.legalMoves(p, Side.WHITE, listOf(6), 1)
        assertFalse(moves.any { it.from == 15 && it.to == 21 })
    }

    @Test fun doubleCanBePlayedAcrossTwoCheckersWithoutLosingLegalDestinations() {
        val position = Position(List(24) { i -> when (i) {
            0 -> 1
            5 -> 1
            9 -> -1
            14 -> -1
            else -> 0
        } })
        val paths = Rules.legalMovePaths(position, Side.WHITE, listOf(3, 3, 3, 3), 0)

        assertTrue("The legal turn should use all four dice", paths.any { it.size == 4 })
        val firstCheckerPrefixes = Rules.checkerPrefixes(paths, 0)
        assertTrue("The first checker must be allowed to move 0→3", firstCheckerPrefixes.any {
            it.size == 1 && it.last().to == 3
        })
        assertTrue("The first checker must be allowed to continue 3→6", firstCheckerPrefixes.any {
            it.size == 2 && it.last().to == 6
        })
        assertTrue("The route must then be able to continue with a different checker",
            paths.any { it.size == 4 && it[0].from == 0 && it[1].from == 3 && it[2].from == 5 && it[3].from == 8 })
    }

    @Test fun fourEqualThreesCanBeCombinedIntoOneTwelvePointCheckerMove() {
        val position = Position(List(24) { i -> when (i) {
            0 -> 2
            18 -> -15
            else -> 0
        } })

        val paths = Rules.legalMovePaths(position, Side.WHITE, listOf(3, 3, 3, 3), 0)
        val route = paths.firstOrNull {
            it.firstOrNull()?.from == 0 &&
                it.lastOrNull()?.to == 12 &&
                Rules.isSingleCheckerPath(it)
        }

        assertNotNull("A checker must be able to travel 3+3+3+3 as one continuous route", route)
        assertEquals(4, route!!.size)
        assertEquals(12, route.sumOf { it.die })
        assertEquals(listOf(3, 6, 9, 12), route.map { it.to })
    }

    @Test fun resultScoringDistinguishesOrdinaryMarsHomeMarsAndCox() {
        val ordinary = Position(List(24) { i -> if (i == 12) -14 else 0 }, whiteOff = 15, blackOff = 1)
        val mars = Position(List(24) { i -> if (i == 18) -15 else 0 }, whiteOff = 15)
        val homeMars = Position(List(24) { i -> if (i == 6) -15 else 0 }, whiteOff = 15)
        val cox = Position(List(24) { i -> when (i) {
            12 -> -1
            18 -> -14
            else -> 0
        } }, whiteOff = 15)

        assertEquals(GameResultType.ORDINARY, Rules.classifyResult(ordinary, Side.BLACK))
        assertEquals(GameResultType.MARS, Rules.classifyResult(mars, Side.BLACK))
        assertEquals(GameResultType.HOME_MARS, Rules.classifyResult(homeMars, Side.BLACK))
        assertEquals(GameResultType.COX, Rules.classifyResult(cox, Side.BLACK))
    }

    @Test fun resultClassificationUsesTheSameRelativeQuartersForWhite() {
        val homeMars = Position(List(24) { i -> if (i == 18) 15 else 0 }, blackOff = 15)
        val cox = Position(List(24) { i -> when (i) {
            0 -> 1
            6 -> 14
            else -> 0
        } }, blackOff = 15)

        assertEquals(GameResultType.HOME_MARS, Rules.classifyResult(homeMars, Side.WHITE))
        assertEquals(GameResultType.COX, Rules.classifyResult(cox, Side.WHITE))
    }
    @Test fun homePointNumbersMatchThePhysicalGuttersForBothSides() {
        // Белые снизу справа: 6-5-4-3-2-1-желоб.
        assertEquals(6, Side.WHITE.homePointNumber(18))
        assertEquals(1, Side.WHITE.homePointNumber(23))
        // Чёрные сверху слева: желоб-1-2-3-4-5-6.
        assertEquals(1, Side.BLACK.homePointNumber(11))
        assertEquals(6, Side.BLACK.homePointNumber(6))
        assertNull(Side.WHITE.homePointNumber(17))
        assertNull(Side.BLACK.homePointNumber(12))
    }

    @Test fun oversizedDieCanBearOffFromLowerNumberedPointWhenExactPointIsEmpty() {
        // Пункт 1 можно снять костью 2, если пункт 2 пуст.
        val position = Position(List(24) { i -> when (i) {
            23 -> 1
            12 -> -15
            else -> 0
        } })
        val moves = Rules.legalMoves(position, Side.WHITE, listOf(2), 0)
        assertTrue(moves.any { it.from == 23 && it.to == -1 && it.die == 2 })
    }

    @Test fun oversizedDieMustUseExactPointWhenItIsOccupied() {
        // Если на пункте 2 есть шашка, кость 2 снимает именно её,
        // но не позволяет снять шашку с пункта 1.
        val position = Position(List(24) { i -> when (i) {
            22, 23 -> 1
            12 -> -15
            else -> 0
        } })
        val moves = Rules.legalMoves(position, Side.WHITE, listOf(2), 0)
        assertTrue(moves.any { it.from == 22 && it.to == -1 && it.die == 2 })
        assertFalse(moves.any { it.from == 23 && it.to == -1 && it.die == 2 })
    }

    @Test fun oversizedDieCannotBearOffWhileAnyHigherHomePointIsOccupied() {
        // Кубик 6 не снимает шашку с пункта 3, пока на пункте 5 остаётся шашка.
        val position = Position(List(24) { i -> when (i) {
            19, 21 -> 1 // пункты 5 и 3
            12 -> -15
            else -> 0
        } })
        val moves = Rules.legalMoves(position, Side.WHITE, listOf(6), 0)
        assertFalse(moves.any { it.from == 21 && it.to == -1 && it.die == 6 })
        assertTrue(moves.any { it.from == 19 && it.to == -1 && it.die == 6 })
    }

    @Test fun rollTwoAndThreeCanUseBothDiceIncludingBearOffFromPointOne() {
        // На пунктах 1 и 4 стоят шашки. Сначала кость 3 переводит
        // шашку с пункта 4 на пункт 1, затем кость 2 снимает её с пункта 1.
        // После первого хода пункт 4 освобождён, а пункты 2..6 пусты.
        val position = Position(List(24) { i -> when (i) {
            20, 23 -> 1
            12 -> -15
            else -> 0
        } })
        val paths = Rules.legalMovePaths(position, Side.WHITE, listOf(2, 3), 0)
        assertTrue("Должен существовать полный ход с выбросом с пункта 1",
            paths.any { path ->
                path.size == 2 &&
                    path[0] == Move(from = 20, to = 23, die = 3) &&
                    path[1] == Move(from = 23, to = -1, die = 2)
            })
    }


    @Test fun oversizedFiveAndOneMoveInsideHomeBeforeBearingOffForBothSides() {
        val white = Position(List(24) { i -> when (i) {
            20, 21, 23 -> 1
            12 -> -15
            else -> 0
        } })
        val whitePaths = Rules.legalMovePaths(white, Side.WHITE, listOf(5, 1), 0)
        assertTrue("Белые сначала должны использовать единицу для хода внутри дома, затем пятёрку для выброса",
            whitePaths.any { path ->
                path.size == 2 && path[0].die == 1 && path[0].to != -1 &&
                    path[1].die == 5 && path[1].to == -1
            })

        val black = Position(List(24) { i -> when (i) {
            8, 9, 11 -> -1
            0 -> 15
            else -> 0
        } })
        val blackPaths = Rules.legalMovePaths(black, Side.BLACK, listOf(5, 1), 0)
        assertTrue("Чёрные сначала должны использовать единицу для хода внутри дома, затем пятёрку для выброса",
            blackPaths.any { path ->
                path.size == 2 && path[0].die == 1 && path[0].to != -1 &&
                    path[1].die == 5 && path[1].to == -1
            })
    }

    @Test fun oversizedFiveAndOneMustUseAvailableHomeMoveBeforeBearingOff() {
        // Пока единицей можно передвинуть шашку внутри дома, выброс пятёркой запрещён.
        val p = Position(List(24) { i -> when (i) {
            20, 21, 23 -> 1
            12 -> -15
            else -> 0
        } })
        val paths = Rules.legalMovePaths(p, Side.WHITE, listOf(5, 1), 0)

        assertTrue("Сначала должна быть сыграна единица внутри дома, затем пятёрка на выброс",
            paths.any { path ->
                path.size == 2 &&
                    path[0].die == 1 && path[0].to != -1 &&
                    path[1].die == 5 && path[1].to == -1
            })
    }

    @Test fun doubleFourCanBearOffSeveralCheckersInOrderAcrossSeparateSteps() {
        val position = Position(List(24) { i -> when (i) {
            20, 21, 22 -> 1
            12 -> -15
            else -> 0
        } }, whiteOff = 12)

        val paths = Rules.legalMovePaths(position, Side.WHITE, listOf(4, 4, 4, 4), 0)

        assertTrue("The four must be used first on physical point 4, then 3 and 2",
            paths.any { path ->
                path.size == 3 &&
                    path.map { it.from } == listOf(20, 21, 22) &&
                    path.all { it.to == -1 && it.die == 4 }
            })
    }

    @Test fun oversizedDieCannotSkipCheckerOnFartherPointFiveOrSix() {
        // Пункт 5 (progress 19) нельзя снять перебросом 6,
        // если шашка остаётся на более дальнем пункте 6 (progress 18).
        // Шашки на пунктах 3 и 1 при этом не должны мешать выносу с 4.
        val p = Position(List(24) { i -> when (i) {
            18, 19, 21, 23 -> 1
            12 -> -15
            else -> 0
        } })
        val moves = Rules.legalMoves(p, Side.WHITE, listOf(6), 0)

        assertFalse("Нельзя перепрыгнуть шашку на пункте 6",
            moves.any { it.from == 19 && it.to == -1 })
        assertTrue("С пункта 6 можно снять точным броском 6",
            moves.any { it.from == 18 && it.to == -1 })
    }


    @Test fun homeMoveMustBePlayedBeforeBearingOffWithFiveAndOne() {
        // Белые стоят на пунктах 4 и 1. Пока единицей можно сделать ход внутри дома,
        // сначала выполняется этот ход, и только затем разрешается выброс.
        val position = Position(List(24) { i -> when (i) {
            20, 23 -> 1
            12 -> -15
            else -> 0
        } })

        val firstMoves = Rules.legalMoves(position, Side.WHITE, listOf(5, 1), 0)
        assertTrue("Сначала должен быть доступен ход единицей внутри дома",
            firstMoves.any { it.die == 1 && it.to != -1 })
        assertFalse("Пятёркой нельзя выбрасывать, пока доступен ход внутри дома",
            firstMoves.any { it == Move(from = 20, to = -1, die = 5) })

        val afterHomeMove = Rules.apply(
            position, Side.WHITE, Move(from = 20, to = 21, die = 1)
        )
        val remaining = Rules.legalMoves(afterHomeMove, Side.WHITE, listOf(5), 0)

        assertTrue("После обязательного хода внутри дома пятёрка должна разрешать выброс",
            remaining.any { it.to == -1 && it.die == 5 })
    }

    @Test fun turnSearchPrioritizesHomeMoveBeforeBearingOffWithDifferentDice() {
        val position = Position(List(24) { i -> when (i) {
            20, 23 -> 1
            12 -> -15
            else -> 0
        } })
        val paths = Rules.legalMovePaths(position, Side.WHITE, listOf(5, 1), 0)

        assertTrue("Полный ход должен сначала использовать единицу внутри дома, затем выбросить шашку пятёркой",
            paths.any { path ->
                path.size == 2 && path[0].die == 1 && path[0].to != -1 &&
                    path[1].die == 5 && path[1].to == -1
            })
    }

} })
        val paths = Rules.legalMovePaths(position, Side.WHITE, listOf(5, 1), 0)

        assertTrue(paths.any { path ->
            path.size == 2 && path.all { it.to == -1 } &&
                path.map { it.die }.toSet() == setOf(1, 5)
        })
    }
}
