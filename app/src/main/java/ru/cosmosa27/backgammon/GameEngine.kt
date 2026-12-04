package ru.cosmosa27.backgammon

import kotlin.random.Random

/** Игровой фасад для интерфейса. Все проверки ходов выполняет чистый Rules.kt. */
class GameEngine(
    private val diceSource: () -> Pair<Int, Int> = {
        Random.nextInt(1, 7) to Random.nextInt(1, 7)
    }
) {
    private var position = Position.initial()
    val points: IntArray get() = position.points.toIntArray()
    val whiteBarredOff: Int get() = position.whiteOff
    val blackBarredOff: Int get() = position.blackOff
    var dice = mutableListOf<Int>()
        private set
    var lastRolledDice: List<Int> = emptyList()
        private set
    var usedDice = mutableListOf<Int>()
        private set
    var whiteTurn = true
        private set
    var gameOver = false
        private set
    var lastMessage = "Бросьте кубики"
        private set
    var difficulty = 3
    private var headMoves = 0
    private var undoPosition: Position? = null
    private var undoDice: List<Int> = emptyList()
    private var undoUsedDice: List<Int> = emptyList()
    private var undoHeadMoves = 0
    private var undoLastMessage = ""
    private var playerActionsThisTurn = 0
    val canUndoPlayerMove: Boolean
        get() = undoPosition != null && playerActionsThisTurn == 1 && whiteTurn && !gameOver

    private fun beginPlayerAction() {
        if (!whiteTurn) return
        if (playerActionsThisTurn == 0) {
            undoPosition = position
            undoDice = dice.toList()
            undoUsedDice = usedDice.toList()
            undoHeadMoves = headMoves
            undoLastMessage = lastMessage
        } else {
            undoPosition = null
        }
        playerActionsThisTurn++
    }

    fun undoPlayerMove(): Boolean {
        if (!canUndoPlayerMove) return false
        position = undoPosition ?: return false
        dice = undoDice.toMutableList()
        usedDice = undoUsedDice.toMutableList()
        headMoves = undoHeadMoves
        lastMessage = undoLastMessage
        undoPosition = null
        playerActionsThisTurn = 0
        return true
    }

    private var isDoubleRoll = false
    private var allowTwoFromHead = false
    private var secondPlayerFirstTurnPending = false
    var awaitingOpeningRoll = true
        private set

    fun reset() {
        position = Position.initial()
        dice.clear()
        lastRolledDice = emptyList()
        usedDice.clear()
        whiteTurn = true
        gameOver = false
        headMoves = 0
        undoPosition = null
        playerActionsThisTurn = 0
        isDoubleRoll = false
        allowTwoFromHead = false
        secondPlayerFirstTurnPending = false
        awaitingOpeningRoll = true
        lastMessage = "Нажмите на кубики для первого броска"
    }

    fun openingRoll() {
        if (gameOver || dice.isNotEmpty() || !awaitingOpeningRoll) return
        awaitingOpeningRoll = false
        var (white, black) = diceSource()
        while (white == black) {
            val reroll = diceSource()
            white = reroll.first
            black = reroll.second
        }
        whiteTurn = white > black
        isDoubleRoll = false
        allowTwoFromHead = false
        secondPlayerFirstTurnPending = true
        dice = mutableListOf(white, black)
        lastRolledDice = dice.toList()
        usedDice.clear()
        lastMessage = if (whiteTurn) "Первый ход за вами: $white против $black"
            else "Бот начинает: $black против $white"
    }

    fun roll() {
        if (gameOver || dice.isNotEmpty()) return
        val (a, b) = diceSource()
        isDoubleRoll = a == b
        allowTwoFromHead = secondPlayerFirstTurnPending &&
            isDoubleRoll && a in setOf(3, 4, 6)
        secondPlayerFirstTurnPending = false
        dice = if (isDoubleRoll) mutableListOf(a, a, a, a) else mutableListOf(a, b)
        lastRolledDice = dice.toList()
        usedDice.clear()
        undoPosition = null
        playerActionsThisTurn = 0
        lastMessage = "Кубики: $a и $b"
        if (legalMoves().isEmpty()) endTurn()
    }

    fun legalMoves(): List<Move> = Rules.legalMoves(
        position, if (whiteTurn) Side.WHITE else Side.BLACK, dice, headMoves, allowTwoFromHead
    )

    fun legalMovePath(from: Int, to: Int): List<Move> {
        val paths = Rules.legalMovePaths(
            position, if (whiteTurn) Side.WHITE else Side.BLACK, dice, headMoves, allowTwoFromHead
        )

        // Вынос — отдельное действие одной шашки за одну кость.
        // Остальные кости можно использовать следующим отдельным ходом.
        if (to == -1) {
            return paths.firstOrNull { path ->
                path.firstOrNull()?.from == from && path.firstOrNull()?.to == -1
            }?.take(1).orEmpty()
        }

        // Сначала ищем полный непрерывный маршрут одной и той же шашки.
        // Для дубля 3+3+3+3 это позволяет выбрать конечную точку после всех четырёх шагов.
        val sameCheckerPaths = paths.filter { path ->
            path.firstOrNull()?.from == from && Rules.isSingleCheckerPath(path)
        }
        val complete = sameCheckerPaths
            .filter { it.lastOrNull()?.to == to }
            .maxByOrNull { it.size }
        if (complete != null) return complete

        // Если выбрана промежуточная точка, разрешаем только один отдельный шаг.
        return sameCheckerPaths.firstOrNull { path ->
            path.size == 1 && path.first().to == to
        }?.take(1).orEmpty()
    }

    fun legalDestinations(from: Int): List<Int> {
        val atomic = legalMoves().filter { it.from == from }.map { it.to }
        val combined = Rules.legalMovePaths(
            position, if (whiteTurn) Side.WHITE else Side.BLACK, dice, headMoves, allowTwoFromHead
        )
            .filter { path ->
                path.firstOrNull()?.from == from && Rules.isSingleCheckerPath(path)
            }
            .mapNotNull { it.lastOrNull()?.to }
        return (atomic + combined).distinct()
    }

    /** Обычный ход одной костью — используется ботом и пошаговыми сценариями. */
    fun move(from: Int, to: Int): Boolean {
        if (gameOver) return false
        val step = legalMoves().firstOrNull { it.from == from && it.to == to } ?: return false
        beginPlayerAction()
        apply(step)
        return completeMoveIfNeeded()
    }

    /** Одно касание перемещает одну шашку; сумма костей доступна только для её непрерывного маршрута. */
    fun moveTo(from: Int, to: Int): Boolean {
        if (gameOver) return false
        val path = legalMovePath(from, to)
        if (path.isEmpty()) return false
        beginPlayerAction()
        for (step in path) apply(step)
        return completeMoveIfNeeded()
    }

    private fun completeMoveIfNeeded(): Boolean {
        val side = if (whiteTurn) Side.WHITE else Side.BLACK
        if (position.off(side) >= 15) {
            gameOver = true
            lastMessage = if (whiteTurn) "Победа! Вы выиграли" else "Бот выиграл"
            return true
        }
        if (dice.isEmpty() || legalMoves().isEmpty()) endTurn()
        else lastMessage = "Сделайте следующий ход"
        return true
    }

    private fun apply(move: Move) {
        val side = if (whiteTurn) Side.WHITE else Side.BLACK
        position = Rules.apply(position, side, move)
        if (move.from == side.head) headMoves++
        usedDice.add(move.die)
        dice.remove(move.die)
    }

    private fun endTurn() {
        dice.clear()
        usedDice.clear()
        whiteTurn = !whiteTurn
        headMoves = 0
        isDoubleRoll = false
        allowTwoFromHead = false
        lastMessage = if (whiteTurn) "Ваш ход — белые. Бросьте кубики" else "Ход бота…"
    }

    /**
     * Подготавливает ход бота. Бросок выполняется здесь только если это не
     * первый бросок партии, уже переданный победителю openingRoll().
     */
    fun prepareBotTurn(): Boolean {
        if (gameOver || whiteTurn) return false
        if (dice.isEmpty()) roll()
        if (gameOver || whiteTurn) return false
        if (dice.isNotEmpty() && legalMoves().isEmpty()) {
            endTurn()
            return false
        }
        return !whiteTurn && dice.isNotEmpty()
    }

    /** Выполняет ровно один ход бота, чтобы интерфейс успел показать анимацию. */
    fun botStep(): Move? {
        if (gameOver || whiteTurn || dice.isEmpty()) return null
        val moves = legalMoves()
        if (moves.isEmpty()) {
            endTurn()
            return null
        }
        val chosen = Bot.chooseMove(
            position, Side.BLACK, moves, dice, headMoves, difficulty, allowTwoFromHead
        )
        apply(chosen)
        if (position.blackOff >= 15) {
            gameOver = true
            lastMessage = "Бот выиграл"
        } else if (dice.isEmpty() || legalMoves().isEmpty()) {
            endTurn()
        } else {
            lastMessage = "Бот делает ход"
        }
        return chosen
    }

    /** Синхронный вариант оставлен для тестов и неинтерактивных сценариев. */
    fun botTurn() {
        if (!prepareBotTurn()) return
        var guard = 0
        while (!gameOver && !whiteTurn && dice.isNotEmpty() && guard++ < 4) {
            botStep()
        }
    }
}
