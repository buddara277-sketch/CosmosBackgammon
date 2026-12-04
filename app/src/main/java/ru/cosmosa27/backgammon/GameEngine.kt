package ru.cosmosa27.backgammon

import kotlin.random.Random

/** Игровой фасад для интерфейса. Все проверки ходов выполняет чистый Rules.kt. */
class GameEngine {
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
    private var isDoubleRoll = false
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
        isDoubleRoll = false
        awaitingOpeningRoll = true
        lastMessage = "Нажмите на кубики для первого броска"
    }

    fun openingRoll() {
        if (gameOver || dice.isNotEmpty() || !awaitingOpeningRoll) return
        awaitingOpeningRoll = false
        var white = Random.nextInt(1, 7)
        var black = Random.nextInt(1, 7)
        while (white == black) {
            white = Random.nextInt(1, 7)
            black = Random.nextInt(1, 7)
        }
        whiteTurn = white > black
        isDoubleRoll = false
        dice = mutableListOf(white, black)
        lastRolledDice = dice.toList()
        usedDice.clear()
        lastMessage = if (whiteTurn) "Первый ход за вами: $white против $black"
            else "Бот начинает: $black против $white"
    }

    fun roll() {
        if (gameOver || dice.isNotEmpty()) return
        val a = Random.nextInt(1, 7)
        val b = Random.nextInt(1, 7)
        isDoubleRoll = a == b
        dice = if (isDoubleRoll) mutableListOf(a, a, a, a) else mutableListOf(a, b)
        lastRolledDice = dice.toList()
        usedDice.clear()
        lastMessage = "Кубики: $a и $b"
        if (legalMoves().isEmpty()) endTurn()
    }

    fun legalMoves(): List<Move> = Rules.legalMoves(
        position, if (whiteTurn) Side.WHITE else Side.BLACK, dice, headMoves, isDoubleRoll
    )

    fun move(from: Int, to: Int): Boolean {
        if (gameOver) return false
        val move = legalMoves().firstOrNull { it.from == from && it.to == to } ?: return false
        apply(move)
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
            position, Side.BLACK, moves, dice, headMoves, difficulty, isDoubleRoll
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
