package ru.cosmosa27.backgammon

import android.app.Activity
import android.app.AlertDialog
import android.content.pm.ActivityInfo
import android.graphics.*
import android.media.AudioManager
import android.media.ToneGenerator
import android.os.Bundle
import android.view.Gravity
import android.view.MotionEvent
import android.view.View
import android.animation.ValueAnimator
import android.view.animation.DecelerateInterpolator
import android.widget.*
import kotlin.math.max
import kotlin.math.min
import kotlin.math.PI

class MainActivity : Activity() {
    private val game = GameEngine()
    private lateinit var root: LinearLayout
    private var wins = 0
    private var losses = 0
    private var selected = -1
    private var matchRecorded = false
    private var toneGenerator: ToneGenerator? = null

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        requestedOrientation = ActivityInfo.SCREEN_ORIENTATION_LANDSCAPE
        val prefs = getSharedPreferences("history", MODE_PRIVATE)
        wins = prefs.getInt("wins", 0)
        losses = prefs.getInt("losses", 0)
        toneGenerator = ToneGenerator(AudioManager.STREAM_MUSIC, 75)
        showMenu()
    }

    private fun makeRoot() = LinearLayout(this).apply {
        orientation = LinearLayout.VERTICAL
        gravity = Gravity.CENTER
        setPadding(12, 6, 12, 6)
        setBackground(android.graphics.drawable.GradientDrawable(android.graphics.drawable.GradientDrawable.Orientation.TOP_BOTTOM, intArrayOf(0xFF17100C.toInt(), 0xFF51301D.toInt(), 0xFF21140E.toInt())).apply { cornerRadius = 0f })
    }

    private fun label(text: String, size: Float, color: Int = 0xFFF2D7AC.toInt()) =
        TextView(this).apply {
            this.text = text
            textSize = size
            setTextColor(color)
            gravity = Gravity.CENTER
            typeface = Typeface.create("serif", Typeface.BOLD)
            setPadding(6, 3, 6, 3)
            includeFontPadding = false
            maxLines = 2
        }

    private fun actionButton(text: String, action: () -> Unit) =
        Button(this).apply {
            this.text = text
            textSize = 16f
            setOnClickListener { action() }
        }

    private fun showMenu() {
        root = makeRoot()
        root.addView(label("ДЛИННЫЕ НАРДЫ", 30f), LinearLayout.LayoutParams(-1, 48))
        root.addView(label("COSMOS  •  КЛАССИЧЕСКАЯ ИГРА", 14f, 0xFFD4A66B.toInt()), LinearLayout.LayoutParams(-1, 28))
        root.addView(label("Сложность соперника", 15f), LinearLayout.LayoutParams(-1, 30))
        val levels = Spinner(this).apply {
            adapter = ArrayAdapter(this@MainActivity, android.R.layout.simple_spinner_dropdown_item,
                listOf("1 — Новичок", "2 — Лёгкий", "3 — Средний", "4 — Сильный", "5 — Мастер"))
            setSelection((game.difficulty - 1).coerceIn(0, 4))
            onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
                override fun onNothingSelected(parent: AdapterView<*>?) {}
                override fun onItemSelected(parent: AdapterView<*>?, view: View?, position: Int, id: Long) {
                    game.difficulty = position + 1
                }
            }
        }
        root.addView(levels, LinearLayout.LayoutParams(300, 46))
        root.addView(actionButton("ИГРАТЬ") { startGame() }, LinearLayout.LayoutParams(300, 50))
        root.addView(actionButton("СТАТИСТИКА") { showStatistics() }, LinearLayout.LayoutParams(300, 46))
        root.addView(label("Белые шашки • деревянная доска • игра офлайн", 12f, 0xFFC9AE8B.toInt()), LinearLayout.LayoutParams(-1, 28))
        setContentView(root)
    }

    private fun startGame() {
        game.reset()
        selected = -1
        matchRecorded = false
        showGame()
        refreshBoard()
    }

    private fun showGame() {
        root = makeRoot()
        val top = LinearLayout(this).apply { gravity = Gravity.CENTER_VERTICAL }
        top.addView(actionButton("← НАЗАД") { confirmExit() }, LinearLayout.LayoutParams(145, 46))
        val status = label(game.lastMessage, 14f)
        status.maxLines = 1
        status.tag = "gameStatus"
        top.addView(status, LinearLayout.LayoutParams(0, 46, 1f))
        top.addView(actionButton("НОВАЯ ПАРТИЯ") {
            AlertDialog.Builder(this).setTitle("Начать заново?")
                .setMessage("Текущая партия будет засчитана как поражение.")
                .setNegativeButton("Отмена", null)
                .setPositiveButton("Начать") { _, _ -> recordLoss(); startGame() }.show()
        }, LinearLayout.LayoutParams(165, 46))
        root.addView(top)
        val hint = label("Первый бросок определяет, кто начинает. Кубики — в центре доски.", 12f, 0xFFE0C49B.toInt())
        hint.maxLines = 2
        hint.tag = "gameHint"
        root.addView(hint, LinearLayout.LayoutParams(-1, 38))
        val board = BoardView()
        board.tag = "board"
        root.addView(board, LinearLayout.LayoutParams(-1, 0, 1f))
        setContentView(root)
    }

    private fun refreshBoard() {
        root.findViewWithTag<View>("board")?.invalidate()
        root.findViewWithTag<TextView>("gameStatus")?.text =
            game.lastMessage + if (game.dice.isNotEmpty()) "   •   " + game.dice.joinToString("  ") else ""
        root.findViewWithTag<TextView>("gameHint")?.text = when {
            game.gameOver -> game.lastMessage
            !game.whiteTurn -> "Ход бота…"
            game.awaitingOpeningRoll -> "Нажмите на кубики в центре — первый бросок определит очередность"
            game.dice.isEmpty() -> "Кубики бросаются автоматически"
            selected >= 0 -> "Выберите подсвеченный пункт для хода"
            else -> "Ваш ход: выберите белую шашку"
        }
    }

    private fun playDice() {
        toneGenerator?.startTone(ToneGenerator.TONE_PROP_BEEP, 180)
        root.findViewWithTag<BoardView>("board")?.animateDice()
    }
    private fun playMove() { toneGenerator?.startTone(ToneGenerator.TONE_PROP_ACK, 90) }

    private fun rollForPlayer() {
        if (!game.whiteTurn || game.gameOver || game.dice.isNotEmpty()) return
        if (game.awaitingOpeningRoll) game.openingRoll() else return
        playDice()
        refreshBoard()
        if (!game.whiteTurn && !game.gameOver) runBotTurn()
    }

    private fun runBotTurn() {
        refreshBoard()
        root.findViewWithTag<View>("board")?.postDelayed({
            if (!game.gameOver && !game.whiteTurn) {
                game.botTurn()
                playDice()
                playMove()
                finishIfNeeded()
                if (!game.gameOver && game.whiteTurn && game.dice.isEmpty()) {
                    game.roll() // Автоматический бросок в начале хода игрока.
                    playDice()
                    if (!game.whiteTurn) {
                        refreshBoard()
                        runBotTurn()
                        return@postDelayed
                    }
                }
                refreshBoard()
            }
        }, 700)
    }

    private fun finishIfNeeded() {
        if (!game.gameOver || matchRecorded) return
        matchRecorded = true
        if (game.lastMessage.startsWith("Победа")) wins++ else losses++
        saveStats()
        toneGenerator?.startTone(ToneGenerator.TONE_PROP_PROMPT, 350)
        AlertDialog.Builder(this)
            .setTitle(if (game.lastMessage.startsWith("Победа")) "Победа!" else "Партия окончена")
            .setMessage(game.lastMessage + "\n\nПобед: $wins   Поражений: $losses")
            .setPositiveButton("В главное меню") { _, _ -> showMenu() }
            .setNegativeButton("Ещё партию") { _, _ -> startGame() }
            .setCancelable(false).show()
    }

    private fun recordLoss() {
        if (matchRecorded || game.gameOver) return
        matchRecorded = true
        losses++
        saveStats()
    }

    private fun saveStats() {
        getSharedPreferences("history", MODE_PRIVATE).edit()
            .putInt("wins", wins).putInt("losses", losses).apply()
    }

    private fun confirmExit() {
        if (game.gameOver) { showMenu(); return }
        AlertDialog.Builder(this)
            .setTitle("Покинуть партию?")
            .setMessage("Если выйти сейчас, партия будет засчитана как поражение.")
            .setNegativeButton("Продолжить игру", null)
            .setPositiveButton("Сдаться и выйти") { _, _ -> recordLoss(); showMenu() }
            .show()
    }

    private fun showStatistics() {
        val total = wins + losses
        val percent = if (total == 0) 0 else wins * 100 / total
        AlertDialog.Builder(this).setTitle("Статистика игр")
            .setMessage("Всего партий: $total\nПобеды: $wins\nПоражения: $losses\nПроцент побед: $percent%")
            .setPositiveButton("Назад", null).show()
    }

    @Deprecated("Deprecated in Android API")
    override fun onBackPressed() { confirmExit() }

    override fun onDestroy() {
        toneGenerator?.release()
        toneGenerator = null
        super.onDestroy()
    }

    inner class BoardView : View(this) {
        private val p = Paint(Paint.ANTI_ALIAS_FLAG)
        private var pointWidth = 0f
        private var leftStart = 0f
        private var rightStart = 0f
        private var topEdge = 0f
        private var bottomEdge = 0f
        private var middle = 0f
        private var barWidth = 0f
        private var legalTargets = emptySet<Int>()
        private var diceRotation = 0f
        private var diceScale = 1f
        private var diceAnimator: ValueAnimator? = null

        fun animateDice() {
            diceAnimator?.cancel()
            diceAnimator = ValueAnimator.ofFloat(0f, 1f).apply {
                duration = 620L
                interpolator = DecelerateInterpolator()
                addUpdateListener { animator ->
                    val t = animator.animatedValue as Float
                    diceRotation = 540f * (1f - t)
                    diceScale = 0.78f + 0.22f * (0.5f - 0.5f * kotlin.math.cos(t * PI.toFloat() * 5f))
                    invalidate()
                }
                start()
            }
        }

        override fun onDraw(canvas: Canvas) {
            super.onDraw(canvas)
            val w = width.toFloat()
            val h = height.toFloat()
            canvas.drawColor(0xFF23140E.toInt())
            val outer = RectF(8f, 5f, w - 8f, h - 5f)
            p.shader = LinearGradient(outer.left, outer.top, outer.right, outer.bottom, 0xFFE0B879.toInt(), 0xFF70401F.toInt(), Shader.TileMode.CLAMP)
            canvas.drawRoundRect(outer, 18f, 18f, p)
            p.shader = null
            p.color = 0x66F7D69A
            val inner = RectF(20f, 16f, w - 20f, h - 16f)
            p.shader = LinearGradient(inner.left, inner.top, inner.right, inner.bottom, 0xFF81502F.toInt(), 0xFF3B2115.toInt(), Shader.TileMode.CLAMP)
            canvas.drawRoundRect(inner, 9f, 9f, p)
            p.shader = null
            // Тонкие волокна дерева на игровом поле.
            p.color = 0x227F4A28
            p.strokeWidth = 1f
            for (grain in 0..18) {
                val gy = inner.top + 10f + grain * (inner.height() - 20f) / 18f
                canvas.drawLine(inner.left + 5f, gy, inner.right - 5f, gy + (grain % 3 - 1) * 2f, p)
            }
            barWidth = max(34f, w * 0.045f)
            val halfWidth = (inner.width() - barWidth - 20f) / 2f
            pointWidth = halfWidth / 6f
            leftStart = inner.left + 10f
            rightStart = inner.centerX() + barWidth / 2f
            topEdge = inner.top + 8f
            bottomEdge = inner.bottom - 8f
            middle = inner.centerY()
            for (col in 0..11) {
                val x = if (col < 6) leftStart + col * pointWidth else rightStart + (col - 6) * pointWidth
                val topIndex = 11 - col
                val bottomIndex = 12 + col
                drawPoint(canvas, x, topEdge, middle - 15f, col, topIndex, true)
                drawPoint(canvas, x, bottomEdge, middle + 15f, col, bottomIndex, false)
                drawStack(canvas, topIndex, x + pointWidth / 2f, topEdge, true)
                drawStack(canvas, bottomIndex, x + pointWidth / 2f, bottomEdge, false)
            }
            p.color = 0xFF28170F.toInt()
            canvas.drawRect(inner.centerX() - barWidth / 2f, inner.top, inner.centerX() + barWidth / 2f, inner.bottom, p)
            drawDice(canvas, inner.centerX(), middle)
            p.color = 0xFFE8C99A.toInt()
            p.textSize = 12f
            p.typeface = Typeface.create("serif", Typeface.BOLD)
            canvas.drawText("БЕЛЫЕ", inner.left + 12f, inner.top + 14f, p)
            canvas.drawText("ЧЁРНЫЕ", inner.left + 12f, inner.bottom - 4f, p)
        }

        private fun drawPoint(c: Canvas, x: Float, y1: Float, y2: Float, col: Int, index: Int, upper: Boolean) {
            val path = Path()
            val baseY = if (upper) y1 else y2
            val tipY = if (upper) y2 else y1
            path.moveTo(x + 2f, baseY)
            path.lineTo(x + pointWidth - 2f, baseY)
            path.lineTo(x + pointWidth / 2f, tipY)
            path.close()
            p.color = if (col % 2 == 0) 0xFF9B4F32.toInt() else 0xFFE8C895.toInt()
            c.drawPath(path, p)
            if (index == selected || index in legalTargets) {
                p.color = if (index == selected) 0x6679D9B0 else 0x66FFD65A
                c.drawPath(path, p)
                p.color = if (index == selected) 0xFF9AF0C5.toInt() else 0xFFFFE08A.toInt()
                p.style = Paint.Style.STROKE
                p.strokeWidth = 3.5f
                c.drawPath(path, p)
                p.style = Paint.Style.FILL
            }
        }

        private fun drawStack(c: Canvas, index: Int, cx: Float, edge: Float, upper: Boolean) {
            val count = kotlin.math.abs(game.points[index])
            if (count == 0) return
            val radius = min(pointWidth * 0.39f, height * 0.075f).coerceAtLeast(7f)
            val step = min(radius * 1.5f, (middle - topEdge - 22f) / 5.2f)
            for (i in 0 until min(count, 5)) {
                val cy = if (upper) edge + radius + i * step else edge - radius - i * step
                p.color = if (game.points[index] > 0) 0xFFF7E9CD.toInt() else 0xFF201D1A.toInt()
                c.drawCircle(cx, cy, radius, p)
                p.color = 0xFFC89B62.toInt()
                p.style = Paint.Style.STROKE
                p.strokeWidth = 2f
                c.drawCircle(cx, cy, radius, p)
                p.style = Paint.Style.FILL
                if (i == 4 && count > 5) {
                    p.color = if (game.points[index] > 0) Color.BLACK else Color.WHITE
                    p.textSize = 12f
                    c.drawText(count.toString(), cx - 5f, cy + 4f, p)
                }
            }
        }

        private fun drawDice(c: Canvas, cx: Float, cy: Float) {
            val size = min(64f, height * 0.22f).coerceAtLeast(46f)
            val shown = if (game.dice.isEmpty()) listOf(0, 0) else game.dice.take(2)
            for (i in shown.indices) {
                val x = cx + (i - 0.5f) * (size + 14f)
                val save = c.save()
                c.rotate(diceRotation, x, cy)
                c.scale(diceScale, diceScale, x, cy)
                val rect = RectF(x - size / 2f, cy - size / 2f, x + size / 2f, cy + size / 2f)
                p.shader = LinearGradient(rect.left, rect.top, rect.right, rect.bottom, 0xFFFFF9EA.toInt(), 0xFFE2C99F.toInt(), Shader.TileMode.CLAMP)
                c.drawRoundRect(rect, 10f, 10f, p)
                p.shader = null
                p.color = 0xFF6D482C.toInt()
                p.style = Paint.Style.STROKE
                p.strokeWidth = 2.2f
                c.drawRoundRect(rect, 10f, 10f, p)
                p.style = Paint.Style.FILL
                val value = shown[i]
                val d = size * 0.075f
                val a = size * 0.23f
                val b = size * 0.23f
                val pips = when (value) {
                    1 -> listOf(0f to 0f)
                    2 -> listOf(-a to -b, a to b)
                    3 -> listOf(-a to -b, 0f to 0f, a to b)
                    4 -> listOf(-a to -b, a to -b, -a to b, a to b)
                    5 -> listOf(-a to -b, a to -b, 0f to 0f, -a to b, a to b)
                    6 -> listOf(-a to -b, a to -b, -a to 0f, a to 0f, -a to b, a to b)
                    else -> emptyList()
                }
                p.color = 0xFF4A2D1C.toInt()
                pips.forEach { (dx, dy) -> c.drawCircle(x + dx, cy + dy, d, p) }
                if (value == 0) {
                    p.color = 0xFF9A7855.toInt()
                    c.drawCircle(x, cy, d * 1.15f, p)
                }
                c.restoreToCount(save)
            }
            if (game.dice.isEmpty() && game.awaitingOpeningRoll && !game.gameOver) {
                p.color = 0xFFEFD3A4.toInt()
                p.textSize = 12f
                p.typeface = Typeface.create("sans-serif-medium", Typeface.BOLD)
                val prompt = "НАЖМИТЕ ДЛЯ БРОСКА"
                c.drawText(prompt, cx - p.measureText(prompt) / 2f, cy + size + 22f, p)
            }
        }

        override fun onTouchEvent(event: MotionEvent): Boolean {
            if (event.action != MotionEvent.ACTION_UP || game.gameOver || !game.whiteTurn) return true
            if (game.dice.isEmpty()) {
                if (game.awaitingOpeningRoll) rollForPlayer()
                return true
            }
            // В длинных нардах вынос выполняется нажатием на центральную зону кубиков.
            if (selected >= 0 && -1 in legalTargets &&
                kotlin.math.abs(event.x - width / 2f) < barWidth &&
                kotlin.math.abs(event.y - height / 2f) < height * 0.18f) {
                if (game.move(selected, -1)) {
                    selected = -1
                    legalTargets = emptySet()
                    playMove()
                    finishIfNeeded()
                    if (!game.whiteTurn && !game.gameOver) runBotTurn()
                    invalidate()
                    refreshBoard()
                }
                return true
            }
            val col = if (event.x < width / 2f - barWidth / 2f) {
                ((event.x - leftStart) / pointWidth).toInt().coerceIn(0, 5)
            } else if (event.x > width / 2f + barWidth / 2f) {
                6 + ((event.x - rightStart) / pointWidth).toInt().coerceIn(0, 5)
            } else return true
            val index = if (event.y < height / 2f) 11 - col else 12 + col
            if (selected < 0) {
                if (game.points[index] > 0) {
                    selected = index
                    legalTargets = game.legalMoves().filter { it.from == index }.map { it.to }.toSet()
                }
            } else {
                val move = game.legalMoves().firstOrNull { it.from == selected && it.to == index }
                if (move != null && game.move(selected, index)) {
                    selected = -1
                    legalTargets = emptySet()
                    playMove()
                    finishIfNeeded()
                    if (!game.whiteTurn && !game.gameOver) runBotTurn()
                } else if (game.points[index] > 0) {
                    selected = index
                    legalTargets = game.legalMoves().filter { it.from == index }.map { it.to }.toSet()
                } else {
                    selected = -1
                    legalTargets = emptySet()
                }
            }
            invalidate()
            refreshBoard()
            return true
        }
    }
}
