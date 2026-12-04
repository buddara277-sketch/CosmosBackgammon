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
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.PI

class MainActivity : Activity() {
    private val game = GameEngine()
    private lateinit var root: LinearLayout
    private var wins = 0
    private var losses = 0
    private var selected = -1
    private var matchRecorded = false
    private var gameSessionId = 0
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

    private fun dp(value: Int): Int =
        (value * resources.displayMetrics.density + 0.5f).toInt()

    private fun makeRoot() = LinearLayout(this).apply {
        orientation = LinearLayout.VERTICAL
        gravity = Gravity.CENTER
        setPadding(dp(18), dp(8), dp(18), dp(8))
        setBackground(android.graphics.drawable.GradientDrawable(android.graphics.drawable.GradientDrawable.Orientation.TOP_BOTTOM, intArrayOf(0xFF17100C.toInt(), 0xFF51301D.toInt(), 0xFF21140E.toInt())).apply { cornerRadius = 0f })
    }

    private fun label(text: String, size: Float, color: Int = 0xFFF2D7AC.toInt()) =
        TextView(this).apply {
            this.text = text
            textSize = size
            setTextColor(color)
            gravity = Gravity.CENTER
            typeface = Typeface.create("serif", Typeface.BOLD)
            maxLines = 1
            ellipsize = android.text.TextUtils.TruncateAt.END
            setPadding(8, 4, 8, 4)
        }

    private fun actionButton(text: String, action: () -> Unit) =
        Button(this).apply {
            this.text = text
            textSize = 15f
            isAllCaps = false
            setTextColor(0xFFFFE8C6.toInt())
            background = android.graphics.drawable.GradientDrawable().apply {
                setColor(0xFF59351F.toInt())
                cornerRadius = dp(9).toFloat()
                setStroke(dp(1), 0xFFD4A66B.toInt())
            }
            setPadding(dp(10), dp(5), dp(10), dp(5))
            setOnClickListener { action() }
        }

    private fun showMenu() {
        gameSessionId++
        root = makeRoot()
        root.addView(label("ДЛИННЫЕ НАРДЫ", 34f), LinearLayout.LayoutParams(-1, 0, 1f))
        root.addView(label("COSMOS  •  КЛАССИЧЕСКАЯ ИГРА", 17f, 0xFFD4A66B.toInt()))
        root.addView(label("Сложность соперника", 16f))
        val levels = Spinner(this).apply {
            val options = listOf("1 — Новичок", "2 — Лёгкий", "3 — Средний", "4 — Сильный", "5 — Мастер")
            adapter = object : ArrayAdapter<String>(
                this@MainActivity, android.R.layout.simple_spinner_item, options
            ) {
                private fun row(position: Int, dropdown: Boolean): TextView =
                    TextView(this@MainActivity).apply {
                        text = getItem(position)
                        textSize = 16f
                        gravity = Gravity.CENTER
                        setTextColor(0xFFFFE8C6.toInt())
                        setPadding(dp(12), dp(9), dp(12), dp(9))
                        if (dropdown) setBackgroundColor(0xFF382217.toInt())
                    }

                override fun getView(position: Int, convertView: View?, parent: android.view.ViewGroup): View =
                    row(position, false)

                override fun getDropDownView(position: Int, convertView: View?, parent: android.view.ViewGroup): View =
                    row(position, true)
            }
            background = android.graphics.drawable.GradientDrawable().apply {
                setColor(0xFF382217.toInt())
                cornerRadius = dp(8).toFloat()
                setStroke(dp(1), 0xFFD4A66B.toInt())
            }
            setSelection((game.difficulty - 1).coerceIn(0, 4))
            onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
                override fun onNothingSelected(parent: AdapterView<*>?) {}
                override fun onItemSelected(parent: AdapterView<*>?, view: View?, position: Int, id: Long) {
                    game.difficulty = position + 1
                }
            }
        }
        root.addView(levels, LinearLayout.LayoutParams(dp(300), dp(52)))
        root.addView(actionButton("ИГРАТЬ") { startGame() }, LinearLayout.LayoutParams(dp(300), dp(54)))
        root.addView(actionButton("СТАТИСТИКА") { showStatistics() }, LinearLayout.LayoutParams(dp(300), dp(52)))
        root.addView(label("Белые шашки • деревянная доска • игра офлайн", 13f, 0xFFC9AE8B.toInt()))
        setContentView(root)
    }

    private fun startGame() {
        gameSessionId++
        game.reset()
        selected = -1
        matchRecorded = false
        showGame()
        refreshBoard()
    }

    private fun showGame() {
        root = makeRoot()
        val top = LinearLayout(this).apply { gravity = Gravity.CENTER_VERTICAL }
        top.addView(actionButton("← НАЗАД") { confirmExit() }, LinearLayout.LayoutParams(dp(126), dp(44)))
        val status = label(game.lastMessage, 14f)
        status.tag = "gameStatus"
        top.addView(status, LinearLayout.LayoutParams(0, dp(44), 1f))
        top.addView(actionButton("НОВАЯ ПАРТИЯ") {
            AlertDialog.Builder(this).setTitle("Начать заново?")
                .setMessage("Текущая партия будет засчитана как поражение.")
                .setNegativeButton("Отмена", null)
                .setPositiveButton("Начать") { _, _ -> recordLoss(); startGame() }.show()
        }, LinearLayout.LayoutParams(dp(146), dp(44)))
        root.addView(top, LinearLayout.LayoutParams(-1, dp(46)))
        val hint = label("Первый бросок определяет, кто начинает. Кубики — в центре доски.", 12f, 0xFFE0C49B.toInt())
        hint.tag = "gameHint"
        root.addView(hint, LinearLayout.LayoutParams(-1, dp(28)))
        val board = BoardView()
        board.tag = "board"
        root.addView(board, LinearLayout.LayoutParams(-1, 0, 1f))
        setContentView(root)
    }

    private fun refreshBoard() {
        root.findViewWithTag<View>("board")?.invalidate()
        root.findViewWithTag<TextView>("gameStatus")?.text =
            game.lastMessage + if (game.dice.isNotEmpty()) "   •   " + game.lastRolledDice.joinToString("  ") else ""
        root.findViewWithTag<TextView>("gameHint")?.text = when {
            game.gameOver -> game.lastMessage
            !game.whiteTurn -> "Ход бота…"
            game.awaitingOpeningRoll -> "Нажмите на кубики в центре доски — первый бросок определит очередность"
            game.dice.isEmpty() -> "Кубики бросаются автоматически"
            selected >= 0 -> "Нажмите на подсвеченную лунку для хода"
            else -> "Ваш ход: выберите белую шашку"
        }
    }

    private fun playDice() { toneGenerator?.startTone(ToneGenerator.TONE_PROP_BEEP, 180) }
    private fun playMove() { toneGenerator?.startTone(ToneGenerator.TONE_PROP_ACK, 90) }

    private fun rollForPlayer() {
        if (!game.whiteTurn || game.gameOver || game.dice.isNotEmpty()) return
        if (game.awaitingOpeningRoll) game.openingRoll() else return
        playDice()
        (root.findViewWithTag<View>("board") as? BoardView)?.startDiceRoll()
        refreshBoard()
        if (!game.whiteTurn && !game.gameOver) runBotTurn()
    }

    private fun runBotTurn(session: Int = gameSessionId) {
        if (session != gameSessionId || game.gameOver || game.whiteTurn) return
        val hadOpeningDice = game.dice.isNotEmpty()
        val ready = game.prepareBotTurn()
        if (!hadOpeningDice && game.lastRolledDice.isNotEmpty()) {
            playDice()
            (root.findViewWithTag<View>("board") as? BoardView)?.startDiceRoll()
        }
        if (!ready) {
            refreshBoard()
            if (session == gameSessionId && !game.gameOver && game.whiteTurn && game.dice.isEmpty()) {
                root.findViewWithTag<View>("board")?.postDelayed({ startPlayerTurn(session) }, 980)
            }
            return
        }
        refreshBoard()
        root.findViewWithTag<View>("board")?.postDelayed({ runBotStep(session) }, 980)
    }

    /** Бот делает по одной шашечной операции: ход виден, доска перерисовывается между ходами. */
    private fun runBotStep(session: Int) {
        if (session != gameSessionId || game.gameOver || game.whiteTurn) return
        val move = game.botStep()
        if (move != null) {
            playMove()
            (root.findViewWithTag<View>("board") as? BoardView)
                ?.animateMove(move, Side.BLACK)
        }
        finishIfNeeded()
        refreshBoard()
        if (!game.gameOver && !game.whiteTurn && game.dice.isNotEmpty()) {
            root.findViewWithTag<View>("board")?.postDelayed({ runBotStep(session) }, 520)
        } else if (session == gameSessionId && !game.gameOver && game.whiteTurn && game.dice.isEmpty()) {
            root.findViewWithTag<View>("board")?.postDelayed({ startPlayerTurn(session) }, 420)
        }
    }

    /** Автоматический бросок перед каждым ходом белых, кроме первого броска партии. */
    private fun startPlayerTurn(session: Int = gameSessionId) {
        if (session != gameSessionId || game.gameOver || !game.whiteTurn || game.dice.isNotEmpty()) return
        game.roll()
        playDice()
        (root.findViewWithTag<View>("board") as? BoardView)?.startDiceRoll()
        refreshBoard()
        if (!game.gameOver && !game.whiteTurn) {
            root.findViewWithTag<View>("board")?.postDelayed({ runBotTurn(session) }, 980)
        }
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
        gameSessionId++
        toneGenerator?.release()
        toneGenerator = null
        super.onDestroy()
    }

    inner class BoardView : View(this) {
        private val p = Paint(Paint.ANTI_ALIAS_FLAG)
        private var diceRotation = 0f
        private var diceScale = 1f
        private var diceFlipScaleX = 1f
        private var diceAnimationValues = emptyList<Int>()
        private var isDiceAnimating = false
        private var diceAnimator: ValueAnimator? = null
        private var moveAnimator: ValueAnimator? = null
        private var movingFrom: PointF? = null
        private var movingTo: PointF? = null
        private var movingSide = Side.WHITE
        private var movingProgress = 0f
        private var pointWidth = 0f
        private var leftStart = 0f
        private var rightStart = 0f
        private var topEdge = 0f
        private var bottomEdge = 0f
        private var middle = 0f
        private var barWidth = 0f
        private var legalTargets = emptySet<Int>()

        init {
            setLayerType(View.LAYER_TYPE_SOFTWARE, null)
        }

        fun startDiceRoll() {
            diceAnimator?.cancel()
            diceAnimationValues = game.lastRolledDice.take(2).ifEmpty { game.dice.take(2) }
            if (diceAnimationValues.isEmpty()) return
            isDiceAnimating = true
            diceAnimator = ValueAnimator.ofFloat(0f, 1f).apply {
                duration = 920L
                interpolator = DecelerateInterpolator()
                addUpdateListener { animator ->
                    val t = animator.animatedValue as Float
                    diceRotation = 1080f * (1f - t)
                    diceScale = 0.82f + 0.18f * t + (1f - t) * 0.10f
                    diceFlipScaleX = 0.18f + 0.82f * abs(cos(t * PI * 6.0)).toFloat()
                    if (t >= 1f) {
                        isDiceAnimating = false
                        diceRotation = 0f
                        diceScale = 1f
                        diceFlipScaleX = 1f
                    }
                    invalidate()
                }
                start()
            }
        }

        fun animateMove(move: Move, side: Side) {
            moveAnimator?.cancel()
            movingFrom = pointCenter(move.from, kotlin.math.abs(game.points[move.from]) + 1)
            movingTo = if (move.to == -1) PointF(width / 2f, middle)
                else pointCenter(move.to, kotlin.math.abs(game.points[move.to]))
            movingSide = side
            movingProgress = 0f
            moveAnimator = ValueAnimator.ofFloat(0f, 1f).apply {
                duration = 360L
                interpolator = DecelerateInterpolator()
                addUpdateListener {
                    movingProgress = it.animatedValue as Float
                    invalidate()
                }
                addListener(object : android.animation.AnimatorListenerAdapter() {
                    override fun onAnimationEnd(animation: android.animation.Animator) {
                        movingFrom = null
                        movingTo = null
                        movingProgress = 0f
                        invalidate()
                    }
                })
                start()
            }
        }

        private fun pointCenter(index: Int, stackCount: Int): PointF {
            val upper = index in 0..11
            val col = if (upper) 11 - index else index - 12
            val x = if (col < 6) leftStart + (col + 0.5f) * pointWidth
                else rightStart + (col - 6 + 0.5f) * pointWidth
            val radius = min(pointWidth * 0.39f, height * 0.075f).coerceAtLeast(7f)
            val step = min(radius * 1.5f, (middle - topEdge - 22f) / 5.2f)
            val visibleLevel = (stackCount - 1).coerceIn(0, 4)
            val y = if (upper) topEdge + radius + visibleLevel * step
                else bottomEdge - radius - visibleLevel * step
            return PointF(x, y)
        }

        override fun onDetachedFromWindow() {
            diceAnimator?.cancel()
            moveAnimator?.cancel()
            super.onDetachedFromWindow()
        }

        override fun onDraw(canvas: Canvas) {
            super.onDraw(canvas)
            val w = width.toFloat()
            val h = height.toFloat()
            canvas.drawColor(0xFF23140E.toInt())
            val outer = RectF(dp(12).toFloat(), dp(10).toFloat(), w - dp(12), h - dp(10))
            p.shader = LinearGradient(outer.left, outer.top, outer.right, outer.bottom, 0xFFE0B879.toInt(), 0xFF70401F.toInt(), Shader.TileMode.CLAMP)
            p.setShadowLayer(dp(12).toFloat(), 0f, dp(6).toFloat(), 0xCC000000.toInt())
            canvas.drawRoundRect(outer, dp(18).toFloat(), dp(18).toFloat(), p)
            p.clearShadowLayer()
            p.shader = null
            p.color = 0x66F7D69A
            val inner = RectF(dp(24).toFloat(), dp(22).toFloat(), w - dp(24), h - dp(22))
            p.shader = LinearGradient(inner.left, inner.top, inner.right, inner.bottom, 0xFF81502F.toInt(), 0xFF3B2115.toInt(), Shader.TileMode.CLAMP)
            canvas.drawRoundRect(inner, dp(9).toFloat(), dp(9).toFloat(), p)
            p.shader = null
            // Многослойная лакированная древесина и тонкие волокна.
            p.style = Paint.Style.STROKE
            p.strokeWidth = dp(2).toFloat()
            p.color = 0xFFFFDFA5.toInt()
            canvas.drawRoundRect(outer, dp(18).toFloat(), dp(18).toFloat(), p)
            p.strokeWidth = dp(3).toFloat()
            p.color = 0xFF3B2114.toInt()
            canvas.drawRoundRect(RectF(dp(17).toFloat(), dp(15).toFloat(), w - dp(17), h - dp(15)), dp(14).toFloat(), dp(14).toFloat(), p)
            p.style = Paint.Style.FILL
            drawWoodGrain(canvas, inner)
            p.color = 0x5530140B
            canvas.drawRoundRect(RectF(inner.left + 3f, inner.top + 3f, inner.right - 3f, inner.bottom - 3f), 7f, 7f, p)
            barWidth = max(dp(48).toFloat(), w * 0.075f)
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
                drawPoint(canvas, x, topEdge, middle - dp(15), col, topIndex, true)
                drawPoint(canvas, x, middle + dp(15), bottomEdge, col, bottomIndex, false)
                drawStack(canvas, topIndex, x + pointWidth / 2f, topEdge, true)
                drawStack(canvas, bottomIndex, x + pointWidth / 2f, bottomEdge, false)
            }
            p.shader = LinearGradient(inner.centerX() - barWidth / 2f, middle,
                inner.centerX() + barWidth / 2f, middle, 0xFF56321F.toInt(), 0xFF21120C.toInt(), Shader.TileMode.CLAMP)
            canvas.drawRect(inner.centerX() - barWidth / 2f, inner.top, inner.centerX() + barWidth / 2f, inner.bottom, p)
            p.shader = null
            p.style = Paint.Style.STROKE
            p.strokeWidth = 1.5f
            p.color = 0xFFB17C4A.toInt()
            canvas.drawRect(inner.centerX() - barWidth / 2f, inner.top, inner.centerX() + barWidth / 2f, inner.bottom, p)
            p.style = Paint.Style.FILL
            drawDice(canvas, inner.centerX(), middle)
            drawMovingChecker(canvas)
            p.color = 0xFFE8C99A.toInt()
            p.textSize = 12f * resources.displayMetrics.density
            p.typeface = Typeface.create("serif", Typeface.BOLD)
            canvas.drawText("БЕЛЫЕ", inner.left + dp(12), inner.top + dp(20), p)
            canvas.drawText("ЧЁРНЫЕ", inner.left + dp(12), inner.bottom - dp(8), p)
        }

        private fun drawWoodGrain(c: Canvas, area: RectF) {
            val grainCount = 34
            for (i in 0 until grainCount) {
                val y = area.top + 5f + i * (area.height() - 10f) / grainCount
                val path = Path().apply {
                    moveTo(area.left + 5f, y)
                    for (step in 1..12) {
                        val x = area.left + 5f + (area.width() - 10f) * step / 12f
                        val wave = (sin((step * 0.72 + i * 0.31)) * (1.2f + (i % 4) * 0.45f)).toFloat()
                        lineTo(x, y + wave)
                    }
                }
                p.color = if (i % 4 == 0) 0x287A4828 else 0x185A321D
                p.strokeWidth = if (i % 5 == 0) 1.6f else 0.8f
                p.style = Paint.Style.STROKE
                c.drawPath(path, p)
            }
            p.style = Paint.Style.FILL
        }

        private fun drawMovingChecker(c: Canvas) {
            val from = movingFrom ?: return
            val to = movingTo ?: return
            val t = movingProgress
            val x = from.x + (to.x - from.x) * t
            val baseY = from.y + (to.y - from.y) * t
            val y = baseY - sin(t * PI).toFloat() * height * 0.075f
            val radius = min(pointWidth * 0.39f, height * 0.075f).coerceAtLeast(7f)
            val light = movingSide == Side.WHITE
            p.setShadowLayer(9f, 2f, 6f, 0xCC000000.toInt())
            p.color = if (light) 0xFFFFFFFF.toInt() else 0xFF6A6055.toInt()
            c.drawCircle(x, y, radius, p)
            p.clearShadowLayer()
            p.shader = LinearGradient(x - radius, y - radius, x + radius, y + radius,
                if (light) 0xFFFFFFFF.toInt() else 0xFF68615A.toInt(),
                if (light) 0xFFD8C5A5.toInt() else 0xFF080706.toInt(), Shader.TileMode.CLAMP)
            c.drawCircle(x, y, radius - 1f, p)
            p.shader = null
            p.color = if (light) 0xFFB38D5B.toInt() else 0xFF8A765F.toInt()
            p.style = Paint.Style.STROKE
            p.strokeWidth = 2f
            c.drawCircle(x, y, radius - 1f, p)
            p.style = Paint.Style.FILL
        }

        private fun drawPoint(c: Canvas, x: Float, y1: Float, y2: Float, col: Int, index: Int, upper: Boolean) {
            // Верхний ряд смотрит вершинами к центру вниз, нижний — к центру вверх.
            val path = Path()
            if (upper) {
                path.moveTo(x + 2f, y1)
                path.lineTo(x + pointWidth - 2f, y1)
                path.lineTo(x + pointWidth / 2f, y2)
            } else {
                path.moveTo(x + 2f, y2)
                path.lineTo(x + pointWidth - 2f, y2)
                path.lineTo(x + pointWidth / 2f, y1)
            }
            path.close()

            p.setShadowLayer(4f, 1f, 2f, 0x99000000.toInt())
            p.color = 0xFF28170F.toInt()
            c.drawPath(path, p)
            p.clearShadowLayer()
            p.shader = LinearGradient(x, min(y1, y2), x + pointWidth, max(y1, y2),
                if (col % 2 == 0) 0xFFB96845.toInt() else 0xFFFFE2AE.toInt(),
                if (col % 2 == 0) 0xFF71301F.toInt() else 0xFFC9A36E.toInt(),
                Shader.TileMode.CLAMP)
            p.style = Paint.Style.FILL
            c.drawPath(path, p)
            p.shader = null
            p.style = Paint.Style.STROKE
            p.strokeWidth = 1f
            p.color = 0x557A4A2D
            c.drawPath(path, p)
            p.style = Paint.Style.FILL

            if (index == selected || index in legalTargets) {
                p.color = if (index == selected) 0x8879DDB0.toInt() else 0x99F6D65F.toInt()
                c.drawPath(path, p)
                p.color = if (index == selected) 0xFFE4FFE9.toInt() else 0xFFFFF0B0.toInt()
                p.style = Paint.Style.STROKE
                p.strokeWidth = 2.5f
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
                val light = game.points[index] > 0
                // Мягкая тень и несколько слоёв создают вид толстой полированной фишки.
                p.setShadowLayer(5f, 2f, 4f, 0x99000000.toInt())
                p.color = if (light) 0xFFB9A17D.toInt() else 0xFF080706.toInt()
                c.drawCircle(cx, cy + 2.5f, radius, p)
                p.clearShadowLayer()
                p.shader = LinearGradient(cx - radius, cy - radius, cx + radius, cy + radius,
                    if (light) 0xFFFFFFFF.toInt() else 0xFF5A5148.toInt(),
                    if (light) 0xFFD8C5A5.toInt() else 0xFF100F0E.toInt(), Shader.TileMode.CLAMP)
                c.drawCircle(cx, cy, radius - 1f, p)
                p.shader = null
                p.color = if (light) 0xFFB38D5B.toInt() else 0xFF8A765F.toInt()
                p.style = Paint.Style.STROKE
                p.strokeWidth = max(1.5f, radius * 0.07f)
                c.drawCircle(cx, cy, radius - 1f, p)
                p.style = Paint.Style.FILL
                p.color = if (light) 0x66FFFFFF else 0x668F8375
                c.drawArc(RectF(cx - radius * 0.72f, cy - radius * 0.72f, cx + radius * 0.72f, cy + radius * 0.72f),
                    205f, 125f, false, p.apply { style = Paint.Style.STROKE; strokeWidth = max(1f, radius * 0.08f) })
                p.style = Paint.Style.FILL
                if (i == 4 && count > 5) {
                    p.color = if (game.points[index] > 0) Color.BLACK else Color.WHITE
                    p.textSize = 12f * resources.displayMetrics.density
                    c.drawText(count.toString(), cx - 5f, cy + 4f, p)
                }
            }
        }

        private fun drawDice(c: Canvas, cx: Float, cy: Float) {
            val size = min(width * 0.068f, height * 0.14f).coerceAtLeast(dp(38).toFloat())
            val visibleDice = if (isDiceAnimating) diceAnimationValues
                else if (game.dice.isNotEmpty()) game.lastRolledDice.take(2) else emptyList()
            val shown = if (visibleDice.isEmpty()) listOf(0, 0) else visibleDice.take(2)
            val gap = size * 0.20f
            for (i in shown.indices) {
                val y = cy + (i - 0.5f) * (size + gap)
                c.save()
                c.translate(cx, y)
                c.rotate(diceRotation * (if (i == 0) 1f else -1f))
                c.scale(diceScale * diceFlipScaleX, diceScale)
                val rect = RectF(-size / 2f, -size / 2f, size / 2f, size / 2f)

                // Нижний тёмный кант имитирует толщину кубика, верхняя грань — полированный пластик.
                p.color = 0xFF8F806A.toInt()
                c.drawRoundRect(RectF(rect.left + 2f, rect.top + 5f, rect.right + 2f, rect.bottom + 5f),
                    size * 0.19f, size * 0.19f, p)
                p.setShadowLayer(9f, 3f, 6f, 0xCC000000.toInt())
                p.shader = LinearGradient(-size / 2f, -size / 2f, size / 2f, size / 2f,
                    0xFFFFFFFF.toInt(), 0xFFD8D0C2.toInt(), Shader.TileMode.CLAMP)
                c.drawRoundRect(rect, size * 0.19f, size * 0.19f, p)
                p.clearShadowLayer()
                p.shader = null
                p.color = 0xFFB8A88F.toInt()
                p.style = Paint.Style.STROKE
                p.strokeWidth = 1.8f
                c.drawRoundRect(rect, size * 0.19f, size * 0.19f, p)
                p.color = 0xAAFFFFFF.toInt()
                p.strokeWidth = max(1f, size * 0.025f)
                c.drawLine(-size * 0.28f, -size * 0.36f, size * 0.20f, -size * 0.36f, p)
                p.style = Paint.Style.FILL

                if (shown[i] == 0) {
                    p.color = 0xFF6D5139.toInt()
                    c.drawCircle(0f, 0f, size * 0.075f, p)
                } else {
                    val d = size * 0.23f
                    val positions = when (shown[i]) {
                        1 -> listOf(0f to 0f)
                        2 -> listOf(-d to -d, d to d)
                        3 -> listOf(-d to -d, 0f to 0f, d to d)
                        4 -> listOf(-d to -d, d to -d, -d to d, d to d)
                        5 -> listOf(-d to -d, d to -d, 0f to 0f, -d to d, d to d)
                        else -> listOf(-d to -d, d to -d, -d to 0f, d to 0f, -d to d, d to d)
                    }
                    p.color = 0xFF4A3020.toInt()
                    for ((px, py) in positions) {
                        c.drawCircle(px, py, size * 0.065f, p)
                    }
                }
                c.restore()
            }

        }
        override fun onTouchEvent(event: MotionEvent): Boolean {
            if (event.action != MotionEvent.ACTION_UP || game.gameOver || !game.whiteTurn) return true
            if (isDiceAnimating || movingFrom != null) return true
            if (game.dice.isEmpty()) {
                if (game.awaitingOpeningRoll) rollForPlayer()
                return true
            }
            // В длинных нардах вынос выполняется нажатием на центральную зону кубиков.
            if (selected >= 0 && -1 in legalTargets &&
                kotlin.math.abs(event.x - width / 2f) < barWidth &&
                kotlin.math.abs(event.y - height / 2f) < height * 0.18f) {
                val move = game.legalMoves().firstOrNull { it.from == selected && it.to == -1 }
                if (move != null && game.move(selected, -1)) {
                    (this@MainActivity.root.findViewWithTag<View>("board") as? BoardView)
                        ?.animateMove(move, Side.WHITE)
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
                    animateMove(move, Side.WHITE)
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
