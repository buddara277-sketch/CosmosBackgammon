package ru.cosmosa27.backgammon

import android.app.Activity
import android.os.Bundle
import android.graphics.*
import android.view.*
import android.widget.*
import android.media.ToneGenerator
import android.media.AudioManager

class MainActivity : Activity() {
    private val game=GameEngine()
    private lateinit var board:BoardView
    private lateinit var status:TextView
    private lateinit var stats:TextView
    private val tone by lazy { ToneGenerator(AudioManager.STREAM_MUSIC,65) }
    private var wins=0
    private var losses=0
    private var recorded=false

    override fun onCreate(savedInstanceState:Bundle?) {
        super.onCreate(savedInstanceState)
        val prefs=getSharedPreferences("history",MODE_PRIVATE)
        wins=prefs.getInt("wins",0);losses=prefs.getInt("losses",0)
        val root=LinearLayout(this).apply { orientation=LinearLayout.VERTICAL;setPadding(14,12,14,10);setBackgroundColor(Color.rgb(36,23,15)) }
        val title=TextView(this).apply { text="COSMOS  •  ДЛИННЫЕ НАРДЫ";textSize=21f;setTextColor(0xFFEFD3A4.toInt());gravity=Gravity.CENTER;setPadding(4,8,4,12);typeface=Typeface.SERIF }
        status=TextView(this).apply { text=game.lastMessage;textSize=16f;gravity=Gravity.CENTER;setTextColor(Color.WHITE);setPadding(4,8,4,8) }
        board=BoardView()
        val levelRow=LinearLayout(this).apply { gravity=Gravity.CENTER }
        levelRow.addView(TextView(this).apply { text="Сложность бота";setTextColor(0xFFEED8B4.toInt()) })
        val levels=Spinner(this).apply {
            adapter=ArrayAdapter(this@MainActivity,android.R.layout.simple_spinner_dropdown_item,listOf("1 • Новичок","2 • Лёгкий","3 • Средний","4 • Сильный","5 • Мастер"))
            setSelection(2)
            onItemSelectedListener=object:AdapterView.OnItemSelectedListener {
                override fun onNothingSelected(parent:AdapterView<*>?) {}
                override fun onItemSelected(parent:AdapterView<*>?,view:View?,position:Int,id:Long) { game.difficulty=position+1 }
            }
        }
        levelRow.addView(levels)
        val buttons=LinearLayout(this).apply { gravity=Gravity.CENTER }
        fun addButton(label:String,action:()->Unit) {
            buttons.addView(Button(this).apply { text=label;setOnClickListener { action() } },LinearLayout.LayoutParams(0,52,1f))
        }
        addButton("🎲 Бросить") { rollDice() }
        addButton("↻ Новая игра") { game.reset();recorded=false;board.invalidate();refresh() }
        addButton("История") { showHistory() }
        stats=TextView(this).apply { gravity=Gravity.CENTER;setTextColor(0xFFEED8B4.toInt());textSize=13f }
        root.addView(title);root.addView(status);root.addView(board,LinearLayout.LayoutParams(-1,0,1f));root.addView(levelRow);root.addView(buttons);root.addView(stats)
        setContentView(root);refresh()
    }
    private fun rollDice() {
        if(!game.whiteTurn || game.gameOver || game.dice.isNotEmpty()) return
        game.roll();tone.startTone(ToneGenerator.TONE_PROP_BEEP,180)
        board.invalidate();refresh()
        if(!game.whiteTurn && !game.gameOver) board.postDelayed({game.botTurn();finishIfNeeded();board.invalidate();refresh()},650)
    }
    private fun finishIfNeeded() {
        if(game.gameOver && !recorded) {
            recorded=true
            if(game.lastMessage.startsWith("Победа")) wins++ else losses++
            getSharedPreferences("history",MODE_PRIVATE).edit().putInt("wins",wins).putInt("losses",losses).apply()
            tone.startTone(ToneGenerator.TONE_PROP_ACK,450)
        }
    }
    private fun refresh() {
        status.text=game.lastMessage+(if(game.dice.isNotEmpty()) "   🎲 "+game.dice.joinToString(" · ") else "")
        stats.text="Победы: $wins    Поражения: $losses    Побед: "+if(wins+losses==0) "—" else "${wins*100/(wins+losses)}%"
    }
    private fun showHistory() {
        val rate=if(wins+losses==0) "—" else "${wins*100/(wins+losses)}%"
        android.app.AlertDialog.Builder(this).setTitle("История партий")
            .setMessage("Побед: $wins\nПоражений: $losses\nВсего: ${wins+losses}\nПроцент побед: $rate")
            .setPositiveButton("Закрыть",null).show()
    }

    inner class BoardView:View(this) {
        private val paint=Paint(3)
        private var selected=-1
        override fun onDraw(c:Canvas) {
            super.onDraw(c)
            val w=width.toFloat();val h=height.toFloat();val mid=h/2
            c.drawColor(Color.rgb(57,32,20))
            paint.color=Color.rgb(185,129,73);c.drawRoundRect(RectF(5f,5f,w-5,h-5),18f,18f,paint)
            paint.color=Color.rgb(72,40,25);c.drawRoundRect(RectF(17f,17f,w-17,h-17),9f,9f,paint)
            val cw=(w-48f)/12f
            for(i in 0..11) {
                val x=24f+i*cw
                val path=Path()
                path.moveTo(x,24f);path.lineTo(x+cw-2,24f);path.lineTo(x+(cw-2)/2,mid-35);path.close()
                paint.color=if(i%2==0) Color.rgb(112,53,34) else Color.rgb(231,197,143);c.drawPath(path,paint)
                val lower=Path();lower.moveTo(x, h-24);lower.lineTo(x+cw-2,h-24);lower.lineTo(x+(cw-2)/2,mid+35);lower.close()
                paint.color=if(i%2==0) Color.rgb(231,197,143) else Color.rgb(112,53,34);c.drawPath(lower,paint)
                drawCheckers(c,11-i,x,mid-42,true,cw)
                drawCheckers(c,12+i,x,mid+42,false,cw)
            }
            paint.color=0xFFE7C28A.toInt();paint.textSize=16f;paint.typeface=Typeface.DEFAULT_BOLD
            c.drawText("COSMOS",w/2-34,mid+5,paint)
            if(game.dice.isNotEmpty()) { paint.color=Color.WHITE;paint.textSize=17f;c.drawText(game.dice.joinToString("  •  "),w/2-25,mid+27,paint) }
        }
        private fun drawCheckers(c:Canvas,index:Int,x:Float,edge:Float,top:Boolean,cw:Float) {
            val n=kotlin.math.abs(game.points[index]);if(n==0)return
            val r=(cw/2.7f).coerceAtLeast(7f)
            for(k in 0 until minOf(n,7)) {
                val cy=if(top) edge+r+k*r*1.65f else edge-r-k*r*1.65f
                paint.color=if(game.points[index]>0) 0xFFF4E6C9.toInt() else 0xFF211C19.toInt()
                c.drawCircle(x+cw/2,cy,r,paint)
                paint.color=0xFFC69A61.toInt();paint.style=Paint.Style.STROKE;paint.strokeWidth=2f;c.drawCircle(x+cw/2,cy,r,paint);paint.style=Paint.Style.FILL
            }
        }
        override fun onTouchEvent(e:MotionEvent):Boolean {
            if(e.action!=MotionEvent.ACTION_UP || !game.whiteTurn || game.dice.isEmpty()) return true
            val cw=(width-48f)/12f;val col=((e.x-24f)/cw).toInt().coerceIn(0,11)
            val idx=if(e.y<height/2) 11-col else 12+col
            if(selected<0) { if(game.points[idx]>0) selected=idx }
            else {
                if(idx==selected) selected=-1
                else if(game.move(selected,idx)) {
                    tone.startTone(ToneGenerator.TONE_PROP_CLICK,90)
                    selected=-1;finishIfNeeded()
                    if(!game.whiteTurn && !game.gameOver) postDelayed({game.botTurn();finishIfNeeded();invalidate();refresh()},650)
                } else if(game.points[idx]>0) selected=idx
            }
            invalidate();refresh();return true
        }
    }
}
