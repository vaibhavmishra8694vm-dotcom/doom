package com.example.doom

import android.app.Activity
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.Intent
import android.graphics.Color
import android.graphics.Typeface
import android.os.Build
import android.util.Log
import android.widget.ScrollView
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AlertDialog
import java.io.File
import java.io.PrintWriter
import java.io.StringWriter
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.TimeZone

/**
 * Persists the last uncaught Kotlin exception or caught Rust panic to app storage
 * (`filesDir/last_crash.txt`) with no automatic upload. On next launch, offers Copy & Share.
 */
object CrashReporter {
    private const val TAG = "DOOM-CRASH"
    private const val CRASH_FILE = "last_crash.txt"

    @Volatile
    private var installed = false

    private fun crashFile(context: Context): File =
        File(context.applicationContext.filesDir, CRASH_FILE)

    @Synchronized
    fun install(context: Context) {
        if (installed) return
        installed = true
        val appCtx = context.applicationContext
        val previous = Thread.getDefaultUncaughtExceptionHandler()
        Thread.setDefaultUncaughtExceptionHandler { thread, throwable ->
            try {
                val sw = StringWriter()
                throwable.printStackTrace(PrintWriter(sw))
                saveCrashReport(
                    context = appCtx,
                    source = "Kotlin Uncaught Exception",
                    threadName = thread.name,
                    detail = "${throwable.javaClass.name}: ${throwable.message ?: "(no message)"}",
                    stackTrace = sw.toString()
                )
                Log.e(TAG, "Saved uncaught exception report from thread ${thread.name}", throwable)
            } catch (writeErr: Throwable) {
                Log.e(TAG, "Failed to persist crash report", writeErr)
            } finally {
                // Always hand control back to Android's normal crash handling
                previous?.uncaughtException(thread, throwable)
            }
        }
    }

    fun saveCrashReport(
        context: Context,
        source: String,
        threadName: String,
        detail: String,
        stackTrace: String = ""
    ) {
        val sdf = SimpleDateFormat("yyyy-MM-dd'T'HH:mm:ss'Z'", Locale.US).apply {
            timeZone = TimeZone.getTimeZone("UTC")
        }
        val timestamp = sdf.format(Date())
        val buildKind = if (BuildConfig.DEBUG) "DEBUG" else "RELEASE"
        val report = buildString {
            appendLine("=== DOOM CRASH REPORT ===")
            appendLine("Time (UTC): $timestamp")
            appendLine("App Version: ${BuildConfig.VERSION_NAME} (${BuildConfig.VERSION_CODE}) [$buildKind]")
            appendLine("Device: ${Build.MANUFACTURER} ${Build.MODEL}")
            appendLine("Android: ${Build.VERSION.RELEASE} (API ${Build.VERSION.SDK_INT})")
            appendLine("Thread: $threadName")
            appendLine("Source: $source")
            appendLine("Summary: $detail")
            if (stackTrace.isNotBlank()) {
                appendLine()
                appendLine("Stack trace:")
                appendLine(stackTrace.trimEnd())
            }
        }
        try {
            val file = crashFile(context)
            file.writeText(report, Charsets.UTF_8)
        } catch (e: Exception) {
            Log.e(TAG, "Unable to write $CRASH_FILE", e)
        }
    }

    fun readPendingCrash(context: Context): String? {
        val file = crashFile(context)
        if (!file.isFile || file.length() == 0L) return null
        return try {
            file.readText(Charsets.UTF_8).takeIf { it.isNotBlank() }
        } catch (e: Exception) {
            Log.e(TAG, "Unable to read $CRASH_FILE", e)
            null
        }
    }

    fun clearPendingCrash(context: Context) {
        try {
            crashFile(context).delete()
        } catch (_: Exception) {
        }
    }

    fun showReportDialog(activity: Activity, report: String, title: String = "Previous Crash Report") {
        val pad = (16 * activity.resources.displayMetrics.density).toInt()
        val textView = TextView(activity).apply {
            text = report
            typeface = Typeface.MONOSPACE
            textSize = 11f
            setTextColor(Color.WHITE)
            setBackgroundColor(Color.rgb(22, 22, 26))
            setPadding(pad, pad, pad, pad)
            setTextIsSelectable(true)
        }
        val scroll = ScrollView(activity).apply {
            addView(textView)
        }

        val dialog = AlertDialog.Builder(activity)
            .setTitle(title)
            .setView(scroll)
            .setPositiveButton("Dismiss") { _, _ ->
                clearPendingCrash(activity)
            }
            .setNeutralButton("Copy", null)
            .setNegativeButton("Share", null)
            .setCancelable(false)
            .create()

        dialog.setOnShowListener {
            dialog.getButton(AlertDialog.BUTTON_NEUTRAL).setOnClickListener {
                val cm = activity.getSystemService(Context.CLIPBOARD_SERVICE) as? ClipboardManager
                cm?.setPrimaryClip(ClipData.newPlainText("DOOM Crash Report", report))
                Toast.makeText(activity, "Crash report copied", Toast.LENGTH_SHORT).show()
            }
            dialog.getButton(AlertDialog.BUTTON_NEGATIVE).setOnClickListener {
                val shareIntent = Intent(Intent.ACTION_SEND).apply {
                    type = "text/plain"
                    putExtra(Intent.EXTRA_SUBJECT, "DOOM Crash Report v${BuildConfig.VERSION_NAME}")
                    putExtra(Intent.EXTRA_TEXT, report)
                }
                activity.startActivity(Intent.createChooser(shareIntent, "Share crash report"))
            }
        }
        if (!activity.isFinishing && !activity.isDestroyed) {
            dialog.show()
        }
    }
}
