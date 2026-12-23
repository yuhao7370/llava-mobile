package dev.llava.localchat.qa

import android.app.Activity
import android.content.Intent
import android.net.Uri
import android.provider.DocumentsContract
import androidx.activity.result.ActivityResult
import androidx.appcompat.app.AppCompatActivity
import androidx.lifecycle.Lifecycle
import app.tauri.annotation.ActivityCallback
import app.tauri.annotation.Command
import app.tauri.annotation.InvokeArg
import app.tauri.annotation.TauriPlugin
import app.tauri.plugin.Channel
import app.tauri.plugin.Invoke
import app.tauri.plugin.JSObject
import app.tauri.plugin.Plugin
import org.json.JSONObject
import java.io.File
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

@InvokeArg
class ModelArgs { lateinit var events: Channel; var catalogId: String = "" }

/** SAF grants access to one user-selected folder; no broad storage permission.
 * Only the APK's pinned file list is accepted, never paths from the import.
 */
@TauriPlugin
class ModelPlugin(private val activity: Activity) : Plugin(activity) {
    private val worker = Executors.newSingleThreadExecutor()
    private val cancelled = AtomicBoolean(false)
    private val importing = AtomicBoolean(false)
    @Volatile private var picking = false
    private var lifecycle: Channel? = null
    private val cancelFile get() = File(activity.filesDir, "model-import/cancel")

    @Command fun watch(invoke: Invoke) {
        lifecycle = invoke.parseArgs(ModelArgs::class.java).events
        val visible = (activity as AppCompatActivity).lifecycle.currentState.isAtLeast(Lifecycle.State.STARTED)
        lifecycle?.send(JSObject().put("stopped", !visible)); invoke.resolve()
    }
    @Command fun cancelImport(invoke: Invoke) { cancelled.set(true); invoke.resolve() }
    @Command fun importModel(invoke: Invoke) {
        if (!importing.compareAndSet(false, true)) { invoke.reject("模型正在导入"); return }
        cancelled.set(false)
        picking = true
        try {
            startActivityForResult(invoke, Intent(Intent.ACTION_OPEN_DOCUMENT_TREE).addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION), "chosen")
        } catch (e: Exception) { picking = false; importing.set(false); invoke.reject("无法打开文件夹选择器") }
    }
    @ActivityCallback fun chosen(invoke: Invoke, result: ActivityResult) {
        picking = false
        val uri = result.data?.data
        if (result.resultCode != Activity.RESULT_OK || uri == null) { importing.set(false); invoke.resolve(JSObject().put("cancelled", true)); return }
        worker.execute {
            android.os.Process.setThreadPriority(android.os.Process.THREAD_PRIORITY_BACKGROUND)
            try { val args = invoke.parseArgs(ModelArgs::class.java); copyModel(uri, args.events, args.catalogId); invoke.resolve() }
            catch (e: Exception) {
                if (e.message == "cancelled") invoke.resolve(JSObject().put("cancelled", true))
                else invoke.reject(e.message ?: "导入失败，请检查文件和剩余空间")
            } finally { importing.set(false) }
        }
    }
    private fun checkpoint() {
        if (cancelled.get() || cancelFile.exists()) throw IllegalStateException("cancelled")
    }
    private fun children(tree: Uri, parent: String): Map<String, String> {
        checkpoint()
        val uri = DocumentsContract.buildChildDocumentsUriUsingTree(tree, parent)
        val result = mutableMapOf<String, String>()
        activity.contentResolver.query(uri, arrayOf(DocumentsContract.Document.COLUMN_DOCUMENT_ID, DocumentsContract.Document.COLUMN_DISPLAY_NAME), null, null, null)?.use { cursor ->
            while (cursor.moveToNext()) {
                val id = cursor.getString(0); val name = cursor.getString(1)
                if (result.put(name, id) != null) throw IllegalStateException("文件夹内存在重名文件")
            }
        } ?: throw IllegalStateException("无法读取模型文件夹")
        return result
    }
    private fun copyModel(tree: Uri, events: Channel, catalogId: String) {
        // A local re-export changes the build ID. Trust only catalogs in this APK.
        val catalog = sequenceOf("mobile-model.json", "mobile-qwen.json")
            .map { asset -> JSONObject(activity.assets.open(asset).bufferedReader().use { it.readText() }) }
            .firstOrNull { it.getString("id") == catalogId }
            ?: throw IllegalArgumentException("未知模型")
        val entries = catalog.getJSONArray("files")
        val records = (0 until entries.length()).map { index ->
            val entry = entries.getJSONObject(index)
            ModelFile(entry.getString("path"), entry.getLong("bytes"), entry.getString("sha256"))
        }
        val rootId = DocumentsContract.getTreeDocumentId(tree)
        val directoryCache = mutableMapOf<String, Map<String, String>>()
        var lastEvent = 0L
        ModelStore.install(File(activity.filesDir, "models"), catalog.getString("id"), catalog.getString("fingerprint"), records,
            open = { path ->
                var document = rootId
                for (segment in path.split('/')) document = directoryCache.getOrPut(document) { children(tree, document) }[segment]
                    ?: throw IllegalStateException("缺少模型文件：$path，请选择模型文件夹本身")
                activity.contentResolver.openInputStream(DocumentsContract.buildDocumentUriUsingTree(tree, document))
                    ?: throw IllegalStateException("无法读取：$path")
            }, checkpoint = { checkpoint() }, progress = { current, total ->
                val now = android.os.SystemClock.elapsedRealtime()
                if (now - lastEvent >= 200 || current == total) {
                    events.send(JSObject().put("current", current).put("total", total)); lastEvent = now
                }
            })
    }
    override fun onStop(activity: AppCompatActivity) {
        if (!picking) { cancelled.set(true); lifecycle?.send(JSObject().put("stopped", true)) }
    }
    override fun onResume(activity: AppCompatActivity) { lifecycle?.send(JSObject().put("stopped", false)) }
    override fun onDestroy(activity: AppCompatActivity) {
        cancelled.set(true); lifecycle?.send(JSObject().put("stopped", true)); worker.shutdown()
    }
}
