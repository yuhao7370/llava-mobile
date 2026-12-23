package dev.llava.localchat.qa

import java.io.File
import java.io.FileOutputStream
import java.io.InputStream
import java.security.MessageDigest

data class ModelFile(val path: String, val bytes: Long, val sha256: String)

/** Filesystem transaction shared by the Android importer and host JVM tests. */
object ModelStore {
    fun install(parent: File, id: String, fingerprint: String, records: List<ModelFile>,
                open: (String) -> InputStream, checkpoint: () -> Unit, progress: (Long, Long) -> Unit) {
        require(id.matches(Regex("[a-zA-Z0-9.-]+")) && id != "." && id != "..")
        require(fingerprint.matches(Regex("[a-f0-9]{64}")))
        require(records.isNotEmpty() && records.map { it.path }.toSet().size == records.size)
        for (record in records) {
            require(record.bytes > 0 && record.sha256.matches(Regex("[a-f0-9]{64}")))
            require(record.path.split('/').all { it.isNotEmpty() && it != "." && it != ".." && !it.contains(':') && !it.contains('\\') })
        }
        parent.mkdirs()
        val destination = File(parent, id); val stage = File(parent, "$id.partial"); val backup = File(parent, "$id.previous")
        // Recover a process death between the two directory renames.
        if (!destination.exists() && backup.exists()) check(backup.renameTo(destination)) { "无法恢复已有模型" }
        if (backup.exists()) check(backup.deleteRecursively()) { "无法清理旧模型" }
        if (stage.exists()) check(stage.deleteRecursively()) { "无法清理未完成的导入" }
        val total = records.fold(0L) { sum, file -> Math.addExact(sum, file.bytes) }
        check(parent.usableSpace >= total + 512L * 1024 * 1024) { "存储空间不足，导入需要约 7.5 GiB 可用空间" }
        check(stage.mkdirs()) { "无法创建模型目录" }
        try {
            val buffer = ByteArray(1024 * 1024); var completed = 0L
            for (record in records) {
                checkpoint()
                val target = File(stage, record.path); target.parentFile!!.mkdirs()
                val digest = MessageDigest.getInstance("SHA-256"); var size = 0L
                open(record.path).use { input -> FileOutputStream(target).use { output ->
                    while (true) {
                        checkpoint()
                        val read = input.read(buffer)
                        if (read < 0) break
                        size += read
                        check(size <= record.bytes) { "模型大小不匹配：${record.path}" }
                        output.write(buffer, 0, read); digest.update(buffer, 0, read)
                        completed += read; progress(completed, total)
                    }
                    output.fd.sync()
                } }
                val hash = digest.digest().joinToString("") { "%02x".format(it.toInt() and 0xff) }
                check(size == record.bytes && hash == record.sha256) { "模型校验失败：${record.path}，请重新复制原始文件" }
            }
            checkpoint()
            FileOutputStream(File(stage, "installed.json")).use { output ->
                output.write("{\"fingerprint\":\"$fingerprint\",\"verifiedAt\":${System.currentTimeMillis()}}".toByteArray())
                output.fd.sync()
            }
            if (destination.exists()) check(destination.renameTo(backup)) { "无法替换已有模型" }
            if (!stage.renameTo(destination)) {
                if (backup.exists()) backup.renameTo(destination)
                throw IllegalStateException("无法完成模型安装")
            }
            if (backup.exists()) backup.deleteRecursively()
            progress(total, total)
        } finally { if (stage.exists()) stage.deleteRecursively() }
    }
}
