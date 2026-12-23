package dev.llava.localchat.qa

import java.io.ByteArrayInputStream
import java.io.File
import java.nio.file.Files
import java.security.MessageDigest
import org.junit.Assert.*
import org.junit.Test

class ModelStoreTest {
    private val bytes = "test-model-weights".toByteArray()
    private val hash = MessageDigest.getInstance("SHA-256").digest(bytes).joinToString("") { "%02x".format(it.toInt() and 0xff) }
    private val records = listOf(ModelFile("text/layer.pte", bytes.size.toLong(), hash))
    private fun fixture(block: (File) -> Unit) {
        val root = Files.createTempDirectory("llava-import-test").toFile()
        try { block(root) } finally { root.deleteRecursively() }
    }
    private fun install(root: File, files: List<ModelFile> = records, payload: ByteArray = bytes, checkpoint: () -> Unit = {}) {
        ModelStore.install(root, "llava-1.5-test", "a".repeat(64), files, { ByteArrayInputStream(payload) }, checkpoint, { _, _ -> })
    }
    @Test fun completePackPublishesAfterVerification() = fixture { root ->
        install(root)
        assertArrayEquals(bytes, File(root, "llava-1.5-test/text/layer.pte").readBytes())
        assertTrue(File(root, "llava-1.5-test/installed.json").isFile)
        assertFalse(File(root, "llava-1.5-test.partial").exists())
    }
    @Test fun corruptReplacementPreservesPreviousModel() = fixture { root ->
        install(root)
        assertThrows(IllegalStateException::class.java) { install(root, payload = ByteArray(bytes.size) { 1 }) }
        assertArrayEquals(bytes, File(root, "llava-1.5-test/text/layer.pte").readBytes())
        assertFalse(File(root, "llava-1.5-test.partial").exists())
    }
    @Test fun oversizedOrTruncatedInputIsRejected() = fixture { root ->
        for (data in listOf(bytes + bytes, bytes.copyOf(3))) {
            assertThrows(IllegalStateException::class.java) { install(root, payload = data) }
            assertFalse(File(root, "llava-1.5-test").exists())
            assertFalse(File(root, "llava-1.5-test.partial").exists())
        }
    }
    @Test fun cancellationCleansPartialAndCanRetry() = fixture { root ->
        var count = 0
        assertThrows(IllegalStateException::class.java) { install(root, checkpoint = { if (++count > 1) error("cancelled") }) }
        assertFalse(File(root, "llava-1.5-test").exists())
        assertFalse(File(root, "llava-1.5-test.partial").exists())
        install(root)
    }
    @Test fun traversalRejectedBeforeWriting() = fixture { root ->
        for (path in listOf("../outside", "/absolute", "C:/drive", "text\\bad", "a/../bad")) {
            assertThrows(IllegalArgumentException::class.java) { install(root, files = listOf(records[0].copy(path = path))) }
        }
        assertTrue(root.listFiles()!!.isEmpty())
    }
    @Test fun interruptedPromotionRecoversPreviousBeforeRetry() = fixture { root ->
        install(root)
        File(root, "llava-1.5-test").renameTo(File(root, "llava-1.5-test.previous"))
        assertThrows(IllegalStateException::class.java) { install(root, payload = byteArrayOf(1)) }
        assertArrayEquals(bytes, File(root, "llava-1.5-test/text/layer.pte").readBytes())
    }
}
