package dev.llava.localchat.qa

import android.os.Bundle
import android.view.View
import androidx.activity.enableEdgeToEdge
import androidx.core.graphics.Insets
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat

class MainActivity : TauriActivity() {
  override fun onCreate(savedInstanceState: Bundle?) {
    enableEdgeToEdge()
    super.onCreate(savedInstanceState)
    val content = findViewById<View>(android.R.id.content)
    ViewCompat.setOnApplyWindowInsetsListener(content) { view, windowInsets ->
      // Resize the WebView's container instead of panning the whole chat. The
      // union takes the maximum on each edge; IME and navigation bars overlap.
      val types = WindowInsetsCompat.Type.systemBars() or
        WindowInsetsCompat.Type.displayCutout() or WindowInsetsCompat.Type.ime()
      val safe = windowInsets.getInsets(types)
      view.setPadding(safe.left, safe.top, safe.right, safe.bottom)
      // Forward zeroed updates, not CONSUMED: WebView must clear old safe-area
      // and IME values, otherwise newer engines apply the same spacing twice.
      WindowInsetsCompat.Builder(windowInsets).setInsets(types, Insets.NONE).build()
    }
    ViewCompat.requestApplyInsets(content)
  }
}
