package com.sixthsense.app.core.config

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

class ManifestAuditTest {

    private fun resolveAppDir(): File {
        val cwd = File(System.getProperty("user.dir") ?: ".")
        return if (cwd.name == "app") cwd else File(cwd, "app")
    }

    @Test
    fun manifestDeclaresRequiredNativeLibsAndFgsType() {
        val manifestFile = File(resolveAppDir(), "src/main/AndroidManifest.xml")
        assertTrue("AndroidManifest.xml missing at ${manifestFile.absolutePath}", manifestFile.exists())
        val content = manifestFile.readText()

        assertTrue("Missing libOpenCL.so uses-native-library", content.contains("android:name=\"libOpenCL.so\""))
        assertTrue("Missing libcdsprpc.so uses-native-library", content.contains("android:name=\"libcdsprpc.so\""))
        assertTrue("Missing camera|microphone FGS type", content.contains("android:foregroundServiceType=\"camera|microphone\""))
        assertTrue("Missing CAMERA permission", content.contains("android.permission.CAMERA"))
        assertTrue("Missing RECORD_AUDIO permission", content.contains("android.permission.RECORD_AUDIO"))
        assertTrue("Missing VIBRATE permission", content.contains("android.permission.VIBRATE"))
        assertTrue("Missing POST_NOTIFICATIONS permission", content.contains("android.permission.POST_NOTIFICATIONS"))
    }

    @Test
    fun assetsContainNoLitertlmWeights() {
        val assetsDir = File(resolveAppDir(), "src/main/assets")
        if (!assetsDir.exists()) return
        val forbidden = assetsDir.walkTopDown()
            .filter { it.isFile && it.name.endsWith(".litertlm", ignoreCase = true) }
            .map { it.relativeTo(assetsDir).path }
            .toList()
        assertFalse("Forbidden .litertlm files found in assets/: $forbidden", forbidden.isNotEmpty())
    }
}
