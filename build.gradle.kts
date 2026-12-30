buildscript {
    repositories {
        google()
        mavenCentral()
    }
    dependencies {
        // Override D8/R8 to support Java 25 (major version 69) bytecode in litertlm-android:0.20.1+
        classpath("com.android.tools:r8:9.6.3")
    }
}

plugins {
    id("com.android.application") version "8.13.2" apply false
    id("org.jetbrains.kotlin.android") version "2.4.0" apply false
    id("org.jetbrains.kotlin.plugin.compose") version "2.4.0" apply false
}
